# grouped_gemm_w4a16

分组 AWQ W4A16 expert GEMM：按 `moe_align_block_size` 的 block 布局对 int4 权重实时反量化为 fp16/bf16 并走 Tensor Core 计算，对应 `grouped_gemm` 的 W4A16 量化版本（权重仅 4-bit，激活保持浮点）。

## 算子定义

Block `b`（行 `[b * block_m, (b + 1) * block_m)`）使用 expert `e = expert_ids[b]`：

```
W_e[n, k] = round_to_x_dtype((q[e, k, n] - zp[e, k // G, n]) * scale[e, k // G, n])
y[r, n]   = sum_k x[r, k] * W_e[n, k] + bias[e, n]
```

- `q` / `zp` 为 AWQ int4 打包格式（每 8 个输出通道打包进一个 int32，nibble 顺序 `[0,4,1,5,2,6,3,7]`）；
- 反量化权重先舍入到 `x` 的 dtype（与 `linear_w4a16` 一致），再与 `x` 做 fp32 累加乘加（Tensor Core `mma.sync.m16n8k16`）；
- bias 在 fp32 中相加，最终单次舍入到 `out_dtype`（默认 float32）；
- 无效 block（`expert_ids[b] < 0` 或 `>= E`）、起始行 `>= num_rows` 的 block 以及 `r >= num_rows` 的行输出 0（不加 bias），padding block 被跳过；
- `num_rows`（通常是 `moe_align_block_size` 的 `num_tokens_post_pad`）在设备端读取，无 host 同步，兼容 CUDA Graph。

## 接口

```python
y = tinyops.grouped_gemm_w4a16(
    x, qweight, scales, qzeros, expert_ids, block_m, *,
    bias=None, num_rows=None, out_dtype=None, stream=None,
)
```

| 参数 | 说明 |
|---|---|
| `x` | 连续 `(M, K)`，CPU/CUDA，float32 / float16 / bfloat16 |
| `qweight` | 连续 int32 `(E, K, N/8)`，与 `x` 同设备 |
| `scales` | 连续 `(E, K/G, N)`，dtype 必须与 `x` 相同 |
| `qzeros` | 连续 int32 `(E, K/G, N/8)` |
| `expert_ids` | 连续 int32 / int64 `(ceil(M / block_m),)` |
| `block_m` | 每个 block 的行数（`>= 1`，与 `moe_align_block_size` 的 `block_size` 一致） |
| `bias` | 可选连续 `(E, N)`，float32 / float16 / bfloat16 |
| `num_rows` | 可选单元素 int32 / int64 张量（同设备），设备端读取 |
| `out_dtype` | 可选输出 dtype：float32（默认）/ float16 / bfloat16 |
| `stream` | 可选 CUDA stream |

## 设计思路

实现见 [grouped_gemm_w4a16.cu](../../csrc/ops/grouped_gemm_w4a16.cu)，与 `linear_w4a16` / `grouped_gemm_w4a8` 共享 AWQ 辅助（[awq.h](../../csrc/include/tinyops/awq.h)）：

- **Tensor Core 路径**（x 为 fp16/bf16 且 `block_m ∈ {16, 32, 64}`，`num_blocks <= 65535` 且 16B 对齐）：`BN=64, BK=32`，4 warps，`BM = block_m`，`grid = (ceil(N/64), num_blocks)`，`blockIdx.y` 选择 block 与 `expert_ids[blockIdx.y]`。每个 k-tile 把 AWQ int4 权重反量化（`float(q - z) * scale` 后 `static_cast<T>` 舍入）直接写入 padded shared memory（行步长 20 字，`ldmatrix` 无 bank conflict），随后 `mma.sync.m16n8k16`（fp32 累加）计算；bias 在 epilogue 以 fp32 加入并单次舍入到 `out_dtype`。`G % 32 == 0 && K` 偶数走快速路径（每个 k-tile 落在单个 group 内），否则走通用路径（支持跨 group 边界、奇数 K 的尾元素与 partial tile）。
- **朴素路径**：x 为 float32，或 `block_m` 不属于 `{16, 32, 64}`，或 `num_blocks > 65535` 时使用逐元素标量 kernel（同样遵循反量化舍入到 `x` dtype、fp32 累加、bias、`out_dtype` 与 `num_rows` 规则）。
- **CPU**：逐 block / 逐行 / 逐列 double 累加，权重先舍入到 `T`，语义与 CUDA 一致。
- 校验覆盖 shape、dtype、设备、连续性、`block_m`、`expert_ids` 长度、`num_rows` 单元素、bias / out_dtype 等，错误前缀 `tinyops.grouped_gemm_w4a16:`。

## 测试

[tests/test_grouped_gemm_w4a16.py](../../tests/test_grouped_gemm_w4a16.py) 共 118 个用例：

- 3 种 x dtype × CPU/CUDA × `block_m ∈ {16, 32, 64, 5}`（Tensor Core 快速/通用路径与朴素回退），包含无效 expert block、越界 expert、`num_rows` 截断；
- 4 组通用 K/group 形状（`G < BK`、奇数 K、非 32 倍数 G）；
- `out_dtype ∈ {f32,f16,bf16}` × `bias ∈ {None,f32,f16,bf16}`；对称权重；
- int64 `expert_ids` / `num_rows`、零维度（`M=0` / `N=0`）、非法输入校验、`torch.ops.tinyops.grouped_gemm_w4a16`、CUDA Graph capture/replay、非默认 stream。

## Benchmark

脚本：[benchmark/grouped_gemm_w4a16/benchmark.py](../../benchmark/grouped_gemm_w4a16/benchmark.py)（RTX 3080 Ti，`x=bfloat16`，`N=1024`、`K=2560`、`group_size=128`、`experts=64`、`topk=8`、`block_m=64`、`num_rows=num_post`；基线为预反量化 fp32 权重 + per-expert fp32 matmul，结果见 [benchmark_results.md](../../benchmark/grouped_gemm_w4a16/benchmark_results.md) 与 [benchmark.png](../../benchmark/grouped_gemm_w4a16/benchmark.png)）。

| out_dtype | tokens=1 | tokens=32 | tokens=128 | tokens=512 |
|---|---:|---:|---:|---:|
| float32 | 2.78x（9.32 TFLOPS） | 6.55x（39.20 TFLOPS） | 6.38x（37.71 TFLOPS） | 6.15x（37.61 TFLOPS） |
| float16 | 2.93x（9.26 TFLOPS） | 6.54x（38.31 TFLOPS） | 6.49x（38.03 TFLOPS） | 6.20x（37.54 TFLOPS） |
| bfloat16 | 2.89x（9.26 TFLOPS） | 6.79x（39.46 TFLOPS） | 6.59x（38.55 TFLOPS） | 6.24x（37.16 TFLOPS） |

中/大 M 达到约 37–39 TFLOPS（RTX 3080 Ti FP16/BF16 Tensor Core 理论峰值约 69.4 TFLOPS 的 54–57%），相对 fp32 基线 6.1–6.8x；decode（tokens=1，active_rows=512）受 block 数与权重读取限制，约 2.8–2.9x。

复现：

```bash
python benchmark/grouped_gemm_w4a16/benchmark.py
```

## 示例

```python
import torch
import tinyops

num_experts, hidden, inter, block_m = 64, 2560, 1024, 64
hidden_states = torch.randn(64, hidden, device="cuda", dtype=torch.bfloat16)
weights, ids = tinyops.topk_softmax(torch.randn(64, num_experts, device="cuda"), 8)
sorted_ids, expert_ids, num_post = tinyops.moe_align_block_size(ids, num_experts, block_m)
xp = tinyops.moe_permute(hidden_states, sorted_ids, 8)

w = torch.randn(num_experts, inter, hidden, device="cuda", dtype=torch.bfloat16) * 0.02
qws, scs, qzs = zip(*[tinyops.quantize_awq_weight(w[e], 128) for e in range(num_experts)])
qweight = torch.stack(qws).contiguous()
scales = torch.stack(scs).contiguous()       # bf16, same dtype as x
qzeros = torch.stack(qzs).contiguous()

y = tinyops.grouped_gemm_w4a16(
    xp, qweight, scales, qzeros, expert_ids, block_m,
    num_rows=num_post, out_dtype=torch.bfloat16,
)
```
