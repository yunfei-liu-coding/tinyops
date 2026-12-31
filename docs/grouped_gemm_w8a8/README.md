# grouped_gemm_w8a8 算子

## 算子定义

MoE 量化 W8A8 分组 expert GEMM（配合 `moe_align_block_size` 的 `expert_ids` / `num_tokens_post_pad`）：

```
grouped_gemm_w8a8(x_q, x_scale, w_q, w_scale, expert_ids, block_m,
                  bias=None, num_rows=None, out_dtype=None):
  num_blocks = ceil(M / block_m)
  block b 使用 expert e = expert_ids[b]，行范围 [b * block_m, (b+1) * block_m):
    acc[r, n] = sum_k x_q[r, k] * w_q[e, n, k]            # int32 精确累加
    y[r, n]   = fp32(acc[r, n]) * (x_scale[r] * w_scale[e, n]) + bias[e, n]
  fp32 缩放 + bias，单次舍入到 out_dtype（默认 float32）
  e < 0 / e >= E / block 起始行 >= num_rows 的 block 置零（不加 bias）；
  行 >= num_rows 也置零（num_rows 为设备端标量，如 num_tokens_post_pad）
```

- `x_q`：contiguous int8 `(M, K)`，CPU / CUDA
- `x_scale`：contiguous float32 `(M,)` per-token 激活 scale（`quantize_per_token` 输出）
- `w_q`：contiguous int8 `(E, N, K)`，同设备（每个 expert 的 `(N, K)` 权重与 `linear` 布局一致，可由 `quantize_per_channel` 逐 expert 量化）
- `w_scale`：contiguous float32 `(E, N)` per-expert per-channel scale
- `expert_ids`：contiguous int32 / int64 1-D `(num_blocks,)`，同设备；`num_blocks == ceil(M / block_m)`
- `block_m >= 1`，必须与 `moe_align_block_size` 的 `block_size` 一致
- `bias`：可选 contiguous `(E, N)`，dtype 可为 float32 / float16 / bfloat16（fp32 下相加）
- `num_rows`：可选标量 int32 / int64 tensor（1 个元素，同设备），在设备端读取，decode 时跳过 padding block 且无 host 同步
- `out_dtype`：可选 float32（默认）/ float16 / bfloat16，单次舍入
- 返回新分配的 `(M, N)`，dtype 为 `out_dtype`；输入不被修改
- 语义要点：int8×int8→int32 累加完全精确（`K = 4096` 时最大 |acc| = 4096×127×127 ≈ 6.6e7，远小于 int32 上限）；无效 block / 超 `num_rows` 的行写 0（不加 bias）

## 接口

- C++/CUDA 实现：[csrc/ops/grouped_gemm_quant.cu](../../csrc/ops/grouped_gemm_quant.cu)（`GroupedGemmW8A8`）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.grouped_gemm_w8a8(Tensor x_q, Tensor x_scale, Tensor w_q, Tensor w_scale, Tensor expert_ids, int block_m, Tensor? bias=None, Tensor? num_rows=None, ScalarType? out_dtype=None) -> Tensor`
- Python 封装：[tinyops/ops/moe.py](../../tinyops/ops/moe.py)
  - `tinyops.grouped_gemm_w8a8(x_q, x_scale, w_q, w_scale, expert_ids, block_m, *, bias=None, num_rows=None, out_dtype=None, stream=None) -> y`
- 配套算子：`quantize_per_token` / `quantize_per_channel`（[docs/quantize](../quantize/README.md)）、`moe_align_block_size`（[docs/moe_align_block_size](../moe_align_block_size/README.md)）、浮点基线 `grouped_gemm`（[docs/grouped_gemm](../grouped_gemm/README.md)）

## 设计思路

### CUDA：手写 int8 Tensor Core kernel（`mma.sync.m16n8k32`）+ 融合反量化/bias

- **tile**：`BK = 32`；`block_m == 64` 走宽 tile kernel `GroupedGemmW8A8WideKernel<out_t, BN, Threads>`：`BN = 128`（8 warps / 256 threads）或 `BN = 256`（16 warps / 512 threads，当 `num_blocks * ceil(N/256) >= 64` 时），4 个 warp 沿 M 各负责 16 行、其余沿 N 切分，每 warp 8 个 `16x8`（`m16n8k32`）累加块，16B `uint4` 预取 K tile 与 MMA 重叠；`block_m ∈ {16, 32}` 保留 4-warp `BN=64` kernel。`grid = (ceil(N / BN), num_blocks)`，每个 CUDA block 对应一个 `block_m × BN` 输出 tile 和 `expert_ids[blockIdx.y]` 指定的 expert。
- **无效 block 快速返回**：`e < 0 || e >= E || m0 >= num_rows` 时直接按输出坐标写 0（不加 bias）并返回，不做任何权重读取；有效 block 中 `r >= num_rows` 的行在 epilogue 也写 0。`num_rows` 在 kernel 内读设备端标量，无 host 同步、兼容 CUDA Graph。
- **A / B tile 加载**：宽 tile 路径中每行 K tile 为 32 字节 = 2 个 `uint4`；A（64×32 字节，128 个 `uint4`）由前 128 个线程预取，B（`BN×32` 字节，`BN*2` 个 `uint4`）由全部线程预取，`gm >= num_rows` / `gn >= N` 的 chunk 置 0；写入 smem 行步长 12 个 4 字节字（48 字节，`ldmatrix` 无 bank conflict）。`block_m=16/32` 的 4-warp 路径沿用 4 字节字加载 A 与每线程 `uint4` 加载 B。
- **`ldmatrix` + `mma`**：复用 `awq.h` 中的 `LdMatrixX4`（A）、`LdMatrixX2`（B）与 `MmaInt8::Run`（`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`），int32 累加器 `iacc[kNTiles][4]`。
- **epilogue**：每个累加元素 `fp32(iacc) * (x_scale[r] * w_scale[e, n]) + bias[e, n]`，fp32 单次舍入写回 `out_dtype`。对任意 `N`（含奇数）安全：`StoreOutPairChecked` / `LoadBiasPairChecked` 在相邻元素越界或地址未对齐时退化为标量读写。
- **Tensor Core 路径条件**：`block_m ∈ {16, 32, 64}`、`K > 0 && K % 32 == 0`、`x_q` / `w_q` 16 字节对齐且 `num_blocks <= 65535`；否则走 naive 回退。
- **naive 回退 kernel**：grid-stride 遍历 `M * N`，逐 `(r, n)` 按 `e = expert_ids[r / block_m]` 做 int32 精确累加 + fp32 缩放/bias；无效 expert / 超 `num_rows` 写 0；`K = 0` 时也由该路径处理（输出 bias 或 0）。

### CPU 实现

按 block 遍历（`e = expert_ids[b]`，无效 / 起始行 >= `num_rows` 的 block 用 `std::fill` 置零），逐行 int32 精确累加，随后 `fp32(acc) * (x_scale * w_scale) + bias`，单次舍入到 `out_dtype`。

### 校验

`x_q` 2-D int8、`w_q` 3-D `(E, N, K)` int8、`K` 匹配、`x_scale` `(M,)` float32、`w_scale` `(E, N)` float32、contiguous、同设备、`block_m >= 1`、`expert_ids` 1-D int32/int64 且长度等于 `ceil(M / block_m)`、`bias` `(E, N)`（f32/f16/bf16）、`num_rows` 单元素 int32/int64、`out_dtype` 仅 f32/f16/bf16；`M == 0` / `N == 0` 返回空张量。

## 测试

[tests/test_grouped_gemm_w8a8.py](../../tests/test_grouped_gemm_w8a8.py)（共 96 个用例）覆盖：

- 8 组 `(M, N, K, E, block_m, expert_ids)` × CPU / CUDA × 3 种 `out_dtype`：Tensor Core `block_m ∈ {16, 32, 64}`、非 64 倍数 `N`、奇数 `N`（65/17）、尾部不满的 block、`block_m=8/5` 与 `K % 32 != 0` 的 naive 回退、`E=1`
- bias dtype（None / f32 / f16 / bf16）× out_dtype（f32/f16/bf16）× CPU / CUDA
- `num_rows`：Tensor Core 与 naive 路径跳过 padding block（含部分有效的最后一个 block）、int64 `num_rows`、`num_rows > M` 截断
- 无效 expert block（`-1` 与 `>= E`）置零且不加 bias
- `K = 0`（有/无 bias，输出等于 bias 或 0）、int64 `expert_ids`、空输入 `M = 0` / `N = 0`
- 非法输入校验（dtype、维度、K/scale/bias/num_rows/out_dtype、contiguous、设备）
- `torch.ops.tinyops.grouped_gemm_w8a8`、CUDA Graph capture/replay（3 种 out_dtype，含 `num_rows` 设备端标量）、非默认 stream、`tests/test_stream_arg.py` 显式 `stream=` 用例

## Benchmark

在 RTX 3080 Ti（sm_86，80 SM，912.1 GB/s，INT8 Tensor Core 名义峰值 277.71 TOPS）上测量：`N = 1024, K = 2560, experts = 64, topk = 8, block_m = 64`，`num_rows = num_post`（跳过 padding block）；基线为 torch“权重预反量化为 fp32 + 激活反量化 + 逐 expert fp32 matmul 循环”。下表为 `out_dtype = bfloat16`（float32 / float16 结果见结果文件，差异主要来自 epilogue 写出字节数）：

| tokens | active_rows | tinyops (ms) | tinyops TOPS | torch (ms) | torch TOPS | speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 0.1086 | 24.72 | 0.9019 | 2.98 | 8.30x |
| 32 | 3,968 | 0.6884 | 30.22 | 3.5993 | 5.78 | 5.23x |
| 128 | 4,096 | 0.7043 | 30.49 | 3.7010 | 5.80 | 5.26x |
| 512 | 6,080 | 0.7414 | 43.00 | 5.3501 | 5.96 | 7.22x |

- 完整结果：[benchmark_results.md](../../benchmark/grouped_gemm_w8a8/benchmark_results.md)；曲线：[benchmark.png](../../benchmark/grouped_gemm_w8a8/benchmark.png)
- 宽 tile（`BN=256` 对 tokens>=32）+ 寄存器预取使 tokens=32/128/512 相对原 `BN=64` 单缓冲路径提升约 3–4%（tokens=512 0.7586 → 0.7414 ms，43.0 TOPS），tokens=1 维持 `BN=128`（64 blocks / 0.1086 ms，24.7 TOPS，~215 GB/s）。
- torch 基线（逐 expert fp32 matmul，权重已预反量化）仅约 5.8 TFLOPS，瓶颈是小矩阵 GEMM 的 launch 开销与 cuBLAS 效率；tinyops 端到端加速 5.1–8.3x。
- 后续优化方向：decode 小 active_rows 的 split-K、cp.async 多级流水与 persistent kernel（当前受单次全局加载延迟与同步开销限制）。

### 复现

```bash
python benchmark/grouped_gemm_w8a8/benchmark.py
```

## 示例

```python
import torch
import tinyops

num_tokens, hidden, inter, num_experts, topk, block_m = 16, 2560, 1024, 64, 8, 64
hidden_states = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
router_w = torch.randn(num_experts, hidden, device="cuda", dtype=torch.bfloat16) * 0.05
logits = tinyops.linear(hidden_states, router_w)
weights, ids = tinyops.topk_softmax(logits, topk)
sorted_ids, expert_ids, num_post = tinyops.moe_align_block_size(ids, num_experts, block_m)

# 激活 per-token int8 量化 + 重排
x = (torch.randn(sorted_ids.numel(), hidden, device="cuda") * 0.5).to(torch.bfloat16)
xp = tinyops.moe_permute(x, sorted_ids, topk)
x_q, x_scale = tinyops.quantize_per_token(xp)

# 每个 expert 的权重 per-channel int8 量化：(E, N, K) int8 + (E, N) fp32
w = (torch.randn(num_experts, inter, hidden, device="cuda") * 0.02).to(torch.bfloat16)
w_q = torch.empty(num_experts, inter, hidden, dtype=torch.int8, device="cuda")
w_scale = torch.empty(num_experts, inter, dtype=torch.float32, device="cuda")
for e in range(num_experts):
    w_q[e], w_scale[e] = tinyops.quantize_per_channel(w[e])
bias = torch.randn(num_experts, inter, dtype=torch.float32, device="cuda") * 0.01

y = tinyops.grouped_gemm_w8a8(
    x_q, x_scale, w_q, w_scale, expert_ids, block_m,
    bias=bias, num_rows=num_post, out_dtype=torch.bfloat16,
)
```
