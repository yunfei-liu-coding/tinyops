# grouped_gemm_w4a8 算子

## 算子定义

MoE 量化 AWQ W4A8 分组 expert GEMM（配合 `moe_align_block_size` 的 `expert_ids` / `num_tokens_post_pad`）：

```
grouped_gemm_w4a8(x_q, x_scale, qweight, w_scales, w_qzeros, expert_ids, block_m,
                  bias=None, num_rows=None, out_dtype=None):
  num_blocks = ceil(M / block_m)
  block b 使用 expert e = expert_ids[b]，行范围 [b * block_m, (b+1) * block_m):
    iacc[r, n, g] = sum_{k in group g} x_q[r, k] * (q[e, k, n] - zp[e, g, n])   # int32 精确累加
    y[r, n]       = sum_g fp32(iacc[r, n, g]) * (w_scales[e, g, n] * x_scale[r or (r, g)])
                    + bias[e, n]
  fp32 分组缩放 + bias，单次舍入到 out_dtype（默认 float32）
  e < 0 / e >= E / block 起始行 >= num_rows 的 block 置零（不加 bias）；
  行 >= num_rows 也置零（num_rows 为设备端标量，如 num_tokens_post_pad）
```

- `x_q`：contiguous int8 `(M, K)`，CPU / CUDA
- `x_scale`：contiguous float32，两种模式：per-token `(M,)` 或 per-token per-group `(M, K/G)`（通常由 `quantize_per_token_group_int8` 生成）
- `qweight`：contiguous int32 AWQ int4 权重 `(E, K, N/8)`，同设备（每个 expert 由 `quantize_awq_weight` 生成）
- `w_scales`：contiguous **float32** per-group 权重 scale `(E, K/G, N)`；`G = K / w_scales.shape[1]`
- `w_qzeros`：contiguous int32 AWQ 零点 `(E, K/G, N/8)`
- `expert_ids`：contiguous int32 / int64 1-D `(num_blocks,)`，同设备；`num_blocks == ceil(M / block_m)`
- `block_m >= 1`，必须与 `moe_align_block_size` 的 `block_size` 一致
- `bias`：可选 contiguous `(E, N)`，dtype 可为 float32 / float16 / bfloat16（fp32 下相加）
- `num_rows`：可选标量 int32 / int64 tensor（1 个元素，同设备），在设备端读取，decode 时跳过 padding block 且无 host 同步
- `out_dtype`：可选 float32（默认）/ float16 / bfloat16，单次舍入
- 返回新分配的 `(M, N)`，dtype 为 `out_dtype`；输入不被修改
- 语义要点：组内 `q - zp ∈ [-15, 15]` 恰好落入 int8，int8×int8→int32 累加完全精确（`G=128` 时最大 |iacc| = 128×127×15 = 243,840，远小于 int32 上限）；每组缩放与累加在 fp32 下按组升序进行；无效 block / 超 `num_rows` 的行写 0（不加 bias）

## 接口

- C++/CUDA 实现：[csrc/ops/grouped_gemm_quant.cu](../../csrc/ops/grouped_gemm_quant.cu)（`GroupedGemmW4A8`）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.grouped_gemm_w4a8(Tensor x_q, Tensor x_scale, Tensor qweight, Tensor w_scales, Tensor w_qzeros, Tensor expert_ids, int block_m, Tensor? bias=None, Tensor? num_rows=None, ScalarType? out_dtype=None) -> Tensor`
- Python 封装：[tinyops/ops/moe.py](../../tinyops/ops/moe.py)
  - `tinyops.grouped_gemm_w4a8(x_q, x_scale, qweight, w_scales, w_qzeros, expert_ids, block_m, *, bias=None, num_rows=None, out_dtype=None, stream=None) -> y`
- 配套算子：`quantize_awq_weight` / `awq_dequantize`（[docs/awq](../awq/README.md)）、`quantize_per_token_group_int8` / `quantize_per_token`（[docs/quantize](../quantize/README.md)）、`moe_align_block_size`（[docs/moe_align_block_size](../moe_align_block_size/README.md)）、单层版 `linear_w4a8`（[docs/linear_w4a8](../linear_w4a8/README.md)）

## 设计思路

### CUDA：手写 int8 Tensor Core kernel（`mma.sync.m16n8k32`）+ 融合 AWQ 解包与分组反量化

- **tile**：`BK = 32`。`block_m == 64` 且 `K > 0 && K % 32 == 0` 走宽 tile kernel `GroupedGemmW4A8WideKernel<out_t, BN, Threads>`：`BN = 128`（8 warp/256 线程）或 `BN = 256`（16 warp/512 线程，当 `num_blocks * ceil(N/256) >= 64` 时），4 个 warp 沿 M 各负责 16 行、其余沿 N 切分，每 warp 8 个 `16x8` 累加块；每线程仍负责 1 个输出通道 × 16 行 k-half，sRaw 宽度按 `BN / 8` 扩展（每线程仍 2 个原始词预取）。`block_m ∈ {16, 32}` 或 K 非 32 倍数走 4-warp `BN=64` kernel；`grid = (ceil(N / BN), num_blocks)`，每个 CUDA block 对应一个 `block_m × BN` 输出 tile 与 `expert_ids[blockIdx.y]` 指定的 expert。
- **decode GEMV（`block_m == 1`）**：当 `K % 16 == 0`、`K <= 48 KiB` 且 16B 对齐时，`LaunchGroupedGemmW4A8Cuda` 改走 `GroupedGemmW4A8GemvKernel`：`grid = (ceil(N / 64), M)`，每 block 处理一个 assignment 行 × 64 通道 tile（8 warps/256 线程）；warp 内 32 lane 映射为 4 个连续 k 行 × 8 个 AWQ word（每 8 lane 读 32B 连续字，4 个满载 32B sector），每 lane 维护其 AWQ word 内 8 个通道的 int32 累加器，内层按 4×16B 预取展开；每个量化组结束后在 4 个 k 行 lane 间 shuffle 归约并按 `w_scales[g,n] * x_scale` 累加到 fp32，块末经 shared memory 归约 8 个 warp 后加 bias 写回；无效 expert / `r >= num_rows` 直接写 0。
- **无效 block 快速返回**：`e < 0 || e >= E || m0 >= num_rows` 时直接写 0（不加 bias）并返回；有效 block 中 `r >= num_rows` 的行在 epilogue 也写 0。`num_rows` 在 kernel 内读设备端标量，无 host 同步、兼容 CUDA Graph。
- **int4 → int8 解包直写 shared memory**：每个 k-tile 先把当前 expert 的 `32 × (BN/8)` AWQ int4 原始词协作加载到 `sRaw`（宽 tile 路径每线程预取下一 tile 的 2 个词到寄存器与解包/mma 重叠），再解包为 int8 `q - zp` 写入 smem（`sB` 行步长 12 个 4 字节字 = 48 字节，`ldmatrix` 无 bank conflict）。线程映射：`r = tid & (BN - 1)` 固定输出通道 `n = n0 + r`，`kh = tid / BN` 负责 16 字节半行；每线程提取 16 个 nibble 减 `zp` 后按 4 个 int8 打包成一个 uint32 写出；`n >= N` 的通道写 0。
- **A tile 加载**：`x_q` 每行 32 字节 = 8 个 uint32 字，按 4 字节对齐批量加载（宽 tile 路径 `BN=128` 每线程 2 字、`BN=256` 每线程 1 字；`BN=64` 路径 `BM=64/32/16` 每线程 4/2/1 字），`gm >= limit` 的行置 0。
- **`ldmatrix` + `mma`**：复用 `awq.h` 中的 `LdMatrixX4` / `LdMatrixX2` / `MmaInt8::Run`，累加到 `int32 iacc[kNTiles][4]`。
- **每组 flush**：外层循环按组遍历（`g = 0..groups-1`），每组内 k-tile 累加 int32；组结束时对每个累加元素执行 `facc += float(iacc) * (w_scales[e, g, n] * x_scale[r or (r, g)])` 并清零 `iacc`。`x_scale` 为 per-token 时 `xs = x_scale[r]`，per-group 时 `xs = x_scale[r * groups + g]`；超 `num_rows` 的行取 0。
- **Tensor Core 路径条件**：`block_m ∈ {16, 32, 64}`、`group_size % 32 == 0`（每个 k-tile 落在单个组内，且 `K = G * groups` 自动满足 32 字节对齐）且 `num_blocks <= 65535`；否则走 naive 回退。
- **naive 回退 kernel**：grid-stride 遍历 `M * N`，逐 `(r, n)` 按 `e = expert_ids[r / block_m]` 逐组 int32 精确累加 + fp32 分组缩放/bias；无效 expert / 超 `num_rows` 写 0。`G % 32 != 0` 与 `block_m ∉ {16, 32, 64}` 都走该路径。

### CPU 实现

按 block 遍历（`e = expert_ids[b]`，无效 / 起始行 >= `num_rows` 的 block 用 `std::fill` 置零），逐行逐组 int32 精确累加，随后 `fp32(iacc) * (w_scales * x_scale)` 累加到 fp32，加 bias，单次舍入到 `out_dtype`。

### 校验

`x_q` 2-D int8、`qweight` 3-D `(E, K, N/8)` int32（`K > 0`）、`w_scales` 3-D `(E, K/G, N)` float32、`w_qzeros` 3-D `(E, K/G, N/8)` int32、`K % groups == 0`、`x_scale` `(M,)` 或 `(M, K/G)` float32、contiguous、同设备、`block_m >= 1`、`expert_ids` 1-D int32/int64 且长度等于 `ceil(M / block_m)`、`bias` `(E, N)`（f32/f16/bf16）、`num_rows` 单元素 int32/int64、`out_dtype` 仅 f32/f16/bf16；`M == 0` / `N == 0` 返回空张量。

## 测试

[tests/test_grouped_gemm_w4a8.py](../../tests/test_grouped_gemm_w4a8.py)（共 116 个用例）覆盖：

- 9 组 `(M, N, K, G, E, block_m, expert_ids)` × CPU / CUDA × 3 种 `out_dtype`：Tensor Core `block_m ∈ {16, 32, 64}`、单组/多组（`G = 32/64/128`）、非 64 倍数 `N`、尾部不满的 block、`E=1`；naive 回退 `G = 16/8` 与 `block_m = 8/5`
- bias dtype（None / f32 / f16 / bf16）× out_dtype（f32/f16/bf16）× CPU / CUDA
- per-token `x_scale` 模式（Tensor Core 与 naive 路径 × 3 out_dtype）、对称 AWQ 权重
- `num_rows`：Tensor Core 与 naive 路径跳过 padding block（含部分有效的最后一个 block）、int64 `num_rows`、`num_rows > M` 截断
- 无效 expert block（`-1` 与 `>= E`）置零且不加 bias
- int64 `expert_ids`、空输入 `M = 0` / `N = 0`
- 非法输入校验（dtype、维度、K/group/w_scales/w_qzeros/x_scale/bias/num_rows/out_dtype、contiguous、设备）
- `torch.ops.tinyops.grouped_gemm_w4a8`、CUDA Graph capture/replay（3 种 out_dtype，含 `num_rows` 设备端标量）、非默认 stream、`tests/test_stream_arg.py` 显式 `stream=` 用例

## Benchmark

在 RTX 3080 Ti（sm_86，80 SM，912.1 GB/s，INT8 Tensor Core 名义峰值 277.71 TOPS）上测量：`N = 1024, K = 2560, group_size = 128, experts = 64, topk = 8, block_m = 64`，`num_rows = num_post`（跳过 padding block）；基线为 torch“AWQ 权重预反量化为 fp32 + 激活反量化 + 逐 expert fp32 matmul 循环”。下表为 `out_dtype = bfloat16`（float32 / float16 结果见结果文件）：

| tokens | active_rows | tinyops (ms) | tinyops TOPS | torch (ms) | torch TOPS | speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 0.1553 | 17.28 | 0.8894 | 3.02 | 5.73x |
| 32 | 3,968 | 0.5940 | 35.02 | 3.5118 | 5.92 | 5.91x |
| 128 | 4,096 | 0.5970 | 35.97 | 3.6003 | 5.96 | 6.03x |
| 512 | 6,080 | 0.7457 | 42.75 | 5.3753 | 5.93 | 7.21x |

- 完整结果：[benchmark_results.md](../../benchmark/grouped_gemm_w4a8/benchmark_results.md)；曲线：[benchmark.png](../../benchmark/grouped_gemm_w4a8/benchmark.png)
- 宽 tile（`BN=128/256`）+ raw int4 寄存器预取使各形状相对原 `BN=64` 路径提升约 1.33–1.38x：tokens=512 从 1.003 降到 0.746 ms（31.8 → 42.8 TOPS，INT8 峰值 15.4%），tokens=32/128 约 0.594–0.597 ms（35–36 TOPS），tokens=1 0.155 ms / 17.3 TOPS；同形状下 tokens=512 吞吐已接近 W8A8（43 TOPS），权重读取量仍减半（tokens=1 的 13.6 MB vs W8A8 23.4 MB）。
- torch 基线（逐 expert fp32 matmul，权重已预反量化）约 5.9 TFLOPS，tinyops 端到端加速 5.7–7.2x。
- 后续优化方向：decode 的 split-K、nibble 解包与 `mma` 流水化（减少每 k-tile 3 次同步）、persistent kernel。

### 复现

```bash
python benchmark/grouped_gemm_w4a8/benchmark.py
```

## 示例

```python
import torch
import tinyops

num_tokens, hidden, inter, num_experts, topk, block_m, group_size = 16, 2560, 1024, 64, 8, 64, 128
hidden_states = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
router_w = torch.randn(num_experts, hidden, device="cuda", dtype=torch.bfloat16) * 0.05
logits = tinyops.linear(hidden_states, router_w)
weights, ids = tinyops.topk_softmax(logits, topk)
sorted_ids, expert_ids, num_post = tinyops.moe_align_block_size(ids, num_experts, block_m)

# 激活重排 + per-token per-group int8 量化
x = (torch.randn(sorted_ids.numel(), hidden, device="cuda") * 0.5).to(torch.bfloat16)
xp = tinyops.moe_permute(x, sorted_ids, topk)
x_q, x_scale = tinyops.quantize_per_token_group_int8(xp, group_size)  # (P, K) int8 + (P, K/G) fp32

# 每个 expert 的权重 AWQ int4 量化：(E, K, N/8) int32 + (E, K/G, N) fp32 + (E, K/G, N/8) int32
w = (torch.randn(num_experts, inter, hidden, device="cuda") * 0.02).to(torch.bfloat16)
qws, wss, qzs = [], [], []
for e in range(num_experts):
    qw, sc, qz = tinyops.quantize_awq_weight(w[e], group_size)
    qws.append(qw)
    wss.append(sc.float().contiguous())
    qzs.append(qz)
qweight = torch.stack(qws, dim=0).contiguous()
w_scales = torch.stack(wss, dim=0).contiguous()
w_qzeros = torch.stack(qzs, dim=0).contiguous()
bias = torch.randn(num_experts, inter, dtype=torch.float32, device="cuda") * 0.01

y = tinyops.grouped_gemm_w4a8(
    x_q, x_scale, qweight, w_scales, w_qzeros, expert_ids, block_m,
    bias=bias, num_rows=num_post, out_dtype=torch.bfloat16,
)
```
