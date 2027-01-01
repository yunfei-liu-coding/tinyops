# linear_w4a8 算子

## 算子定义

AWQ W4A8 线性层（int4 权重在 kernel 内解包为 int8 `q - zp`，与 int8 激活走 int8 Tensor Core 精确 int32 累加，每组结束时转 fp32 乘以 `w_scale * x_scale`，融合 bias）：

```
iacc[m, n, g] = sum_{k in group g} x_q[m, k] * (q[k, n] - zp[g, n])   # int32 精确累加
y[m, n]       = sum_g fp32(iacc[m, n, g]) * (w_scale[g, n] * x_scale[m, g or token]) + bias[n]
```

- `x_q`：contiguous int8 激活 `(..., K)`，前导维展平为 `M = prod(x_q.shape[:-1])`
- `x_scale`：contiguous float32，两种模式：
  - per-token：形状 `x_q.shape[:-1]`（如 `(M,)`）
  - per-token per-group：形状 `x_q.shape[:-1] + (K/G,)`（如 `(M, K/G)`），通常由 `tinyops.quantize_per_token_group_int8` 生成
- `qweight`：AWQ int4 权重 int32 `(K, N/8)`
- `w_scales`：contiguous **float32** per-group 权重 scale `(K/G, N)`；`G = K / w_scales.shape[0]`
- `w_qzeros`：AWQ 零点 int32 `(K/G, N/8)`
- `bias`：可选 contiguous `(N,)`，dtype 可为 float32 / float16 / bfloat16（fp32 下相加）
- `out_dtype`：可选 float32（默认）/ float16 / bfloat16，单次舍入
- 支持设备：CPU、CUDA；输出形状 `x_q.shape[:-1] + (N,)`
- 语义要点：组内 `q - zp ∈ [-15, 15]` 恰好落入 int8，int8×int8→int32 累加完全精确（`G=128` 时最大 |iacc| = 128×127×15 = 243,840，远小于 int32 上限）；每组的缩放与累加在 fp32 下按组升序进行

## 接口

- C++/CUDA 实现：[csrc/ops/linear_w4a8.cu](../../csrc/ops/linear_w4a8.cu)
- 注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，`torch.ops.tinyops.linear_w4a8(Tensor x_q, Tensor x_scale, Tensor qweight, Tensor w_scales, Tensor w_qzeros, Tensor? bias, ScalarType? out_dtype=None) -> Tensor`
- Python 封装：[tinyops/ops/linear_w4a8.py](../../tinyops/ops/linear_w4a8.py)，`tinyops.linear_w4a8(x_q, x_scale, qweight, w_scales, w_qzeros, bias=None, *, out_dtype=None, stream=None)`
- 配套算子：`quantize_awq_weight` / `awq_dequantize` / `quantize_per_token_group_int8`（[docs/awq](../awq/README.md)）

## 设计思路

### CUDA：手写 int8 Tensor Core kernel（`mma.sync.m16n8k32`）+ 融合 AWQ 解包与分组反量化

- **tile**：`BN = 64`、`BK = 32`、4 warps（128 线程）；`BM = 16`（decode，`M <= 16`）或 `BM = 64`（prefill）。warp 划分与 `linear_w4a16` 一致（`BM=16` 每 warp 2 个 `16x8` 块，`BM=64` 每 warp 8 个）。
- **int4 → int8 解包直写 shared memory**：每个 k-tile 128 线程把 64×32 的 AWQ int4 权重解包为 int8 `q - zp` 写入 smem（行步长 12 个 4 字节字 = 48 字节，16 字节对齐且 `ldmatrix` 无 bank conflict）。线程映射：`r = tid & 63` 固定输出通道 `n`，`kh = tid >> 6` 负责 16 字节半行（16 个 k 值 = 4 个 uint32 字）；每线程批量加载 16 个 `qweight` 字，提取 nibble 减 `zp` 后按 4 个 int8 打包成一个 uint32 写出。`n >= N` 的通道写 0。
- **int8 激活加载**：`x_q` 每行 32 字节 = 8 个 uint32 字，按 4 字节对齐批量加载（`BM=64` 每线程 4 字、`BM=16` 每线程 1 字），`m >= M` 的行置 0。
- **`ldmatrix` + `mma`**：int8 `m16n8k32` 的 A/B fragment 字节布局与 f16 `m16n8k16` 完全一致，直接复用 `LdMatrixX4`（A：16 行 × 32 字节）与 `LdMatrixX2`（B：(N,K) 行主序 8 行 × 32 字节）寻址；`MmaInt8::Run` 执行 `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`，累加到 `int32 iacc[kNTiles][4]`。
- **每组 flush**：k-tile 循环展平覆盖 `[g_begin * G, g_end * G)`（`G % 32 == 0` 保证每个 k-tile 落在单个组内）；每组最后一个 k-tile 的 mma 之后执行 `facc += float(iacc) * (w_scale[g, n] * x_scale[m, g or token])` 并清零 `iacc`。`x_scale` 为 per-token 时 `xs = x_scale[m]`，per-group 时 `xs = x_scale[m * groups + g]`；越界行/列取 0。Tensor Core 快速路径要求 `G % 32 == 0`。
- **双缓冲 smem 流水线**：`sA[2]`、`sB[2]` 轮换，每个 k-tile 仅 1 次 `__syncthreads()`。循环内先 `load_tile(k_next)` 把下一 tile 的 int8 激活与 16 个 `qweight` 字预取进寄存器，再执行当前 tile 的 mma，随后把寄存器中的激活解码/权重 int4→int8 解包写入另一块 smem 缓冲；`ldmatrix.x2` 的 B 分片提前一个 n-tile 双缓冲再发射 `MmaInt8::Run`（`asm volatile` 阻止编译器重排，避免 ldmatrix→mma 写后读停顿）。
- **split-K**：输出网格较小时（`blocks_m * blocks_n < 256` 且 `groups >= 4`）沿**整组**切分（最大 8 路），写 fp32 partial 后由 `LinearW4A8ReduceKernel` 求和 + bias + 单次舍入；`N = K = 4096, G = 128, M <= 16` 时 split = 4。
- **朴素回退**：`G % 32 != 0`（如 `G = 8 / 16`）走 `LinearW4A8NaiveKernel`（逐 `(m, n)` 逐组 int32 累加 + fp32 缩放）。
- 无 host 同步，兼容 CUDA Graph（split-K 的 partial 张量经 PyTorch caching allocator 在流内分配）。

### CPU 实现

逐 `(m, n)` 逐组 int32 精确累加，随后 `fp32(iacc) * (w_scale * x_scale)` 累加到 fp32，加 bias，单次舍入到 `out_dtype`。

## 测试

[tests/test_linear_w4a8.py](../../tests/test_linear_w4a8.py)（共 87 个用例）覆盖：

- 13 种 `(M, N, K, G)` 形状（`G % 32 == 0` 的 Tensor Core 路径：单组/多组、非对齐 N/M、`M=300` 多块；`G = 8 / 16` 的朴素路径；`K=32` 单 tile）× CPU / CUDA，与参考实现（float64 精确整数累加 → fp32 分组缩放）比对
- 输出 dtype（f32/f16/bf16）× bias（None / f32 / f16 / bf16）组合
- per-token `x_scale` 模式（3 dtype × 3 形状）、对称权重
- 3-D `(2, 3, K)` 输入（per-token 与 per-group 两种 `x_scale` 形状）与 1-D `(K,)` 输入；`M == 0` / `N == 0`；全零权重输出等于 bias
- 输入校验（dtype、维度、K/N 不匹配、`x_scale` 形状、`w_scales` 必须 float32、out_dtype、contiguous、设备、bias）
- `torch.ops.tinyops.linear_w4a8`、CUDA Graph capture/replay（per-token / per-group × 3 out dtype）、非默认 stream

## Benchmark

配置均为 `N = K = 4096`、AWQ group_size = 128、per-token per-group int8 激活（`quantize_per_token_group_int8`）、fp32 bias，RTX 3080 Ti（80 SM，HBM 屋顶 912.1 GB/s）。torch 基线为每次调用先 `tinyops.awq_dequantize`（int4 → bf16）+ 激活反量化到 bf16 + `F.linear`；正确性用精确参考（每组 fp32 整数 matmul + 缩放）校验。

> 关于 int8 屋顶：脚本报告的 `% peak` 使用共享工具 `peak_int8_tops`（GeForce Ampere 按 2048 int8 ops/clk/SM 估算 = 277.71 TOPS）。实测本机 cuBLAS `torch._int_mm(4096³ int8)` 为 **61.7 TOPS**（约 2.23 ms），即 GA102 GeForce 的实际 int8 稠密吞吐约为该估算值的一半以下；按此口径本算子大 M 达到 ~54 TOPS ≈ cuBLAS int8 GEMM 的 ~88%。

### Prefill（`M ∈ {128, 512, 2048, 4096}`）

脚本：[benchmark_prefill.py](../../benchmark/linear_w4a8/benchmark_prefill.py)，结果：[prefill_results.md](../../benchmark/linear_w4a8/prefill_results.md)、[prefill_tops.png](../../benchmark/linear_w4a8/prefill_tops.png)。

| M | out=f32 ours / torch | out=f16 ours / torch | out=bf16 ours / torch |
|---:|---|---|---|
| 128 | 0.1497 ms (28.7 TOPS, 1.26x) / 0.1884 ms | 0.1319 ms (32.6 TOPS, 1.32x) / 0.1739 ms | 0.1321 ms (32.5 TOPS, 1.30x) / 0.1712 ms |
| 512 | 0.4231 ms (40.6 TOPS, 1.17x) / 0.4950 ms | 0.3713 ms (46.3 TOPS, 1.19x) / 0.4413 ms | 0.3734 ms (46.0 TOPS, 1.15x) / 0.4307 ms |
| 2048 | 1.2861 ms (53.4 TOPS, 1.09x) / 1.4060 ms | 1.1387 ms (60.4 TOPS, 1.22x) / 1.3933 ms | 1.1534 ms (59.6 TOPS, 1.18x) / 1.3586 ms |
| 4096 | 2.3677 ms (58.1 TOPS, 1.16x) / 2.7441 ms | 2.3949 ms (57.4 TOPS, 1.15x) / 2.7630 ms | 2.3800 ms (57.8 TOPS, 1.10x) / 2.6188 ms |

- 大 M 达到 57–60 TOPS（已接近 cuBLAS 纯 int8 GEMM 的 61.7 TOPS），同时完成了 int4→int8 解包与分组反量化；比 torch 反量化基线快 1.1–1.3x。双缓冲流水线 + 寄存器预取把每 tile 的 2 次 `__syncthreads()` 降为 1 次并让下一 tile 的 global 加载/解包与当前 tile 的 mma 重叠，M=128/512/2048 提速 10–15%（如 f16 M=2048 1.258→1.139 ms，54.7→60.4 TOPS）。
- 剩余瓶颈：逐 tile 的 AWQ 解包/打包指令量（每线程 16 个 `qweight` 加载 + 8× 冗余、约 48 条解包 ALU）与 4–8 个 warp 的指令发射竞争；`BN=64` 时 A/B 复用率已固定。
- **后续优化方向**：warp shuffle 广播 nibble 字减少 8× 冗余加载、`PRMT` 批量解包、`BN=128`/更大 tile 提升计算密度。

### Decode（`M ∈ {1, 4, 8, 16, 32, 64}`）

脚本：[benchmark_decode.py](../../benchmark/linear_w4a8/benchmark_decode.py)，结果：[decode_results.md](../../benchmark/linear_w4a8/decode_results.md)、[decode.png](../../benchmark/linear_w4a8/decode.png)、[decode_tops.png](../../benchmark/linear_w4a8/decode_tops.png)。

| M | out=f32 ours / torch | out=f16 ours / torch | out=bf16 ours / torch |
|---:|---|---|---|
| 1 | 0.0431 ms (209 GB/s, 3.22x) / 0.1387 ms | 0.0428 ms (211 GB/s, 3.26x) / 0.1395 ms | 0.0382 ms (236 GB/s, 3.49x) / 0.1333 ms |
| 4 | 0.0426 ms (213 GB/s, 3.24x) / 0.1380 ms | 0.0386 ms (234 GB/s, 3.81x) / 0.1471 ms | 0.0379 ms (239 GB/s, 3.53x) / 0.1337 ms |
| 8 | 0.0431 ms (213 GB/s, 3.22x) / 0.1387 ms | 0.0381 ms (239 GB/s, 3.57x) / 0.1361 ms | 0.0381 ms (239 GB/s, 3.49x) / 0.1330 ms |
| 16 | 0.0444 ms (210 GB/s, 3.14x) / 0.1393 ms | 0.0393 ms (234 GB/s, 3.78x) / 0.1487 ms | 0.0401 ms (229 GB/s, 3.35x) / 0.1344 ms |
| 32 | 0.0782 ms (123 GB/s, 1.81x) / 0.1418 ms | 0.0695 ms (135 GB/s, 1.98x) / 0.1378 ms | 0.0702 ms (134 GB/s, 1.98x) / 0.1391 ms |
| 64 | 0.0850 ms (121 GB/s, 1.73x) / 0.1467 ms | 0.0753 ms (130 GB/s, 1.88x) / 0.1416 ms | 0.0751 ms (130 GB/s, 1.86x) / 0.1395 ms |

- Decode 比 torch 基线快 1.7–3.8x：`M <= 16` 时 ~0.038–0.044 ms（有效带宽 209–239 GB/s，双缓冲流水线后较上一版提升 10–25%）；split-K=4 把 `N = 4096` 的 64 个 N-block 扩到 256 blocks，缓解单 block 串行 k 循环的延迟限制。
- **后续优化方向**：GEMV 风格小 M 路径（`M <= 4` 时 int8 dot 的 SIMT 路径可避免 Tensor Core tile 的固定开销）、提高 split-K 并优化 partial 归约带宽。

## 示例

```python
import torch
import tinyops

# 权重量化（AWQ int4）+ 激活分组 int8 量化
w = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
qw, scales, qzeros = tinyops.quantize_awq_weight(w, group_size=128)
w_scales = scales.float().contiguous()

x = torch.randn(64, 4096, dtype=torch.bfloat16, device="cuda")
x_q, x_scale = tinyops.quantize_per_token_group_int8(x, 128)  # int8 (64, 4096), fp32 (64, 32)
bias = torch.randn(4096, dtype=torch.float32, device="cuda")

# per-group 激活 scale
y = tinyops.linear_w4a8(x_q, x_scale, qw, w_scales, qzeros, bias, out_dtype=torch.bfloat16)

# per-token 激活 scale（形状 (M,)）
x_q2, x_scale2 = tinyops.quantize_per_token(x)
y2 = tinyops.linear_w4a8(x_q2, x_scale2, qw, w_scales, qzeros, bias)
```
