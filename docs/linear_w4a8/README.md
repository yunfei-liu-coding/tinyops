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
- **每组 flush**：外层循环按组遍历（`for g in [g_begin, g_end)`），每组内 k-tile 累加 int32；组结束时对每个累加元素执行 `facc += float(iacc) * (w_scale[g, n] * x_scale[m, g or token])` 并清零 `iacc`。`x_scale` 为 per-token 时 `xs = x_scale[m]`，per-group 时 `xs = x_scale[m * groups + g]`；越界行/列取 0。Tensor Core 快速路径要求 `G % 32 == 0`（每个 k-tile 落在单个组内）。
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
| 128 | 0.1513 ms (28.4 TOPS, 1.14x) / 0.1726 ms | 0.1522 ms (28.2 TOPS, 1.91x) / 0.2906 ms | 0.1520 ms (28.3 TOPS, 1.10x) / 0.1671 ms |
| 512 | 0.4213 ms (40.8 TOPS, 1.06x) / 0.4456 ms | 0.4159 ms (41.3 TOPS, 1.07x) / 0.4436 ms | 0.4153 ms (41.4 TOPS, 1.03x) / 0.4286 ms |
| 2048 | 1.2737 ms (54.0 TOPS, 1.07x) / 1.3566 ms | 1.2575 ms (54.7 TOPS, 1.11x) / 1.3947 ms | 1.2612 ms (54.5 TOPS, 1.08x) / 1.3648 ms |
| 4096 | 2.5207 ms (54.5 TOPS, 1.57x) / 3.9578 ms | 2.5375 ms (54.2 TOPS, 1.10x) / 2.7814 ms | 2.5737 ms (53.4 TOPS, 1.49x) / 3.8250 ms |

- 大 M 达到 53–55 TOPS（对比 cuBLAS 纯 int8 GEMM 61.7 TOPS 约 88%），同时完成了 int4→int8 解包与分组反量化；比 torch 反量化基线快 1.0–1.9x。瓶颈在逐 tile 的 AWQ 解包/打包（每线程 16 个 `qweight` 加载 + 8× 冗余）与 2 次 `__syncthreads()` 的固定延迟，int8 mma 本身不是瓶颈（相同 B tile 的 W4A16 也需要 ~2.5–3.0 ms）。
- **后续优化方向**：warp shuffle 广播 nibble 字减少 8× 冗余加载、`PRMT` 批量解包、双缓冲 smem 流水线、`BN=128` 提升计算密度。

### Decode（`M ∈ {1, 4, 8, 16, 32, 64}`）

脚本：[benchmark_decode.py](../../benchmark/linear_w4a8/benchmark_decode.py)，结果：[decode_results.md](../../benchmark/linear_w4a8/decode_results.md)、[decode.png](../../benchmark/linear_w4a8/decode.png)、[decode_tops.png](../../benchmark/linear_w4a8/decode_tops.png)。

| M | out=f32 ours / torch | out=f16 ours / torch | out=bf16 ours / torch |
|---:|---|---|---|
| 1 | 0.0486 ms (186 GB/s, 2.88x) / 0.1397 ms | 0.0444 ms (203 GB/s, 3.07x) / 0.1362 ms | 0.0452 ms (199 GB/s, 3.36x) / 0.1519 ms |
| 4 | 0.0490 ms (185 GB/s, 2.84x) / 0.1391 ms | 0.0444 ms (204 GB/s, 3.08x) / 0.1368 ms | 0.0443 ms (204 GB/s, 3.18x) / 0.1410 ms |
| 8 | 0.0516 ms (178 GB/s, 2.71x) / 0.1400 ms | 0.0483 ms (188 GB/s, 2.84x) / 0.1370 ms | 0.0476 ms (191 GB/s, 2.86x) / 0.1360 ms |
| 16 | 0.0550 ms (169 GB/s, 2.56x) / 0.1411 ms | 0.0502 ms (183 GB/s, 2.73x) / 0.1372 ms | 0.0500 ms (184 GB/s, 2.71x) / 0.1357 ms |
| 32 | 0.0846 ms (114 GB/s, 1.67x) / 0.1414 ms | 0.0764 ms (123 GB/s, 1.82x) / 0.1386 ms | 0.0756 ms (124 GB/s, 1.81x) / 0.1368 ms |
| 64 | 0.0938 ms (110 GB/s, 1.51x) / 0.1414 ms | 0.0841 ms (116 GB/s, 1.68x) / 0.1412 ms | 0.0843 ms (116 GB/s, 1.67x) / 0.1404 ms |

- Decode 比 torch 基线快 1.5–3.4x：`M <= 16` 时 ~0.044–0.055 ms（有效带宽 169–204 GB/s）；split-K=4 把 `N = 4096` 的 64 个 N-block 扩到 256 blocks，缓解单 block 串行 k 循环的延迟限制。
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
