# linear_w8a8 算子

## 算子定义

W8A8 int8 线性层（int8 输入 × int8 权重，int32 精确累加，反量化 + bias 融合输出）：

```
acc[m, n] = sum_k x_q[m, k] * w_q[n, k]            # int32 精确累加
y[m, n]   = fp32(acc[m, n]) * (x_scale[m] * w_scale[n]) + bias[n]
```

- `x_q`：contiguous int8 `(..., K)`，前导维展平为 `M = prod(x_q.shape[:-1])`
- `x_scale`：contiguous float32 `(...,)`（per-token，形状 `x_q.shape[:-1]`）
- `w_q`：contiguous int8 `(N, K)`；`w_scale`：contiguous float32 `(N,)`（per-output-channel）
- `bias`：可选 contiguous `(N,)`，dtype 可为 float32 / float16 / bfloat16（fp32 下相加）
- `out_dtype`：可选 float32（默认）/ float16 / bfloat16，单次舍入
- 支持设备：CPU、CUDA；输出形状 `x_q.shape[:-1] + (N,)`

## 接口

- C++/CUDA 实现：[csrc/ops/linear_w8a8.cu](../../csrc/ops/linear_w8a8.cu)
- 注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，`torch.ops.tinyops.linear_w8a8(Tensor x_q, Tensor x_scale, Tensor w_q, Tensor w_scale, Tensor? bias, ScalarType? out_dtype=None, Tensor? out=None) -> Tensor`
- Python 封装：[tinyops/ops/linear_w8a8.py](../../tinyops/ops/linear_w8a8.py)，`tinyops.linear_w8a8(x_q, x_scale, w_q, w_scale, bias=None, *, out_dtype=None, out=None, stream=None)`
- `out`：可选的预分配连续输出张量（形状 `x_q.shape[:-1] + (N,)`，dtype 与 `out_dtype` 一致；`out_dtype=None` 时取 `out.dtype`），写入后直接返回，不再分配输出（decode 静态缓冲复用用）
- 配套量化算子见 [docs/quantize](../quantize/README.md)：`quantize_per_token` / `quantize_per_channel` / `dequantize` / `silu_and_mul_quant`

## 设计思路

### CUDA：四条路径（decode GEMV / 小 M int8 Tensor Core / CUTLASS 融合 epilogue / 朴素回退）

- **`M == 1` dp4a GEMV kernel**：每 warp 负责 2 个输出通道，lane 以 16B 向量读 `w_q` 与 `x_q`，`__dp4a` 做 int32 精确累加，warp 内 `__shfl_down_sync` 归约后由 lane 0 乘 `x_scale[m] * w_scale[n]`、加 bias 并写回。无共享内存、无 workspace、单 kernel；要求 `K % 16 == 0` 且 `x_q / w_q` 16B 对齐。`M = 1` 时权重 16.8 MB 只读一次，实测 ~0.025–0.027 ms（~625–680 GB/s，HBM 屋顶 ~70–75%）。
- **小 M（`2 <= M <= 32`）手写 int8 Tensor Core kernel**（`LinearW8A8SmallMTCKernel<out_t, BM, BN>`）：`BM ∈ {16, 32}`、`BN = 64`、`BK = 128` int8 字节（smem 行 stride `kStride = 36` 字 = 144B，16B 对齐且 `ldmatrix` 8 行访问无 bank conflict），4 warps（`BM = 16` 时 4 warps 各负责 16 列，`BM = 32` 时 2×2 warp 网格），`cp.async` 16B 流水（`BM = 16` 4 级、`BM = 32` 3 级）喂 `ldmatrix.x4 / x2` + `mma.sync.m16n8k32.s8`（s32 精确累加）；epilogue 在寄存器里直接按 `x_scale[row] * w_scale[col] + bias[col]` 反量化并单次舍入写出。无 workspace、单 kernel；要求 `K % 16 == 0`、`N` 为偶数且 `x_q / w_q` 16B 对齐。相比 `M = 2..4` 走 dp4a GEMV、`M = 8..32` 走 CUTLASS Small，`M = 2..16` 降到 ~0.026 ms（~640–660 GB/s，占 HBM 屋顶 ~70%），`M = 32` 降到 ~0.030 ms（~580 GB/s，约 1.1x 提升）；`M = 1` 仍由 GEMV 负责（略快于 Tensor Core 路径）。
- **中大 M（`M > 32`）：CUTLASS int8 Tensor Core + 自定义 epilogue visitor**：`cutlass::gemm::kernel::DefaultGemm<int8_t, RowMajor, 16, int8_t, ColumnMajor, 16, float, RowMajor, int32_t, OpClassTensorOp, Sm80, ...>`（`mma.sync.m16n8k32.s8`，`OpMultiplyAddSaturate`，int32 精确累加），epilogue 用 `EpilogueWithVisitorFromExistingEpilogue` 接入自定义 `W8A8EpilogueVisitor`：
  - visitor 按 `OutputTileIterator::thread_start() + ThreadMap::iteration_offset(frag_idx)` 得到每个 4 元素访问的 `(row, col)`，直接从 int32 累加器算出 `fp32(acc) * (x_scale[row] * w_scale[col]) + bias[col]`，单次舍入后用 `float4`（fp32）/ `uint2`（fp16/bf16，4 元素 8B）直接写回输出张量；
  - 不再分配 int32 中间张量，也不再启动独立的 `DequantBiasKernel`：每层 GEMM 从 2 kernel + 2 分配降为 1 kernel + 1 分配，且省去 `M×N×4` 字节的 int32 写回与重读。
- **tile 选择**：默认 `Large = 128x128x64`（warp `64x64x64`，3 stages）；`M <= 128` 或 128×128 网格 CTA 数不足（`large_blocks * 2 < sm_count`）时用 `Small = 64x128x64`（warp `32x64x64`）提升并行度。
- **对齐要求**：GEMV 要求 `K % 16 == 0`；SmallMC 要求 `K % 16 == 0`、`N` 为偶数且 `x_q / w_q` 16B 对齐；CUTLASS 路径要求 `K % 16 == 0`、`N % 16 == 0` 且 `x_q / w_q` 16B 对齐（int8 的 128-bit 向量化对齐为 16 元素，epilogue 4 元素访问在 N 对齐下不越界）；否则回退到朴素 int32 累加 kernel（单 kernel 内融合累加 + 反量化 + bias）。
- `K == 0` 时直接输出 bias（无 bias 则全 0），不再对可能未初始化的 scale 做 `0 * NaN` 乘法。

### CPU 实现

逐 `(m, n)` 做 int32 精确累加，随后在 fp32 下乘以 `x_scale[m] * w_scale[n]` 并加 bias，单次舍入到 `out_dtype`。

## 测试

[tests/test_linear_w8a8.py](../../tests/test_linear_w8a8.py) 覆盖（共 82 个用例）：

- 11 种 `(M, N, K)` 形状（含 `M=1` GEMV 路径、`M=2..32` 手写 int8 Tensor Core 路径、CUTLASS 融合 epilogue 路径、奇数/非 16 对齐回退路径、`M=17` 等）× CPU / CUDA
- 输出 dtype（f32/f16/bf16）× bias（None / f32 / f16 / bf16）组合
- 3-D `(B, S, K)` 输入与 1-D `(K,)` + 0-d scale 输入；`K=0` / `M=0` / `N=0`
- 输入校验（dtype、维度、K 不匹配、scale/bias 形状与 dtype、out_dtype、contiguous、设备）
- `torch.ops.tinyops.linear_w8a8`、CUDA Graph capture/replay、非默认 stream

## Benchmark

Benchmark 按 prefill / decode 拆分为两个脚本（与 `linear` 一致），配置均为 `N = K = 4096`、per-token `x_scale` + per-channel `w_scale` + fp32 bias，RTX 3080 Ti。int8 算力屋顶（名义时钟 1695 MHz）= 277.71 TOPS（GeForce Ampere 每 SM 2048 int8 ops/clk = 8× FP32 FMA 峰值）。torch 基线为 `torch._int_mm`（M > 16）+ 单独的 dequant/bias 逐元素 kernel；`M <= 16` 时 `torch._int_mm` 不支持，基线退化为 fp32 matmul + dequant。

### Prefill（`M ∈ {128, 512, 2048, 4096}`）

脚本：[benchmark/benchmark_prefill.py](../../benchmark/linear_w8a8/benchmark_prefill.py)，结果：[prefill_results.md](../../benchmark/linear_w8a8/prefill_results.md)、[prefill_tops.png](../../benchmark/linear_w8a8/prefill_tops.png)。

| M | out=f32 ours / torch | out=f16 ours / torch | out=bf16 ours / torch |
|---:|---|---|---|
| 128 | 0.0389 ms (110.4 TOPS, 39.7% roof, 1.62x) / 0.0631 ms | 0.0377 ms (114.0 TOPS, 41.0%, 1.87x) / 0.0705 ms | 0.0379 ms (113.4 TOPS, 40.8%, 1.87x) / 0.0709 ms |
| 512 | 0.0963 ms (178.5 TOPS, 64.3%, 2.27x) / 0.2183 ms | 0.0952 ms (180.4 TOPS, 65.0%, 2.50x) / 0.2380 ms | 0.0948 ms (181.2 TOPS, 65.2%, 2.51x) / 0.2378 ms |
| 2048 | 0.3060 ms (224.6 TOPS, 80.9%, 2.33x) / 0.7139 ms | 0.3027 ms (227.0 TOPS, 81.7%, 2.58x) / 0.7807 ms | 0.3027 ms (227.0 TOPS, 81.7%, 2.58x) / 0.7813 ms |
| 4096 | 0.5775 ms (238.0 TOPS, 85.7%, 2.31x) / 1.3318 ms | 0.5564 ms (247.0 TOPS, 88.9%, 2.60x) / 1.4457 ms | 0.5349 ms (256.9 TOPS, 92.5%, 2.71x) / 1.4486 ms |

- 融合 epilogue 后大 M 下输出达到 238–257 TOPS（int8 屋顶的 ~86–93%），比 `torch._int_mm` + 分离 dequant/bias 快 2.3–2.7x；`M = 128` 走 CUTLASS `Small = 64x128x64`，受网格并行度限制为 40–41% 屋顶。benchmark 存在 ±5–10% 噪声。

### Decode（`M ∈ {1, 4, 8, 16, 32, 64}`）

脚本：[benchmark/benchmark_decode.py](../../benchmark/linear_w8a8/benchmark_decode.py)，结果：[decode_results.md](../../benchmark/linear_w8a8/decode_results.md)、[decode.png](../../benchmark/linear_w8a8/decode.png)、[decode_tops.png](../../benchmark/linear_w8a8/decode_tops.png)。

| M | out=f32 ours / torch | out=f16 ours / torch | out=bf16 ours / torch |
|---:|---|---|---|
| 1 | 0.0269 ms (625.5 GB/s, 8.52x) / 0.2291 ms | 0.0270 ms (623.6 GB/s, 8.61x) / 0.2323 ms | 0.0262 ms (642.9 GB/s, 8.52x) / 0.2230 ms |
| 4 | 0.0261 ms (646.9 GB/s, 8.94x) / 0.2334 ms | 0.0261 ms (646.9 GB/s, 9.08x) / 0.2366 ms | 0.0256 ms (658.6 GB/s, 8.88x) / 0.2272 ms |
| 8 | 0.0265 ms (641.2 GB/s, 9.79x) / 0.2591 ms | 0.0263 ms (642.5 GB/s, 9.46x) / 0.2490 ms | 0.0258 ms (656.5 GB/s, 9.61x) / 0.2474 ms |
| 16 | 0.0270 ms (635.1 GB/s, 9.69x) / 0.2614 ms | 0.0262 ms (650.0 GB/s, 9.58x) / 0.2507 ms | 0.0261 ms (651.3 GB/s, 9.52x) / 0.2486 ms |
| 32 | 0.0309 ms (564.8 GB/s, 1.85x) / 0.0571 ms | 0.0295 ms (582.3 GB/s, 3.01x) / 0.0889 ms | 0.0293 ms (587.4 GB/s, 1.93x) / 0.0566 ms |
| 64 | 0.0376 ms (482.2 GB/s, 1.59x) / 0.0596 ms | 0.0347 ms (507.7 GB/s, 1.76x) / 0.0610 ms | 0.0345 ms (509.9 GB/s, 2.59x) / 0.0894 ms |

- `M = 1` 走 dp4a GEMV，`M = 2..32` 走手写 int8 Tensor Core kernel（`BM=16/32, BN=64, BK=128`）：`M = 2..16` 均约 0.026 ms（~640–660 GB/s），`M = 32` 约 0.030 ms（~580 GB/s，A 矩阵重复读使总流量增至 ~24.8 MB）；`M = 64` 走 CUTLASS `Small = 64x128x64`，约 0.035 ms（~510 GB/s）。
- 相比旧实现（`M = 4` GEMV 0.033–0.035 ms、`M = 8/16` CUTLASS Small 0.031–0.035 ms、`M = 32` 0.033 ms），`M = 4..32` 提速 10–30%；`M = 1` 与 `M = 64` 基本持平。权重 16.8 MB / 912 GB/s ≈ 18 µs 为 `M <= 16` 的理论下限。
