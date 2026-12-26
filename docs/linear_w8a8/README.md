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
- 注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，`torch.ops.tinyops.linear_w8a8(Tensor x_q, Tensor x_scale, Tensor w_q, Tensor w_scale, Tensor? bias, ScalarType? out_dtype=None) -> Tensor`
- Python 封装：[tinyops/ops/linear_w8a8.py](../../tinyops/ops/linear_w8a8.py)，`tinyops.linear_w8a8(x_q, x_scale, w_q, w_scale, bias=None, *, out_dtype=None, stream=None)`
- 配套量化算子见 [docs/quantize](../quantize/README.md)：`quantize_per_token` / `quantize_per_channel` / `dequantize` / `silu_and_mul_quant`

## 设计思路

### CUDA：CUTLASS int8 Tensor Core + 融合反量化

- **GEMM**：`cutlass::gemm::device::Gemm<int8_t, RowMajor, int8_t, ColumnMajor, int32_t, RowMajor, int32_t, OpClassTensorOp, Sm80, ...>`，`mma.sync.aligned.m16n8k32.s8`（sm_80+），int32 累加（`OpMultiplyAddSaturate`），epilogue 用 `LinearCombinationClamp<int32_t, 4, int32_t, int32_t>`（`alpha=1, beta=0`，全程 int32 不做 float 往返，避免 `int32 -> float` 丢精度）。
- **tile 选择**：默认 `Large = 128x128x64`（warp `64x64x64`，3 stages）；`M <= 128` 或 128×128 网格 CTA 数不足（`large_blocks * 2 < sm_count`）时用 `Small = 64x128x64`（warp `32x64x64`）提升并行度。
- **对齐要求**：`K % 16 == 0`、`N % 16 == 0` 且 `x_q / w_q` 16B 对齐时走 CUTLASS（int8 的 128-bit 向量化对齐为 16 元素）；否则回退到朴素 int32 累加 kernel（单 kernel 内融合累加 + 反量化 + bias）。
- **融合 dequant + bias**：CUTLASS GEMM 写出 int32 中间结果（PyTorch caching allocator 分配，CUDA Graph 兼容），紧接着 `DequantBiasKernel` 每线程处理 4 个连续输出列（`int4` 读取、`float4` 读 `w_scale`、向量化写回 fp32/fp16/bf16），计算 `fp32(acc) * (x_scale[m] * w_scale[n]) + bias[n]`。两 kernel 在同一 stream 上顺序执行，无 host 同步。
- `K == 0` 时走回退 kernel：累加为 0，输出即 bias（无 bias 则全 0）。

### CPU 实现

逐 `(m, n)` 做 int32 精确累加，随后在 fp32 下乘以 `x_scale[m] * w_scale[n]` 并加 bias，单次舍入到 `out_dtype`。

## 测试

[tests/test_linear_w8a8.py](../../tests/test_linear_w8a8.py) 覆盖（共 56 个用例）：

- 11 种 `(M, N, K)` 形状（含 CUTLASS 对齐路径、`M=1`、奇数/非 16 对齐回退路径、`M=17` 等）× CPU / CUDA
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
| 128 | 0.0455 ms (94.5 TOPS, 34.0% roof, 1.40x) / 0.0635 ms | 0.0453 ms (94.9 TOPS, 34.2%, 1.56x) / 0.0707 ms | 0.0444 ms (96.6 TOPS, 34.8%, 1.54x) / 0.0684 ms |
| 512 | 0.1167 ms (147.2 TOPS, 53.0%, 1.88x) / 0.2195 ms | 0.1102 ms (155.9 TOPS, 56.1%, 2.16x) / 0.2382 ms | 0.1049 ms (163.8 TOPS, 59.0%, 2.20x) / 0.2302 ms |
| 2048 | 0.3918 ms (175.4 TOPS, 63.2%, 1.82x) / 0.7141 ms | 0.3715 ms (185.0 TOPS, 66.6%, 2.10x) / 0.7797 ms | 0.3422 ms (200.8 TOPS, 72.3%, 2.20x) / 0.7526 ms |
| 4096 | 0.7893 ms (174.1 TOPS, 62.7%, 1.66x) / 1.3119 ms | 0.7006 ms (196.2 TOPS, 70.6%, 2.05x) / 1.4350 ms | 0.7039 ms (195.3 TOPS, 70.3%, 2.02x) / 1.4191 ms |

- 大 M 下 f16/bf16 输出达到 195–201 TOPS（int8 屋顶的 ~70–72%），比 `torch._int_mm` + 分离 dequant/bias 快 ~2x（单独 `torch._int_mm` 约 0.64 ms / 214 TOPS，差距主要来自融合 epilogue 省掉 int32 中间张量的写回与读取，以及 CUTLASS tile 调优空间）；`M = 128` 受网格并行度限制（Large/Small tile 选择）为 34–35% 屋顶。

### Decode（`M ∈ {1, 4, 8, 16, 32, 64}`）

脚本：[benchmark/benchmark_decode.py](../../benchmark/linear_w8a8/benchmark_decode.py)，结果：[decode_results.md](../../benchmark/linear_w8a8/decode_results.md)、[decode.png](../../benchmark/linear_w8a8/decode.png)、[decode_tops.png](../../benchmark/linear_w8a8/decode_tops.png)。

| M | out=f32 ours / torch | out=f16 ours / torch | out=bf16 ours / torch |
|---:|---|---|---|
| 1 | 0.0362 ms (465 GB/s, 0.9 TOPS, 6.08x) / 0.2201 ms | 0.0356 ms (473 GB/s, 6.31x) / 0.2248 ms | 0.0355 ms (474 GB/s, 6.31x) / 0.2243 ms |
| 4 | 0.0364 ms (465 GB/s, 3.7 TOPS, 6.25x) / 0.2271 ms | 0.0353 ms (478 GB/s, 6.46x) / 0.2278 ms | 0.0352 ms (479 GB/s, 6.48x) / 0.2282 ms |
| 8 | 0.0368 ms (461 GB/s, 7.3 TOPS, 6.66x) / 0.2452 ms | 0.0357 ms (474 GB/s, 6.95x) / 0.2480 ms | 0.0355 ms (477 GB/s, 7.00x) / 0.2485 ms |
| 16 | 0.0368 ms (466 GB/s, 14.6 TOPS, 6.64x) / 0.2444 ms | 0.0365 ms (466 GB/s, 6.81x) / 0.2487 ms | 0.0381 ms (446 GB/s, 6.55x) / 0.2499 ms |
| 32 | 0.0383 ms (456 GB/s, 28.0 TOPS, 1.36x) / 0.0520 ms | 0.0381 ms (452 GB/s, 1.61x) / 0.0612 ms | 0.0381 ms (452 GB/s, 1.51x) / 0.0575 ms |
| 64 | 0.0413 ms (439 GB/s, 52.0 TOPS, 1.34x) / 0.0551 ms | 0.0403 ms (437 GB/s, 53.3 TOPS, 1.49x) / 0.0601 ms | 0.0402 ms (437 GB/s, 53.4 TOPS, 1.50x) / 0.0603 ms |

- Decode 受权重流式读取带宽限制：`M = 1..16` 时 ~0.035–0.038 ms、有效带宽 445–479 GB/s（HBM 屋顶 912 GB/s 的 ~49–52%），比 torch 基线快 6.1–7.0x；`M = 32/64` 时 torch 走 `torch._int_mm`，我们仍快 1.3–1.6x。
- 小 M 目前用 `Small = 64x128x64` tile（`M <= 128`），权重 16.8 MB / 912 GB/s ≈ 18 µs 为理论下限；实测 ~35 µs 主要受单 tile 内 CTA 数与 K 方向串行（无 split-K）限制。
- **后续优化方向**：小 M（decode）加 split-K / 专用 GEMV-style int8 kernel 逼近 HBM 屋顶；CUTLASS 3.x / 自定义 epilogue 直接在 GEMM epilogue 中做 per-token / per-channel 缩放（省去 int32 workspace）；更大 N/K（如 11008 / 151936）的 tile 调优。
