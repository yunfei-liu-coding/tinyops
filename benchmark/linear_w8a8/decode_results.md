# Linear W8A8 Decode Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak HBM bandwidth: 912.1 GB/s
- Theoretical dense INT8 Tensor Core throughput (nominal clock): 277.71 TOPS (8x FP32 FMA / 4x FP32-acc FP16 Tensor Core on GeForce Ampere)
- Configuration: `N = K = 4096`, per-token x_scale, per-channel w_scale, fp32 bias
- Torch baseline: `torch._int_mm` for M > 16, fp32 matmul for M <= 16 (torch._int_mm rejects M <= 16), both + separate dequant/bias pass
- Effective FLOPs: `2 * M * N * K`; bytes: int8 x/w + fp32 scales/bias + out read/write

## out_dtype = float32

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TOPS | tinyops %peak | torch (ms) | torch GB/s | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 16.830 | 0.0270 | 623.9 | 1.2 | 0.4% | 0.2279 | 73.9 | 0.1 | 0.1% | 8.45x |
| 4 | 16,384 | 16.892 | 0.0262 | 645.6 | 5.1 | 1.8% | 0.2335 | 72.3 | 0.6 | 0.2% | 8.93x |
| 8 | 32,768 | 16.974 | 0.0266 | 638.8 | 10.1 | 3.6% | 0.2596 | 65.4 | 1.0 | 0.4% | 9.77x |
| 16 | 65,536 | 17.138 | 0.0268 | 638.8 | 20.0 | 7.2% | 0.2450 | 70.0 | 2.2 | 0.8% | 9.13x |
| 32 | 131,072 | 17.465 | 0.0296 | 589.2 | 36.2 | 13.0% | 0.0534 | 327.1 | 20.1 | 7.2% | 1.80x |
| 64 | 262,144 | 18.121 | 0.0353 | 513.7 | 60.9 | 21.9% | 0.0564 | 321.5 | 38.1 | 13.7% | 1.60x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TOPS | tinyops %peak | torch (ms) | torch GB/s | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 16.822 | 0.0261 | 643.8 | 1.3 | 0.5% | 0.2231 | 75.4 | 0.2 | 0.1% | 8.54x |
| 4 | 16,384 | 16.859 | 0.0255 | 661.2 | 5.3 | 1.9% | 0.2273 | 74.2 | 0.6 | 0.2% | 8.91x |
| 8 | 32,768 | 16.908 | 0.0259 | 652.6 | 10.4 | 3.7% | 0.2479 | 68.2 | 1.1 | 0.4% | 9.57x |
| 16 | 65,536 | 17.007 | 0.0260 | 653.9 | 20.6 | 7.4% | 0.2473 | 68.8 | 2.2 | 0.8% | 9.51x |
| 32 | 131,072 | 17.203 | 0.0293 | 587.4 | 36.7 | 13.2% | 0.0564 | 304.9 | 19.0 | 6.9% | 1.93x |
| 64 | 262,144 | 17.597 | 0.0344 | 512.2 | 62.5 | 22.5% | 0.0598 | 294.3 | 35.9 | 12.9% | 1.74x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TOPS | tinyops %peak | torch (ms) | torch GB/s | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 16.822 | 0.0261 | 644.7 | 1.3 | 0.5% | 0.2231 | 75.4 | 0.2 | 0.1% | 8.55x |
| 4 | 16,384 | 16.859 | 0.0255 | 661.2 | 5.3 | 1.9% | 0.2285 | 73.8 | 0.6 | 0.2% | 8.96x |
| 8 | 32,768 | 16.908 | 0.0257 | 657.8 | 10.4 | 3.8% | 0.2466 | 68.6 | 1.1 | 0.4% | 9.59x |
| 16 | 65,536 | 17.007 | 0.0260 | 653.9 | 20.6 | 7.4% | 0.2484 | 68.5 | 2.2 | 0.8% | 9.55x |
| 32 | 131,072 | 17.203 | 0.0292 | 588.4 | 36.7 | 13.2% | 0.0945 | 182.0 | 11.4 | 4.1% | 3.23x |
| 64 | 262,144 | 17.597 | 0.0343 | 513.0 | 62.6 | 22.5% | 0.0651 | 270.2 | 33.0 | 11.9% | 1.90x |
