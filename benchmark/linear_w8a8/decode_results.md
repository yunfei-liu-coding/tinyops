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
| 1 | 4,096 | 16.830 | 0.0269 | 625.5 | 1.2 | 0.4% | 0.2291 | 73.5 | 0.1 | 0.1% | 8.52x |
| 4 | 16,384 | 16.892 | 0.0261 | 646.9 | 5.1 | 1.9% | 0.2334 | 72.4 | 0.6 | 0.2% | 8.94x |
| 8 | 32,768 | 16.974 | 0.0265 | 641.2 | 10.1 | 3.7% | 0.2591 | 65.5 | 1.0 | 0.4% | 9.79x |
| 16 | 65,536 | 17.138 | 0.0270 | 635.1 | 19.9 | 7.2% | 0.2614 | 65.6 | 2.1 | 0.7% | 9.69x |
| 32 | 131,072 | 17.465 | 0.0309 | 564.8 | 34.7 | 12.5% | 0.0571 | 305.9 | 18.8 | 6.8% | 1.85x |
| 64 | 262,144 | 18.121 | 0.0376 | 482.2 | 57.1 | 20.6% | 0.0596 | 304.1 | 36.0 | 13.0% | 1.59x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TOPS | tinyops %peak | torch (ms) | torch GB/s | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 16.822 | 0.0270 | 623.6 | 1.2 | 0.4% | 0.2323 | 72.4 | 0.1 | 0.1% | 8.61x |
| 4 | 16,384 | 16.859 | 0.0261 | 646.9 | 5.2 | 1.9% | 0.2366 | 71.3 | 0.6 | 0.2% | 9.08x |
| 8 | 32,768 | 16.908 | 0.0263 | 642.5 | 10.2 | 3.7% | 0.2490 | 67.9 | 1.1 | 0.4% | 9.46x |
| 16 | 65,536 | 17.007 | 0.0262 | 650.0 | 20.5 | 7.4% | 0.2507 | 67.8 | 2.1 | 0.8% | 9.58x |
| 32 | 131,072 | 17.203 | 0.0295 | 582.3 | 36.3 | 13.1% | 0.0889 | 193.4 | 12.1 | 4.3% | 3.01x |
| 64 | 262,144 | 17.597 | 0.0347 | 507.7 | 62.0 | 22.3% | 0.0610 | 288.6 | 35.2 | 12.7% | 1.76x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TOPS | tinyops %peak | torch (ms) | torch GB/s | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 16.822 | 0.0262 | 642.9 | 1.3 | 0.5% | 0.2230 | 75.4 | 0.2 | 0.1% | 8.52x |
| 4 | 16,384 | 16.859 | 0.0256 | 658.6 | 5.2 | 1.9% | 0.2272 | 74.2 | 0.6 | 0.2% | 8.88x |
| 8 | 32,768 | 16.908 | 0.0258 | 656.5 | 10.4 | 3.8% | 0.2474 | 68.3 | 1.1 | 0.4% | 9.61x |
| 16 | 65,536 | 17.007 | 0.0261 | 651.3 | 20.6 | 7.4% | 0.2486 | 68.4 | 2.2 | 0.8% | 9.52x |
| 32 | 131,072 | 17.203 | 0.0293 | 587.4 | 36.7 | 13.2% | 0.0566 | 303.8 | 19.0 | 6.8% | 1.93x |
| 64 | 262,144 | 17.597 | 0.0345 | 509.9 | 62.2 | 22.4% | 0.0894 | 196.7 | 24.0 | 8.6% | 2.59x |
