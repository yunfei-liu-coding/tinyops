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
| 1 | 4,096 | 16.830 | 0.0250 | 673.2 | 1.3 | 0.5% | 0.2290 | 73.5 | 0.1 | 0.1% | 9.16x |
| 4 | 16,384 | 16.892 | 0.0346 | 488.8 | 3.9 | 1.4% | 0.2334 | 72.4 | 0.6 | 0.2% | 6.75x |
| 8 | 32,768 | 16.974 | 0.0334 | 507.7 | 8.0 | 2.9% | 0.2594 | 65.4 | 1.0 | 0.4% | 7.76x |
| 16 | 65,536 | 17.138 | 0.0345 | 497.4 | 15.6 | 5.6% | 0.2492 | 68.8 | 2.2 | 0.8% | 7.23x |
| 32 | 131,072 | 17.465 | 0.0339 | 514.5 | 31.6 | 11.4% | 0.0529 | 330.2 | 20.3 | 7.3% | 1.56x |
| 64 | 262,144 | 18.121 | 0.0356 | 509.2 | 60.3 | 21.7% | 0.0553 | 327.4 | 38.8 | 14.0% | 1.56x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TOPS | tinyops %peak | torch (ms) | torch GB/s | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 16.822 | 0.0246 | 682.5 | 1.4 | 0.5% | 0.2224 | 75.6 | 0.2 | 0.1% | 9.02x |
| 4 | 16,384 | 16.859 | 0.0332 | 507.4 | 4.0 | 1.5% | 0.2272 | 74.2 | 0.6 | 0.2% | 6.84x |
| 8 | 32,768 | 16.908 | 0.0306 | 552.2 | 8.8 | 3.2% | 0.2466 | 68.6 | 1.1 | 0.4% | 8.06x |
| 16 | 65,536 | 17.007 | 0.0312 | 544.5 | 17.2 | 6.2% | 0.2486 | 68.4 | 2.2 | 0.8% | 7.96x |
| 32 | 131,072 | 17.203 | 0.0334 | 514.6 | 32.1 | 11.6% | 0.0881 | 195.2 | 12.2 | 4.4% | 2.64x |
| 64 | 262,144 | 17.597 | 0.0345 | 510.7 | 62.3 | 22.4% | 0.0602 | 292.5 | 35.7 | 12.9% | 1.75x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TOPS | tinyops %peak | torch (ms) | torch GB/s | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 16.822 | 0.0247 | 681.6 | 1.4 | 0.5% | 0.2240 | 75.1 | 0.1 | 0.1% | 9.08x |
| 4 | 16,384 | 16.859 | 0.0334 | 505.0 | 4.0 | 1.4% | 0.2282 | 73.9 | 0.6 | 0.2% | 6.84x |
| 8 | 32,768 | 16.908 | 0.0307 | 550.4 | 8.7 | 3.1% | 0.2486 | 68.0 | 1.1 | 0.4% | 8.09x |
| 16 | 65,536 | 17.007 | 0.0313 | 543.6 | 17.2 | 6.2% | 0.2483 | 68.5 | 2.2 | 0.8% | 7.94x |
| 32 | 131,072 | 17.203 | 0.0334 | 515.3 | 32.2 | 11.6% | 0.0575 | 299.2 | 18.7 | 6.7% | 1.72x |
| 64 | 262,144 | 17.597 | 0.0346 | 509.2 | 62.1 | 22.4% | 0.0608 | 289.3 | 35.3 | 12.7% | 1.76x |
