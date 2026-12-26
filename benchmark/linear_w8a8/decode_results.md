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
| 1 | 4,096 | 16.830 | 0.0362 | 465.0 | 0.9 | 0.3% | 0.2201 | 76.5 | 0.2 | 0.1% | 6.08x |
| 4 | 16,384 | 16.892 | 0.0364 | 464.7 | 3.7 | 1.3% | 0.2271 | 74.4 | 0.6 | 0.2% | 6.25x |
| 8 | 32,768 | 16.974 | 0.0368 | 461.1 | 7.3 | 2.6% | 0.2452 | 69.2 | 1.1 | 0.4% | 6.66x |
| 16 | 65,536 | 17.138 | 0.0368 | 465.5 | 14.6 | 5.3% | 0.2444 | 70.1 | 2.2 | 0.8% | 6.64x |
| 32 | 131,072 | 17.465 | 0.0383 | 456.0 | 28.0 | 10.1% | 0.0520 | 335.8 | 20.6 | 7.4% | 1.36x |
| 64 | 262,144 | 18.121 | 0.0413 | 439.1 | 52.0 | 18.7% | 0.0551 | 328.6 | 38.9 | 14.0% | 1.34x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TOPS | tinyops %peak | torch (ms) | torch GB/s | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 16.822 | 0.0356 | 472.6 | 0.9 | 0.3% | 0.2248 | 74.8 | 0.1 | 0.1% | 6.31x |
| 4 | 16,384 | 16.859 | 0.0353 | 477.9 | 3.8 | 1.4% | 0.2278 | 74.0 | 0.6 | 0.2% | 6.46x |
| 8 | 32,768 | 16.908 | 0.0357 | 473.8 | 7.5 | 2.7% | 0.2480 | 68.2 | 1.1 | 0.4% | 6.95x |
| 16 | 65,536 | 17.007 | 0.0365 | 465.9 | 14.7 | 5.3% | 0.2487 | 68.4 | 2.2 | 0.8% | 6.81x |
| 32 | 131,072 | 17.203 | 0.0381 | 451.6 | 28.2 | 10.2% | 0.0612 | 280.9 | 17.5 | 6.3% | 1.61x |
| 64 | 262,144 | 17.597 | 0.0403 | 436.7 | 53.3 | 19.2% | 0.0601 | 293.0 | 35.8 | 12.9% | 1.49x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TOPS | tinyops %peak | torch (ms) | torch GB/s | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 16.822 | 0.0355 | 473.6 | 0.9 | 0.3% | 0.2243 | 75.0 | 0.1 | 0.1% | 6.31x |
| 4 | 16,384 | 16.859 | 0.0352 | 478.6 | 3.8 | 1.4% | 0.2282 | 73.9 | 0.6 | 0.2% | 6.48x |
| 8 | 32,768 | 16.908 | 0.0355 | 476.5 | 7.6 | 2.7% | 0.2485 | 68.0 | 1.1 | 0.4% | 7.00x |
| 16 | 65,536 | 17.007 | 0.0381 | 445.9 | 14.1 | 5.1% | 0.2499 | 68.1 | 2.1 | 0.8% | 6.55x |
| 32 | 131,072 | 17.203 | 0.0381 | 451.6 | 28.2 | 10.2% | 0.0575 | 299.2 | 18.7 | 6.7% | 1.51x |
| 64 | 262,144 | 17.597 | 0.0402 | 437.3 | 53.4 | 19.2% | 0.0603 | 291.8 | 35.6 | 12.8% | 1.50x |
