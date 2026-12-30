# fused_qk_rope_reshape_and_cache (Hq=16, Hk=4, head_dim=128, block_size=16) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 6
- Bytes moved: read q/k/v + cos/sin rows, write q_out/k_out + paged k/v cache rows

## float32

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.109 | 0.0127 | 8.5 | 0.00 | 0.2774 | 0.4 | 21.83x |
| 16 | 49,152 | 0.434 | 0.0125 | 34.7 | 0.00 | 0.2827 | 1.5 | 22.63x |
| 64 | 196,608 | 1.737 | 0.0103 | 167.9 | 0.00 | 0.2436 | 7.1 | 23.56x |
| 256 | 786,432 | 6.947 | 0.0174 | 398.5 | 0.00 | 0.2565 | 27.1 | 14.72x |
| 1,024 | 3,145,728 | 27.787 | 0.0405 | 686.8 | 0.00 | 0.2677 | 103.8 | 6.62x |

## float16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.055 | 0.0104 | 5.3 | 0.00 | 0.2900 | 0.2 | 27.79x |
| 16 | 49,152 | 0.221 | 0.0104 | 21.2 | 0.00 | 0.2918 | 0.8 | 27.95x |
| 64 | 196,608 | 0.885 | 0.0101 | 87.9 | 0.00 | 0.3021 | 2.9 | 30.01x |
| 256 | 786,432 | 3.539 | 0.0121 | 292.1 | 0.00 | 0.2561 | 13.8 | 21.14x |
| 1,024 | 3,145,728 | 14.156 | 0.0387 | 366.1 | 0.00 | 0.3430 | 41.3 | 8.87x |

## bfloat16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.055 | 0.0099 | 5.6 | 0.00 | 0.2907 | 0.2 | 29.25x |
| 16 | 49,152 | 0.221 | 0.0141 | 15.7 | 0.00 | 0.3009 | 0.7 | 21.30x |
| 64 | 196,608 | 0.885 | 0.0108 | 81.8 | 0.00 | 0.2892 | 3.1 | 26.75x |
| 256 | 786,432 | 3.539 | 0.0168 | 210.4 | 0.00 | 0.2811 | 12.6 | 16.71x |
| 1,024 | 3,145,728 | 14.156 | 0.0378 | 374.7 | 0.00 | 0.4476 | 31.6 | 11.85x |
