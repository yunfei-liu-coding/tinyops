# apply_rope_inplace_with_kvcache (Hq=16, Hk=4, head_dim=128, rope_dim=128) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 6
- Bytes moved: read q/k/v + cos/sin rows, write rotated q/k in place + flat k/v cache rows

## float32

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.109 | 0.0061 | 17.8 | 0.00 | 0.3001 | 0.4 | 49.09x |
| 16 | 49,152 | 0.434 | 0.0064 | 67.6 | 0.00 | 0.2997 | 1.4 | 46.67x |
| 64 | 196,608 | 1.737 | 0.0075 | 232.4 | 0.00 | 0.2974 | 5.8 | 39.80x |
| 256 | 786,432 | 6.947 | 0.0102 | 683.8 | 0.00 | 0.2946 | 23.6 | 29.00x |
| 1,024 | 3,145,728 | 27.787 | 0.0386 | 719.2 | 0.00 | 0.3156 | 88.0 | 8.17x |

## float16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.055 | 0.0064 | 8.7 | 0.00 | 0.3431 | 0.2 | 53.92x |
| 16 | 49,152 | 0.221 | 0.0063 | 35.0 | 0.00 | 0.3422 | 0.6 | 54.17x |
| 64 | 196,608 | 0.885 | 0.0151 | 58.4 | 0.00 | 0.3204 | 2.8 | 21.16x |
| 256 | 786,432 | 3.539 | 0.0134 | 264.6 | 0.00 | 0.3412 | 10.4 | 25.52x |
| 1,024 | 3,145,728 | 14.156 | 0.0283 | 500.2 | 0.00 | 0.3837 | 36.9 | 13.56x |

## bfloat16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.055 | 0.0064 | 8.7 | 0.00 | 0.3336 | 0.2 | 52.39x |
| 16 | 49,152 | 0.221 | 0.0065 | 34.1 | 0.00 | 0.3140 | 0.7 | 48.35x |
| 64 | 196,608 | 0.885 | 0.0062 | 143.6 | 0.00 | 0.3385 | 2.6 | 54.94x |
| 256 | 786,432 | 3.539 | 0.0121 | 291.6 | 0.00 | 0.3390 | 10.4 | 27.94x |
| 1,024 | 3,145,728 | 14.156 | 0.0385 | 367.5 | 0.00 | 0.4795 | 29.5 | 12.45x |
