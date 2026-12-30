# apply_rope_inplace_with_kvcache (Hq=16, Hk=4, head_dim=128, rope_dim=128) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 6
- Bytes moved: read q/k/v + cos/sin rows, write rotated q/k in place + flat k/v cache rows

## float32

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.109 | 0.0058 | 18.7 | 0.00 | 0.2374 | 0.5 | 40.95x |
| 16 | 49,152 | 0.434 | 0.0057 | 76.1 | 0.00 | 0.2361 | 1.8 | 41.39x |
| 64 | 196,608 | 1.737 | 0.0071 | 244.6 | 0.00 | 0.2517 | 6.9 | 35.45x |
| 256 | 786,432 | 6.947 | 0.0091 | 765.5 | 0.00 | 0.2191 | 31.7 | 24.15x |
| 1,024 | 3,145,728 | 27.787 | 0.0392 | 709.4 | 0.00 | 0.2811 | 98.9 | 7.18x |

## float16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.055 | 0.0054 | 10.3 | 0.00 | 0.2808 | 0.2 | 52.48x |
| 16 | 49,152 | 0.221 | 0.0061 | 36.0 | 0.00 | 0.2746 | 0.8 | 44.68x |
| 64 | 196,608 | 0.885 | 0.0069 | 129.0 | 0.00 | 0.2686 | 3.3 | 39.16x |
| 256 | 786,432 | 3.539 | 0.0084 | 420.0 | 0.00 | 0.2548 | 13.9 | 30.25x |
| 1,024 | 3,145,728 | 14.156 | 0.0216 | 654.3 | 0.00 | 0.3289 | 43.0 | 15.20x |

## bfloat16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.055 | 0.0056 | 9.8 | 0.00 | 0.2803 | 0.2 | 49.66x |
| 16 | 49,152 | 0.221 | 0.0078 | 28.4 | 0.00 | 0.2889 | 0.8 | 37.15x |
| 64 | 196,608 | 0.885 | 0.0066 | 133.1 | 0.00 | 0.2667 | 3.3 | 40.13x |
| 256 | 786,432 | 3.539 | 0.0134 | 264.7 | 0.00 | 0.2832 | 12.5 | 21.19x |
| 1,024 | 3,145,728 | 14.156 | 0.0366 | 387.2 | 0.00 | 0.4648 | 30.5 | 12.71x |
