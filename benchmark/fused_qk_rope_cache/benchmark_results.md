# fused_qk_rope_reshape_and_cache (Hq=16, Hk=4, head_dim=128, block_size=16) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 6
- Bytes moved: read q/k/v + cos/sin rows, write q_out/k_out + paged k/v cache rows

## float32

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.109 | 0.0202 | 5.4 | 0.00 | 0.4963 | 0.2 | 24.59x |
| 16 | 49,152 | 0.434 | 0.0303 | 14.3 | 0.00 | 0.4955 | 0.9 | 16.37x |
| 64 | 196,608 | 1.737 | 0.0206 | 84.3 | 0.00 | 0.5229 | 3.3 | 25.38x |
| 256 | 786,432 | 6.947 | 0.1045 | 66.5 | 0.00 | 0.5395 | 12.9 | 5.16x |
| 1,024 | 3,145,728 | 27.787 | 0.0446 | 623.2 | 0.00 | 0.6512 | 42.7 | 14.61x |

## float16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.055 | 0.0295 | 1.9 | 0.00 | 0.5981 | 0.1 | 20.28x |
| 16 | 49,152 | 0.221 | 0.0157 | 14.0 | 0.00 | 0.5839 | 0.4 | 37.07x |
| 64 | 196,608 | 0.885 | 0.0109 | 80.9 | 0.00 | 0.3047 | 2.9 | 27.88x |
| 256 | 786,432 | 3.539 | 0.0176 | 200.6 | 0.00 | 0.3012 | 11.8 | 17.07x |
| 1,024 | 3,145,728 | 14.156 | 0.0491 | 288.5 | 0.00 | 0.4433 | 31.9 | 9.03x |

## bfloat16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.055 | 0.0125 | 4.4 | 0.00 | 0.3366 | 0.2 | 26.94x |
| 16 | 49,152 | 0.221 | 0.0108 | 20.5 | 0.00 | 0.5431 | 0.4 | 50.25x |
| 64 | 196,608 | 0.885 | 0.0304 | 29.1 | 0.00 | 0.5369 | 1.6 | 17.65x |
| 256 | 786,432 | 3.539 | 0.0304 | 116.2 | 0.00 | 0.5725 | 6.2 | 18.80x |
| 1,024 | 3,145,728 | 14.156 | 0.0521 | 271.8 | 0.00 | 0.4462 | 31.7 | 8.57x |
