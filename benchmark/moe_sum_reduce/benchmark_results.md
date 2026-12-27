# moe_sum_reduce (hidden=2560, experts=64, topk=8, block_size=64) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: read x rows + fp32 weights + write out rows: (T*k*H + T*H) * elem_size + T*k*4

## float32

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,560 | 0.092 | 0.0173 | 5.3 | 0.00 | 0.3671 | 0.3 | 21.17x |
| 8 | 20,480 | 0.738 | 0.0176 | 41.9 | 0.00 | 0.3704 | 2.0 | 21.02x |
| 32 | 81,920 | 2.950 | 0.0210 | 140.4 | 0.00 | 0.4371 | 6.7 | 20.81x |
| 128 | 327,680 | 11.801 | 0.0314 | 375.5 | 0.00 | 0.4982 | 23.7 | 15.85x |
| 512 | 1,310,720 | 47.202 | 0.1257 | 375.6 | 0.00 | 0.7519 | 62.8 | 5.98x |

## float16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,560 | 0.046 | 0.0160 | 2.9 | 0.00 | 0.3715 | 0.1 | 23.19x |
| 8 | 20,480 | 0.369 | 0.0268 | 13.7 | 0.00 | 0.4059 | 0.9 | 15.13x |
| 32 | 81,920 | 1.476 | 0.0178 | 82.7 | 0.00 | 0.4218 | 3.5 | 23.64x |
| 128 | 327,680 | 5.902 | 0.0238 | 248.2 | 0.00 | 0.5180 | 11.4 | 21.78x |
| 512 | 1,310,720 | 23.609 | 0.0920 | 256.7 | 0.00 | 0.7890 | 29.9 | 8.58x |

## bfloat16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,560 | 0.046 | 0.0170 | 2.7 | 0.00 | 0.4063 | 0.1 | 23.87x |
| 8 | 20,480 | 0.369 | 0.0271 | 13.6 | 0.00 | 0.3855 | 1.0 | 14.23x |
| 32 | 81,920 | 1.476 | 0.0180 | 82.1 | 0.00 | 0.4257 | 3.5 | 23.69x |
| 128 | 327,680 | 5.902 | 0.0236 | 250.1 | 0.00 | 0.5070 | 11.6 | 21.48x |
| 512 | 1,310,720 | 23.609 | 0.0896 | 263.4 | 0.00 | 0.8496 | 27.8 | 9.48x |
