# reshape_and_cache_flash (heads=2, head_dim=128, block_size=16) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: read key/value, write paged key/value cache

## float32

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1,024 | 0.016 | 0.0055 | 3.0 | 0.00 | 0.0483 | 0.3 | 8.78x |
| 16 | 4,096 | 0.066 | 0.0055 | 12.0 | 0.00 | 0.0465 | 1.4 | 8.52x |
| 64 | 16,384 | 0.262 | 0.0057 | 46.1 | 0.00 | 0.0486 | 5.4 | 8.55x |
| 256 | 65,536 | 1.049 | 0.0054 | 193.8 | 0.00 | 0.0466 | 22.5 | 8.61x |
| 1,024 | 262,144 | 4.194 | 0.0065 | 645.8 | 0.00 | 0.0457 | 91.8 | 7.03x |

## float16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1,024 | 0.008 | 0.0050 | 1.6 | 0.00 | 0.0517 | 0.2 | 10.29x |
| 16 | 4,096 | 0.033 | 0.0055 | 6.0 | 0.00 | 0.0469 | 0.7 | 8.53x |
| 64 | 16,384 | 0.131 | 0.0056 | 23.6 | 0.00 | 0.0498 | 2.6 | 8.96x |
| 256 | 65,536 | 0.524 | 0.0055 | 95.8 | 0.00 | 0.0449 | 11.7 | 8.20x |
| 1,024 | 262,144 | 2.097 | 0.0056 | 375.3 | 0.00 | 0.0471 | 44.5 | 8.43x |

## bfloat16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1,024 | 0.008 | 0.0050 | 1.6 | 0.00 | 0.0498 | 0.2 | 9.94x |
| 16 | 4,096 | 0.033 | 0.0054 | 6.1 | 0.00 | 0.0476 | 0.7 | 8.89x |
| 64 | 16,384 | 0.131 | 0.0056 | 23.5 | 0.00 | 0.0455 | 2.9 | 8.15x |
| 256 | 65,536 | 0.524 | 0.0056 | 93.3 | 0.00 | 0.0507 | 10.3 | 9.03x |
| 1,024 | 262,144 | 2.097 | 0.0057 | 366.0 | 0.00 | 0.0469 | 44.7 | 8.18x |
