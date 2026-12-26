# Vision RoPE cos/sin Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: cos + sin output write: 2 * N * head_dim * 4 bytes

## float32

| num_patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 18,432 | 0.147 | 0.0068 | 21.8 | 0.00 | 0.0417 | 3.5 | 6.15x |
| 1,024 | 73,728 | 0.590 | 0.0068 | 86.7 | 0.00 | 0.0575 | 10.3 | 8.45x |
| 4,096 | 294,912 | 2.359 | 0.0065 | 360.2 | 0.00 | 0.0370 | 63.7 | 5.65x |

## float16

| num_patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 18,432 | 0.147 | 0.0068 | 21.6 | 0.00 | 0.0431 | 3.4 | 6.31x |
| 1,024 | 73,728 | 0.590 | 0.0067 | 87.5 | 0.00 | 0.0482 | 12.2 | 7.16x |
| 4,096 | 294,912 | 2.359 | 0.0064 | 367.4 | 0.00 | 0.0385 | 61.3 | 5.99x |

## bfloat16

| num_patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 18,432 | 0.147 | 0.0070 | 21.1 | 0.00 | 0.0374 | 3.9 | 5.35x |
| 1,024 | 73,728 | 0.590 | 0.0068 | 86.7 | 0.00 | 0.0527 | 11.2 | 7.74x |
| 4,096 | 294,912 | 2.359 | 0.0063 | 377.4 | 0.00 | 0.0357 | 66.1 | 5.71x |
