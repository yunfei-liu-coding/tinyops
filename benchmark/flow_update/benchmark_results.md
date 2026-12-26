# Flow Update (x + dt * v) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 2
- Bytes moved: read x + read v + write y: 3 * numel * elem_size

## float32

| numel | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 4,096 | 0.049 | 0.0055 | 8.9 | 0.00 | 0.0110 | 4.5 | 2.00x |
| 65,536 | 65,536 | 0.786 | 0.0053 | 148.3 | 0.02 | 0.0100 | 78.6 | 1.89x |
| 1,048,576 | 1,048,576 | 12.583 | 0.0188 | 669.6 | 0.11 | 0.0297 | 423.0 | 1.58x |
| 16,777,216 | 16,777,216 | 201.327 | 0.2471 | 814.6 | 0.14 | 0.4143 | 485.9 | 1.68x |

## float16

| numel | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 4,096 | 0.025 | 0.0053 | 4.6 | 0.00 | 0.0126 | 2.0 | 2.37x |
| 65,536 | 65,536 | 0.393 | 0.0085 | 46.3 | 0.02 | 0.0094 | 41.8 | 1.11x |
| 1,048,576 | 1,048,576 | 6.291 | 0.0073 | 865.4 | 0.29 | 0.0172 | 366.8 | 2.36x |
| 16,777,216 | 16,777,216 | 100.663 | 0.1261 | 798.6 | 0.27 | 0.2130 | 472.6 | 1.69x |

## bfloat16

| numel | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 4,096 | 0.025 | 0.0054 | 4.5 | 0.00 | 0.0095 | 2.6 | 1.74x |
| 65,536 | 65,536 | 0.393 | 0.0049 | 80.8 | 0.03 | 0.0091 | 43.2 | 1.87x |
| 1,048,576 | 1,048,576 | 6.291 | 0.0070 | 896.9 | 0.30 | 0.0165 | 380.4 | 2.36x |
| 16,777,216 | 16,777,216 | 100.663 | 0.1258 | 799.9 | 0.27 | 0.2130 | 472.5 | 1.69x |
