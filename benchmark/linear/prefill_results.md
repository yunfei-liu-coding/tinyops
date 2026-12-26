# Linear Prefill (N = K = 4096) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 33554432
- Bytes moved: x + weight + bias + out read/write

## float32

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 71.320 | 0.3650 | 195.4 | 11.77 | 0.2775 | 257.0 | 0.76x |
| 512 | 512 | 83.902 | 0.9349 | 89.7 | 18.38 | 0.8440 | 99.4 | 0.90x |
| 2,048 | 2,048 | 134.234 | 3.2575 | 41.2 | 21.10 | 3.2862 | 40.8 | 1.01x |
| 4,096 | 4,096 | 201.343 | 6.7580 | 29.8 | 20.34 | 7.2235 | 27.9 | 1.07x |

## float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 35.660 | 0.0928 | 384.4 | 46.29 | 0.1151 | 309.8 | 1.24x |
| 512 | 512 | 41.951 | 0.2937 | 142.8 | 58.50 | 0.2818 | 148.9 | 0.96x |
| 2,048 | 2,048 | 67.117 | 0.9816 | 68.4 | 70.01 | 0.9423 | 71.2 | 0.96x |
| 4,096 | 4,096 | 100.671 | 1.9356 | 52.0 | 71.01 | 1.9254 | 52.3 | 0.99x |

## bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 35.660 | 0.0856 | 416.6 | 50.17 | 0.0756 | 471.9 | 0.88x |
| 512 | 512 | 41.951 | 0.2871 | 146.1 | 59.83 | 0.2787 | 150.5 | 0.97x |
| 2,048 | 2,048 | 67.117 | 0.9814 | 68.4 | 70.02 | 0.8942 | 75.1 | 0.91x |
| 4,096 | 4,096 | 100.671 | 1.9180 | 52.5 | 71.66 | 1.9915 | 50.6 | 1.04x |
