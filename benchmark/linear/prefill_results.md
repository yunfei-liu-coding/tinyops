# Linear Prefill (N = K = 4096) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 33554432
- Bytes moved: x + weight + bias + out read/write

## float32

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 FMA)

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 71.320 | 0.3049 | 233.9 | 14.08 | 40.6% | 0.2775 | 257.0 | 15.48 | 44.6% | 0.91x |
| 512 | 512 | 83.902 | 0.9357 | 89.7 | 18.36 | 52.9% | 0.8387 | 100.0 | 20.49 | 59.0% | 0.90x |
| 2,048 | 2,048 | 134.234 | 3.2539 | 41.3 | 21.12 | 60.8% | 3.3659 | 39.9 | 20.42 | 58.8% | 1.03x |
| 4,096 | 4,096 | 201.343 | 6.2476 | 32.2 | 22.00 | 63.4% | 6.7754 | 29.7 | 20.28 | 58.4% | 1.08x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 35.660 | 0.0958 | 372.1 | 44.81 | 64.5% | 0.1081 | 329.8 | 39.72 | 57.2% | 1.13x |
| 512 | 512 | 41.951 | 0.2865 | 146.4 | 59.96 | 86.4% | 0.2761 | 152.0 | 62.23 | 89.6% | 0.96x |
| 2,048 | 2,048 | 67.117 | 0.9777 | 68.6 | 70.29 | 101.2% | 0.9622 | 69.8 | 71.42 | 102.9% | 0.98x |
| 4,096 | 4,096 | 100.671 | 1.9499 | 51.6 | 70.49 | 101.5% | 1.9360 | 52.0 | 70.99 | 102.3% | 0.99x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 35.660 | 0.0860 | 414.6 | 49.93 | 71.9% | 0.0754 | 473.2 | 56.99 | 82.1% | 0.88x |
| 512 | 512 | 41.951 | 0.2861 | 146.6 | 60.05 | 86.5% | 0.2765 | 151.7 | 62.14 | 89.5% | 0.97x |
| 2,048 | 2,048 | 67.117 | 0.9775 | 68.7 | 70.30 | 101.3% | 0.9073 | 74.0 | 75.74 | 109.1% | 0.93x |
| 4,096 | 4,096 | 100.671 | 1.9257 | 52.3 | 71.37 | 102.8% | 1.9823 | 50.8 | 69.33 | 99.9% | 1.03x |
