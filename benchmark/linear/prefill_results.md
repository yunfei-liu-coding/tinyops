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
| 128 | 128 | 71.320 | 0.2310 | 308.7 | 18.59 | 53.6% | 0.2775 | 257.0 | 15.48 | 44.6% | 1.20x |
| 512 | 512 | 83.902 | 0.9337 | 89.9 | 18.40 | 53.0% | 0.8387 | 100.0 | 20.49 | 59.0% | 0.90x |
| 2,048 | 2,048 | 134.234 | 3.2913 | 40.8 | 20.88 | 60.1% | 3.3096 | 40.6 | 20.76 | 59.8% | 1.01x |
| 4,096 | 4,096 | 201.343 | 6.2491 | 32.2 | 21.99 | 63.4% | 6.7985 | 29.6 | 20.22 | 58.2% | 1.09x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 35.660 | 0.0989 | 360.5 | 43.42 | 62.5% | 0.1083 | 329.1 | 39.64 | 57.1% | 1.10x |
| 512 | 512 | 41.951 | 0.2873 | 146.0 | 59.79 | 86.1% | 0.2773 | 151.3 | 61.95 | 89.2% | 0.97x |
| 2,048 | 2,048 | 67.117 | 0.9816 | 68.4 | 70.01 | 100.8% | 0.9589 | 70.0 | 71.67 | 103.2% | 0.98x |
| 4,096 | 4,096 | 100.671 | 1.9192 | 52.5 | 71.61 | 103.1% | 1.9251 | 52.3 | 71.39 | 102.8% | 1.00x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 35.660 | 0.0856 | 416.6 | 50.17 | 72.3% | 0.0758 | 470.6 | 56.68 | 81.6% | 0.89x |
| 512 | 512 | 41.951 | 0.2873 | 146.0 | 59.79 | 86.1% | 0.2777 | 151.1 | 61.86 | 89.1% | 0.97x |
| 2,048 | 2,048 | 67.117 | 0.9816 | 68.4 | 70.01 | 100.8% | 0.9077 | 73.9 | 75.71 | 109.0% | 0.92x |
| 4,096 | 4,096 | 100.671 | 1.9147 | 52.6 | 71.78 | 103.4% | 1.9909 | 50.6 | 69.03 | 99.4% | 1.04x |
