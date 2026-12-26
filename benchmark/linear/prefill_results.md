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
| 128 | 128 | 71.320 | 0.3631 | 196.4 | 11.83 | 34.1% | 0.2775 | 257.0 | 15.48 | 44.6% | 0.76x |
| 512 | 512 | 83.902 | 0.9341 | 89.8 | 18.39 | 53.0% | 0.8400 | 99.9 | 20.45 | 58.9% | 0.90x |
| 2,048 | 2,048 | 134.234 | 3.3327 | 40.3 | 20.62 | 59.4% | 3.3049 | 40.6 | 20.79 | 59.9% | 0.99x |
| 4,096 | 4,096 | 201.343 | 6.4993 | 31.0 | 21.15 | 60.9% | 7.1655 | 28.1 | 19.18 | 55.3% | 1.10x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 35.660 | 0.0907 | 393.0 | 47.34 | 68.2% | 0.1083 | 329.1 | 39.64 | 57.1% | 1.19x |
| 512 | 512 | 41.951 | 0.2869 | 146.2 | 59.88 | 86.2% | 0.2771 | 151.4 | 62.00 | 89.3% | 0.97x |
| 2,048 | 2,048 | 67.117 | 0.9816 | 68.4 | 70.01 | 100.8% | 0.9632 | 69.7 | 71.34 | 102.8% | 0.98x |
| 4,096 | 4,096 | 100.671 | 1.9184 | 52.5 | 71.64 | 103.2% | 1.9258 | 52.3 | 71.37 | 102.8% | 1.00x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 35.660 | 0.0852 | 418.6 | 50.41 | 72.6% | 0.0754 | 473.2 | 56.99 | 82.1% | 0.88x |
| 512 | 512 | 41.951 | 0.2871 | 146.1 | 59.83 | 86.2% | 0.2773 | 151.3 | 61.95 | 89.2% | 0.97x |
| 2,048 | 2,048 | 67.117 | 0.9810 | 68.4 | 70.05 | 100.9% | 0.9081 | 73.9 | 75.68 | 109.0% | 0.93x |
| 4,096 | 4,096 | 100.671 | 1.9102 | 52.7 | 71.95 | 103.6% | 1.9749 | 51.0 | 69.59 | 100.2% | 1.03x |
