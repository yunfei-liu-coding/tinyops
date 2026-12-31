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
| 128 | 128 | 71.320 | 0.3486 | 204.6 | 12.32 | 35.5% | 0.2775 | 257.0 | 15.48 | 44.6% | 0.80x |
| 512 | 512 | 83.902 | 0.9335 | 89.9 | 18.40 | 53.0% | 0.8389 | 100.0 | 20.48 | 59.0% | 0.90x |
| 2,048 | 2,048 | 134.234 | 3.2807 | 40.9 | 20.95 | 60.3% | 3.3120 | 40.5 | 20.75 | 59.8% | 1.01x |
| 4,096 | 4,096 | 201.343 | 6.2317 | 32.3 | 22.05 | 63.5% | 6.7848 | 29.7 | 20.26 | 58.4% | 1.09x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 35.660 | 0.0895 | 398.4 | 47.99 | 69.1% | 0.1081 | 329.8 | 39.72 | 57.2% | 1.21x |
| 512 | 512 | 41.951 | 0.2863 | 146.5 | 60.00 | 86.4% | 0.2761 | 152.0 | 62.23 | 89.6% | 0.96x |
| 2,048 | 2,048 | 67.117 | 0.9779 | 68.6 | 70.27 | 101.2% | 0.9687 | 69.3 | 70.94 | 102.2% | 0.99x |
| 4,096 | 4,096 | 100.671 | 1.9481 | 51.7 | 70.55 | 101.6% | 1.9065 | 52.8 | 72.09 | 103.8% | 0.98x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 35.660 | 0.0858 | 415.6 | 50.05 | 72.1% | 0.0754 | 473.2 | 56.99 | 82.1% | 0.88x |
| 512 | 512 | 41.951 | 0.2861 | 146.6 | 60.05 | 86.5% | 0.2767 | 151.6 | 62.09 | 89.4% | 0.97x |
| 2,048 | 2,048 | 67.117 | 0.9777 | 68.6 | 70.29 | 101.2% | 0.9288 | 72.3 | 73.99 | 106.6% | 0.95x |
| 4,096 | 4,096 | 100.671 | 1.9384 | 51.9 | 70.90 | 102.1% | 1.9825 | 50.8 | 69.33 | 99.9% | 1.02x |
