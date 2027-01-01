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
| 128 | 128 | 71.320 | 0.2296 | 310.7 | 18.71 | 53.9% | 0.2763 | 258.1 | 15.55 | 44.8% | 1.20x |
| 512 | 512 | 83.902 | 0.8993 | 93.3 | 19.10 | 55.0% | 0.8417 | 99.7 | 20.41 | 58.8% | 0.94x |
| 2,048 | 2,048 | 134.234 | 3.1187 | 43.0 | 22.03 | 63.5% | 3.2668 | 41.1 | 21.04 | 60.6% | 1.05x |
| 4,096 | 4,096 | 201.343 | 6.3013 | 32.0 | 21.81 | 62.8% | 7.3634 | 27.3 | 18.67 | 53.8% | 1.17x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 35.660 | 0.0874 | 408.2 | 49.16 | 70.8% | 0.1169 | 304.9 | 36.73 | 52.9% | 1.34x |
| 512 | 512 | 41.951 | 0.2897 | 144.8 | 59.30 | 85.4% | 0.2863 | 146.5 | 60.00 | 86.4% | 0.99x |
| 2,048 | 2,048 | 67.117 | 0.9519 | 70.5 | 72.19 | 104.0% | 0.9550 | 70.3 | 71.96 | 103.6% | 1.00x |
| 4,096 | 4,096 | 100.671 | 1.8624 | 54.1 | 73.80 | 106.3% | 1.9091 | 52.7 | 71.99 | 103.7% | 1.03x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 35.660 | 0.0802 | 444.4 | 53.52 | 77.1% | 0.0748 | 477.0 | 57.46 | 82.8% | 0.93x |
| 512 | 512 | 41.951 | 0.2787 | 150.5 | 61.64 | 88.8% | 0.2768 | 151.5 | 62.06 | 89.4% | 0.99x |
| 2,048 | 2,048 | 67.117 | 0.9525 | 70.5 | 72.14 | 103.9% | 0.8874 | 75.6 | 77.44 | 111.5% | 0.93x |
| 4,096 | 4,096 | 100.671 | 1.8618 | 54.1 | 73.82 | 106.3% | 1.9755 | 51.0 | 69.57 | 100.2% | 1.06x |
