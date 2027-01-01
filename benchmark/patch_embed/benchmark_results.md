# Patch Embed Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 2304
- Bytes moved: x + weight + output bytes (flattened patch path; GEMM delegated to linear)

## float32

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 FMA)

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 393,216 | 9.830 | 0.0714 | 137.7 | 12.69 | 36.6% | 0.0749 | 131.2 | 12.10 | 34.8% | 1.05x |
| 1,024 | 1,572,864 | 18.088 | 0.1870 | 96.7 | 19.38 | 55.8% | 0.2135 | 84.7 | 16.98 | 48.9% | 1.14x |
| 4,096 | 6,291,456 | 51.118 | 0.7383 | 69.2 | 19.63 | 56.6% | 0.7716 | 66.2 | 18.79 | 54.1% | 1.05x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 393,216 | 4.915 | 0.0244 | 201.7 | 37.19 | 53.6% | 0.0214 | 229.2 | 42.24 | 60.8% | 0.88x |
| 1,024 | 1,572,864 | 9.044 | 0.0720 | 125.6 | 50.33 | 72.5% | 0.0921 | 98.2 | 39.35 | 56.7% | 1.28x |
| 4,096 | 6,291,456 | 25.559 | 0.2451 | 104.3 | 59.15 | 85.2% | 0.2333 | 109.6 | 62.13 | 89.5% | 0.95x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 393,216 | 4.915 | 0.0243 | 202.5 | 37.33 | 53.8% | 0.0197 | 249.8 | 46.05 | 66.3% | 0.81x |
| 1,024 | 1,572,864 | 9.044 | 0.0668 | 135.4 | 54.25 | 78.1% | 0.1097 | 82.4 | 33.02 | 47.6% | 1.64x |
| 4,096 | 6,291,456 | 25.559 | 0.2281 | 112.1 | 63.56 | 91.6% | 0.2238 | 114.2 | 64.77 | 93.3% | 0.98x |
