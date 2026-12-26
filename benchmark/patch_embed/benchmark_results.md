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
| 256 | 393,216 | 9.830 | 0.0965 | 101.8 | 9.38 | 27.0% | 0.0681 | 144.3 | 13.30 | 38.3% | 0.71x |
| 1,024 | 1,572,864 | 18.088 | 0.1844 | 98.1 | 19.65 | 56.6% | 0.2151 | 84.1 | 16.85 | 48.5% | 1.17x |
| 4,096 | 6,291,456 | 51.118 | 0.7462 | 68.5 | 19.43 | 56.0% | 0.7784 | 65.7 | 18.62 | 53.6% | 1.04x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 393,216 | 4.915 | 0.0370 | 132.9 | 24.49 | 35.3% | 0.0201 | 244.6 | 45.08 | 64.9% | 0.54x |
| 1,024 | 1,572,864 | 9.044 | 0.0678 | 133.5 | 53.48 | 77.0% | 0.0874 | 103.5 | 41.46 | 59.7% | 1.29x |
| 4,096 | 6,291,456 | 25.559 | 0.2328 | 109.8 | 62.26 | 89.7% | 0.2227 | 114.8 | 65.10 | 93.8% | 0.96x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 393,216 | 4.915 | 0.0370 | 132.8 | 24.48 | 35.3% | 0.0198 | 248.8 | 45.85 | 66.0% | 0.53x |
| 1,024 | 1,572,864 | 9.044 | 0.0669 | 135.2 | 54.18 | 78.0% | 0.1101 | 82.1 | 32.92 | 47.4% | 1.65x |
| 4,096 | 6,291,456 | 25.559 | 0.2286 | 111.8 | 63.41 | 91.3% | 0.2204 | 116.0 | 65.78 | 94.7% | 0.96x |
