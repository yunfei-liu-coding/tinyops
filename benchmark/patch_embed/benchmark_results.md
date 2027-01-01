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
| 256 | 393,216 | 9.830 | 0.0708 | 138.9 | 12.80 | 36.9% | 0.0689 | 142.7 | 13.15 | 37.9% | 0.97x |
| 1,024 | 1,572,864 | 18.088 | 0.1842 | 98.2 | 19.67 | 56.7% | 0.2126 | 85.1 | 17.05 | 49.1% | 1.15x |
| 4,096 | 6,291,456 | 51.118 | 0.6875 | 74.4 | 21.08 | 60.7% | 0.7715 | 66.3 | 18.79 | 54.1% | 1.12x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 393,216 | 4.915 | 0.0195 | 251.6 | 46.38 | 66.8% | 0.0197 | 249.9 | 46.06 | 66.3% | 1.01x |
| 1,024 | 1,572,864 | 9.044 | 0.0583 | 155.1 | 62.17 | 89.5% | 0.0856 | 105.7 | 42.36 | 61.0% | 1.47x |
| 4,096 | 6,291,456 | 25.559 | 0.2117 | 120.7 | 68.47 | 98.6% | 0.2208 | 115.8 | 65.65 | 94.6% | 1.04x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 393,216 | 4.915 | 0.0191 | 257.2 | 47.41 | 68.3% | 0.0196 | 250.6 | 46.18 | 66.5% | 1.03x |
| 1,024 | 1,572,864 | 9.044 | 0.0584 | 154.9 | 62.08 | 89.4% | 0.1093 | 82.7 | 33.16 | 47.8% | 1.87x |
| 4,096 | 6,291,456 | 25.559 | 0.2119 | 120.6 | 68.41 | 98.5% | 0.2208 | 115.8 | 65.65 | 94.6% | 1.04x |
