# Patch Embed Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: x + weight + output bytes (flattened patch path; GEMM delegated to linear)

## float32

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 393,216 | 9.830 | 0.1602 | 61.4 | 5.65 | 0.0689 | 142.8 | 0.43x |
| 1,024 | 1,572,864 | 18.088 | 0.1856 | 97.5 | 19.52 | 0.2124 | 85.1 | 1.14x |
| 4,096 | 6,291,456 | 51.118 | 0.7395 | 69.1 | 19.60 | 0.7715 | 66.3 | 1.04x |

## float16

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 393,216 | 4.915 | 0.0630 | 78.0 | 14.37 | 0.0197 | 249.5 | 0.31x |
| 1,024 | 1,572,864 | 9.044 | 0.0665 | 136.1 | 54.52 | 0.0856 | 105.6 | 1.29x |
| 4,096 | 6,291,456 | 25.559 | 0.2274 | 112.4 | 63.74 | 0.2217 | 115.3 | 0.98x |

## bfloat16

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 393,216 | 4.915 | 0.0627 | 78.4 | 14.46 | 0.0197 | 250.1 | 0.31x |
| 1,024 | 1,572,864 | 9.044 | 0.0665 | 136.0 | 54.51 | 0.1093 | 82.7 | 1.64x |
| 4,096 | 6,291,456 | 25.559 | 0.2272 | 112.5 | 63.80 | 0.2194 | 116.5 | 0.97x |
