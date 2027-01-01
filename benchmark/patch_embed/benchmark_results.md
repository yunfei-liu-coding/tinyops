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
| 256 | 393,216 | 9.830 | 0.0967 | 101.6 | 9.36 | 27.0% | 0.0689 | 142.6 | 13.15 | 37.9% | 0.71x |
| 1,024 | 1,572,864 | 18.088 | 0.1859 | 97.3 | 19.49 | 56.1% | 0.2135 | 84.7 | 16.97 | 48.9% | 1.15x |
| 4,096 | 6,291,456 | 51.118 | 0.7386 | 69.2 | 19.62 | 56.5% | 0.7713 | 66.3 | 18.79 | 54.1% | 1.04x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 393,216 | 4.915 | 0.0247 | 198.9 | 36.67 | 52.8% | 0.0197 | 249.4 | 45.97 | 66.2% | 0.80x |
| 1,024 | 1,572,864 | 9.044 | 0.0667 | 135.6 | 54.32 | 78.2% | 0.0856 | 105.7 | 42.34 | 61.0% | 1.28x |
| 4,096 | 6,291,456 | 25.559 | 0.2278 | 112.2 | 63.62 | 91.6% | 0.2218 | 115.2 | 65.36 | 94.1% | 0.97x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 393,216 | 4.915 | 0.0307 | 160.3 | 29.55 | 42.6% | 0.0283 | 173.7 | 32.01 | 46.1% | 0.92x |
| 1,024 | 1,572,864 | 9.044 | 0.0667 | 135.6 | 54.34 | 78.3% | 0.1096 | 82.5 | 33.06 | 47.6% | 1.64x |
| 4,096 | 6,291,456 | 25.559 | 0.2278 | 112.2 | 63.62 | 91.6% | 0.2200 | 116.2 | 65.89 | 94.9% | 0.97x |
