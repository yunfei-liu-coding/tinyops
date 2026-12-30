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
| 256 | 393,216 | 9.830 | 0.0969 | 101.5 | 9.35 | 26.9% | 0.0688 | 142.8 | 13.16 | 37.9% | 0.71x |
| 1,024 | 1,572,864 | 18.088 | 0.1783 | 101.4 | 20.32 | 58.5% | 0.2118 | 85.4 | 17.11 | 49.3% | 1.19x |
| 4,096 | 6,291,456 | 51.118 | 0.7338 | 69.7 | 19.75 | 56.9% | 0.7711 | 66.3 | 18.80 | 54.2% | 1.05x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 393,216 | 4.915 | 0.0365 | 134.6 | 24.81 | 35.7% | 0.0201 | 244.8 | 45.12 | 65.0% | 0.55x |
| 1,024 | 1,572,864 | 9.044 | 0.0667 | 135.6 | 54.32 | 78.2% | 0.0849 | 106.5 | 42.69 | 61.5% | 1.27x |
| 4,096 | 6,291,456 | 25.559 | 0.2261 | 113.0 | 64.10 | 92.3% | 0.2210 | 115.7 | 65.60 | 94.5% | 0.98x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 393,216 | 4.915 | 0.0365 | 134.8 | 24.84 | 35.8% | 0.0197 | 249.5 | 45.99 | 66.2% | 0.54x |
| 1,024 | 1,572,864 | 9.044 | 0.0663 | 136.5 | 54.68 | 78.8% | 0.1085 | 83.3 | 33.39 | 48.1% | 1.64x |
| 4,096 | 6,291,456 | 25.559 | 0.2258 | 113.2 | 64.19 | 92.5% | 0.2194 | 116.5 | 66.06 | 95.1% | 0.97x |
