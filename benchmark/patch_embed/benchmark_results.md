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
| 256 | 393,216 | 9.830 | 0.0710 | 138.4 | 12.76 | 36.8% | 0.0707 | 139.0 | 12.81 | 36.9% | 1.00x |
| 1,024 | 1,572,864 | 18.088 | 0.1857 | 97.4 | 19.51 | 56.2% | 0.2143 | 84.4 | 16.91 | 48.7% | 1.15x |
| 4,096 | 6,291,456 | 51.118 | 0.7384 | 69.2 | 19.63 | 56.6% | 0.7785 | 65.7 | 18.62 | 53.6% | 1.05x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 393,216 | 4.915 | 0.0245 | 200.8 | 37.01 | 53.3% | 0.0201 | 244.3 | 45.03 | 64.9% | 0.82x |
| 1,024 | 1,572,864 | 9.044 | 0.0675 | 134.0 | 53.68 | 77.3% | 0.0869 | 104.0 | 41.69 | 60.0% | 1.29x |
| 4,096 | 6,291,456 | 25.559 | 0.2309 | 110.7 | 62.79 | 90.4% | 0.2241 | 114.0 | 64.68 | 93.2% | 0.97x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 393,216 | 4.915 | 0.0242 | 202.7 | 37.37 | 53.8% | 0.0198 | 247.8 | 45.68 | 65.8% | 0.82x |
| 1,024 | 1,572,864 | 9.044 | 0.0670 | 135.1 | 54.13 | 78.0% | 0.1098 | 82.3 | 32.99 | 47.5% | 1.64x |
| 4,096 | 6,291,456 | 25.559 | 0.2280 | 112.1 | 63.57 | 91.6% | 0.2225 | 114.9 | 65.16 | 93.9% | 0.98x |
