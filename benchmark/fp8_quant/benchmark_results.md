# per_token_group_quant_fp8 (D=2048, group=128, E4M3FN, eps=1e-10) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 2
- Bytes moved: x read + fp8 write + fp32 group scales write (baseline: torch amax/scale/clamp/cast)

## float32

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 131,072 | 0.659 | 0.0498 | 13.3 | 0.01 | 0.0745 | 8.9 | 1.50x |
| 256 | 524,288 | 2.638 | 0.0504 | 52.4 | 0.02 | 0.1211 | 21.8 | 2.40x |
| 1,024 | 2,097,152 | 10.551 | 0.1112 | 94.9 | 0.04 | 0.1924 | 54.9 | 1.73x |

## float16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 131,072 | 0.397 | 0.0506 | 7.9 | 0.01 | 0.1759 | 2.3 | 3.48x |
| 256 | 524,288 | 1.589 | 0.0508 | 31.3 | 0.02 | 0.0764 | 20.8 | 1.51x |
| 1,024 | 2,097,152 | 6.357 | 0.1075 | 59.1 | 0.04 | 0.2206 | 28.8 | 2.05x |

## bfloat16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 131,072 | 0.397 | 0.0503 | 7.9 | 0.01 | 0.0982 | 4.0 | 1.95x |
| 256 | 524,288 | 1.589 | 0.0507 | 31.4 | 0.02 | 0.1049 | 15.2 | 2.07x |
| 1,024 | 2,097,152 | 6.357 | 0.0924 | 68.8 | 0.05 | 0.2178 | 29.2 | 2.36x |
