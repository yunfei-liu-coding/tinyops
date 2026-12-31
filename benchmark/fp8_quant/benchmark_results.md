# per_token_group_quant_fp8 (D=2048, group=128, E4M3FN, eps=1e-10) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 2
- Bytes moved: x read + fp8 write + fp32 group scales write (baseline: torch amax/scale/clamp/cast)

## float32

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 131,072 | 0.659 | 0.0063 | 104.7 | 0.04 | 0.0833 | 7.9 | 13.23x |
| 256 | 524,288 | 2.638 | 0.0088 | 299.5 | 0.12 | 0.1095 | 24.1 | 12.43x |
| 1,024 | 2,097,152 | 10.551 | 0.0198 | 532.5 | 0.21 | 0.1290 | 81.8 | 6.51x |

## float16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 131,072 | 0.397 | 0.0062 | 64.1 | 0.04 | 0.0768 | 5.2 | 12.40x |
| 256 | 524,288 | 1.589 | 0.0087 | 183.7 | 0.12 | 0.0761 | 20.9 | 8.79x |
| 1,024 | 2,097,152 | 6.357 | 0.0186 | 342.0 | 0.23 | 0.1568 | 40.5 | 8.44x |

## bfloat16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 131,072 | 0.397 | 0.0062 | 64.1 | 0.04 | 0.0895 | 4.4 | 14.45x |
| 256 | 524,288 | 1.589 | 0.0086 | 184.8 | 0.12 | 0.0757 | 21.0 | 8.80x |
| 1,024 | 2,097,152 | 6.357 | 0.0188 | 338.3 | 0.22 | 0.1517 | 41.9 | 8.07x |
