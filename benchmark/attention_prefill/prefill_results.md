# Attention Prefill (B=1, Hq=8, Hk=2, D=128, causal) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 4096
- Bytes moved: q + k + v + out read/write

## float32

| S | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 512 | 5.243 | 0.1292 | 40.6 | 4.16 | 0.1505 | 34.8 | 1.16x |
| 1,024 | 1,024 | 10.486 | 0.3872 | 27.1 | 5.55 | 0.4262 | 24.6 | 1.10x |
| 2,048 | 2,048 | 20.972 | 1.0769 | 19.5 | 7.98 | 1.1028 | 19.0 | 1.02x |
| 4,096 | 4,096 | 41.943 | 3.8376 | 10.9 | 8.96 | 3.7018 | 11.3 | 0.96x |

## float16

| S | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 512 | 2.621 | 0.0440 | 59.6 | 12.23 | 0.0359 | 73.0 | 0.82x |
| 1,024 | 1,024 | 5.243 | 0.1120 | 46.8 | 19.20 | 0.0804 | 65.2 | 0.72x |
| 2,048 | 2,048 | 10.486 | 0.3116 | 33.6 | 27.58 | 0.1867 | 56.2 | 0.60x |
| 4,096 | 4,096 | 20.972 | 0.9291 | 22.6 | 36.99 | 0.6076 | 34.5 | 0.65x |

## bfloat16

| S | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 512 | 2.621 | 0.0441 | 59.5 | 12.20 | 0.0365 | 71.9 | 0.83x |
| 1,024 | 1,024 | 5.243 | 0.1118 | 46.9 | 19.22 | 0.0806 | 65.1 | 0.72x |
| 2,048 | 2,048 | 10.486 | 0.3120 | 33.6 | 27.55 | 0.1867 | 56.2 | 0.60x |
| 4,096 | 4,096 | 20.972 | 0.9308 | 22.5 | 36.92 | 0.6076 | 34.5 | 0.65x |
