# GDN Decode (state pool) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 1835008
- Bytes moved: q/k/v/a/b/out + state pool read+write (fp32)

## float32

| batch | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2.130 | 0.0154 | 138.1 | 0.12 | 0.4102 | 5.2 | 26.60x |
| 8 | 8 | 17.040 | 0.0272 | 627.5 | 0.54 | 0.3942 | 43.2 | 14.52x |
| 32 | 32 | 68.162 | 0.0909 | 749.8 | 0.65 | 0.4759 | 143.2 | 5.24x |
| 64 | 64 | 136.323 | 0.1879 | 725.7 | 0.63 | 0.8097 | 168.4 | 4.31x |

## float16

| batch | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2.114 | 0.0091 | 232.2 | 0.20 | 0.4098 | 5.2 | 45.02x |
| 8 | 8 | 16.909 | 0.0266 | 635.8 | 0.55 | 0.3759 | 45.0 | 14.13x |
| 32 | 32 | 67.635 | 0.0889 | 760.6 | 0.66 | 0.5631 | 120.1 | 6.33x |
| 64 | 64 | 135.270 | 0.1776 | 761.5 | 0.66 | 0.8447 | 160.1 | 4.76x |

## bfloat16

| batch | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2.114 | 0.0097 | 217.1 | 0.19 | 0.4542 | 4.7 | 46.66x |
| 8 | 8 | 16.909 | 0.0266 | 635.2 | 0.55 | 0.4002 | 42.2 | 15.04x |
| 32 | 32 | 67.635 | 0.0889 | 760.9 | 0.66 | 0.5204 | 130.0 | 5.85x |
| 64 | 64 | 135.270 | 0.1776 | 761.6 | 0.66 | 0.8496 | 159.2 | 4.78x |
