# GDN Decode (state pool) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 1835008
- Bytes moved: q/k/v/a/b/out + state pool read+write (fp32)

## float32

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA)

| batch | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2.130 | 0.0091 | 235.4 | 0.20 | 0.6% | 0.3489 | 6.1 | 0.01 | 0.0% | 38.56x |
| 8 | 8 | 17.040 | 0.0274 | 623.0 | 0.54 | 1.5% | 0.3533 | 48.2 | 0.04 | 0.1% | 12.92x |
| 32 | 32 | 68.162 | 0.0909 | 749.9 | 0.65 | 1.9% | 0.4834 | 141.0 | 0.12 | 0.3% | 5.32x |
| 64 | 64 | 136.323 | 0.1874 | 727.5 | 0.63 | 1.8% | 0.8084 | 168.6 | 0.15 | 0.4% | 4.31x |

## float16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA)

| batch | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2.114 | 0.0160 | 132.1 | 0.11 | 0.3% | 0.4033 | 5.2 | 0.00 | 0.0% | 25.21x |
| 8 | 8 | 16.909 | 0.0267 | 632.7 | 0.55 | 1.6% | 0.4019 | 42.1 | 0.04 | 0.1% | 15.04x |
| 32 | 32 | 67.635 | 0.0892 | 758.6 | 0.66 | 1.9% | 0.5129 | 131.9 | 0.11 | 0.3% | 5.75x |
| 64 | 64 | 135.270 | 0.1777 | 761.2 | 0.66 | 1.9% | 1.1476 | 117.9 | 0.10 | 0.3% | 6.46x |

## bfloat16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA)

| batch | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2.114 | 0.0090 | 234.9 | 0.20 | 0.6% | 0.3824 | 5.5 | 0.00 | 0.0% | 42.50x |
| 8 | 8 | 16.909 | 0.0266 | 635.1 | 0.55 | 1.6% | 0.4310 | 39.2 | 0.03 | 0.1% | 16.19x |
| 32 | 32 | 67.635 | 0.0892 | 758.6 | 0.66 | 1.9% | 0.5453 | 124.0 | 0.11 | 0.3% | 6.12x |
| 64 | 64 | 135.270 | 0.1778 | 760.7 | 0.66 | 1.9% | 0.8446 | 160.2 | 0.14 | 0.4% | 4.75x |
