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
| 1 | 1 | 2.130 | 0.0090 | 237.0 | 0.20 | 0.6% | 0.3151 | 6.8 | 0.01 | 0.0% | 35.06x |
| 8 | 8 | 17.040 | 0.0268 | 636.2 | 0.55 | 1.6% | 0.3154 | 54.0 | 0.05 | 0.1% | 11.78x |
| 32 | 32 | 68.162 | 0.0910 | 749.1 | 0.65 | 1.9% | 0.4722 | 144.4 | 0.12 | 0.4% | 5.19x |
| 64 | 64 | 136.323 | 0.1881 | 724.7 | 0.62 | 1.8% | 0.8115 | 168.0 | 0.14 | 0.4% | 4.31x |

## float16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA)

| batch | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2.114 | 0.0114 | 186.1 | 0.16 | 0.5% | 0.3778 | 5.6 | 0.00 | 0.0% | 33.27x |
| 8 | 8 | 16.909 | 0.0266 | 636.9 | 0.55 | 1.6% | 0.3896 | 43.4 | 0.04 | 0.1% | 14.67x |
| 32 | 32 | 67.635 | 0.0890 | 760.0 | 0.66 | 1.9% | 0.5269 | 128.4 | 0.11 | 0.3% | 5.92x |
| 64 | 64 | 135.270 | 0.1777 | 761.0 | 0.66 | 1.9% | 0.8409 | 160.9 | 0.14 | 0.4% | 4.73x |

## bfloat16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA)

| batch | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2.114 | 0.0157 | 134.5 | 0.12 | 0.3% | 0.3907 | 5.4 | 0.00 | 0.0% | 24.86x |
| 8 | 8 | 16.909 | 0.0298 | 567.4 | 0.49 | 1.4% | 0.3539 | 47.8 | 0.04 | 0.1% | 11.87x |
| 32 | 32 | 67.635 | 0.0890 | 760.2 | 0.66 | 1.9% | 0.5016 | 134.8 | 0.12 | 0.3% | 5.64x |
| 64 | 64 | 135.270 | 0.1776 | 761.6 | 0.66 | 1.9% | 0.8392 | 161.2 | 0.14 | 0.4% | 4.72x |
