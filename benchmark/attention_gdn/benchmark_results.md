# GDN Prefill (recurrent fused kernel) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 1835008
- Bytes moved: q/k/v/a/b/out + initial/output state (fp32) read+write

## float32

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA)

| seq | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 16 | 2.623 | 0.0291 | 90.2 | 1.01 | 2.9% | 1.0210 | 2.6 | 0.03 | 0.1% | 35.09x |
| 64 | 64 | 4.202 | 0.0593 | 70.9 | 1.98 | 5.7% | 0.7509 | 5.6 | 0.16 | 0.5% | 12.66x |
| 256 | 256 | 10.519 | 0.2013 | 52.3 | 2.33 | 6.7% | 2.4381 | 4.3 | 0.19 | 0.6% | 12.11x |
| 1,024 | 1,024 | 35.783 | 0.7803 | 45.9 | 2.41 | 6.9% | 9.1259 | 3.9 | 0.21 | 0.6% | 11.70x |

## float16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA)

| seq | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 16 | 2.360 | 0.0297 | 79.5 | 0.99 | 2.8% | 0.8692 | 2.7 | 0.03 | 0.1% | 29.28x |
| 64 | 64 | 3.150 | 0.0515 | 61.1 | 2.28 | 6.6% | 0.7395 | 4.3 | 0.16 | 0.5% | 14.35x |
| 256 | 256 | 6.308 | 0.1729 | 36.5 | 2.72 | 7.8% | 2.4689 | 2.6 | 0.19 | 0.5% | 14.28x |
| 1,024 | 1,024 | 18.940 | 0.6474 | 29.3 | 2.90 | 8.4% | 9.0373 | 2.1 | 0.21 | 0.6% | 13.96x |

## bfloat16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA)

| seq | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 16 | 2.360 | 0.0260 | 90.9 | 1.13 | 3.3% | 0.9489 | 2.5 | 0.03 | 0.1% | 36.54x |
| 64 | 64 | 3.150 | 0.0519 | 60.7 | 2.26 | 6.5% | 1.0353 | 3.0 | 0.11 | 0.3% | 19.96x |
| 256 | 256 | 6.308 | 0.1676 | 37.6 | 2.80 | 8.1% | 3.9578 | 1.6 | 0.12 | 0.3% | 23.61x |
| 1,024 | 1,024 | 18.940 | 0.6472 | 29.3 | 2.90 | 8.4% | 9.4638 | 2.0 | 0.20 | 0.6% | 14.62x |
