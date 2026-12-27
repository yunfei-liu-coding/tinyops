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
| 16 | 16 | 2.623 | 0.0294 | 89.4 | 1.00 | 2.9% | 0.7809 | 3.4 | 0.04 | 0.1% | 26.60x |
| 64 | 64 | 4.202 | 0.0605 | 69.5 | 1.94 | 5.6% | 0.8264 | 5.1 | 0.14 | 0.4% | 13.66x |
| 256 | 256 | 10.519 | 0.2016 | 52.2 | 2.33 | 6.7% | 2.4837 | 4.2 | 0.19 | 0.5% | 12.32x |
| 1,024 | 1,024 | 35.783 | 0.7825 | 45.7 | 2.40 | 6.9% | 11.3818 | 3.1 | 0.17 | 0.5% | 14.54x |

## float16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA)

| seq | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 16 | 2.360 | 0.0259 | 91.2 | 1.13 | 3.3% | 0.8639 | 2.7 | 0.03 | 0.1% | 33.38x |
| 64 | 64 | 3.150 | 0.0522 | 60.4 | 2.25 | 6.5% | 0.7877 | 4.0 | 0.15 | 0.4% | 15.10x |
| 256 | 256 | 6.308 | 0.1728 | 36.5 | 2.72 | 7.8% | 4.1585 | 1.5 | 0.11 | 0.3% | 24.07x |
| 1,024 | 1,024 | 18.940 | 0.6449 | 29.4 | 2.91 | 8.4% | 10.7725 | 1.8 | 0.17 | 0.5% | 16.70x |

## bfloat16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA)

| seq | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 16 | 2.360 | 0.0317 | 74.5 | 0.93 | 2.7% | 1.1149 | 2.1 | 0.03 | 0.1% | 35.21x |
| 64 | 64 | 3.150 | 0.0509 | 61.8 | 2.31 | 6.6% | 1.3455 | 2.3 | 0.09 | 0.3% | 26.42x |
| 256 | 256 | 6.308 | 0.1671 | 37.8 | 2.81 | 8.1% | 3.0520 | 2.1 | 0.15 | 0.4% | 18.27x |
| 1,024 | 1,024 | 18.940 | 0.6447 | 29.4 | 2.91 | 8.4% | 9.9374 | 1.9 | 0.19 | 0.5% | 15.41x |
