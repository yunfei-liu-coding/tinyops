# GDN Prefill (recurrent fused kernel) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 1835008
- Bytes moved: q/k/v/a/b/out + initial/output state (fp32) read+write

## float32

| seq | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 16 | 2.623 | 0.0292 | 89.9 | 1.01 | 1.0082 | 2.6 | 34.53x |
| 64 | 64 | 4.202 | 0.0987 | 42.6 | 1.19 | 0.8385 | 5.0 | 8.49x |
| 256 | 256 | 10.519 | 0.3869 | 27.2 | 1.21 | 2.8170 | 3.7 | 7.28x |
| 1,024 | 1,024 | 35.783 | 1.5942 | 22.4 | 1.18 | 14.4630 | 2.5 | 9.07x |

## float16

| seq | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 16 | 2.360 | 0.0261 | 90.4 | 1.12 | 0.9892 | 2.4 | 37.90x |
| 64 | 64 | 3.150 | 0.0871 | 36.1 | 1.35 | 0.9454 | 3.3 | 10.85x |
| 256 | 256 | 6.308 | 0.3400 | 18.6 | 1.38 | 3.0710 | 2.1 | 9.03x |
| 1,024 | 1,024 | 18.940 | 1.4053 | 13.5 | 1.34 | 10.9763 | 1.7 | 7.81x |

## bfloat16

| seq | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 16 | 2.360 | 0.0261 | 90.4 | 1.12 | 1.0737 | 2.2 | 41.11x |
| 64 | 64 | 3.150 | 0.0874 | 36.0 | 1.34 | 1.2295 | 2.6 | 14.07x |
| 256 | 256 | 6.308 | 0.3416 | 18.5 | 1.38 | 2.5523 | 2.5 | 7.47x |
| 1,024 | 1,024 | 18.940 | 1.4109 | 13.4 | 1.33 | 11.0469 | 1.7 | 7.83x |
