# Attention Prefill (B=1, Hq=8, Hk=2, D=128, causal) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 4096
- Bytes moved: q + k + v + out read/write

## float32

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 FMA)

| S | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 512 | 5.243 | 0.1259 | 41.6 | 4.27 | 12.3% | 0.1501 | 34.9 | 3.58 | 10.3% | 1.19x |
| 1,024 | 1,024 | 10.486 | 0.3644 | 28.8 | 5.90 | 17.0% | 0.4258 | 24.6 | 5.05 | 14.5% | 1.17x |
| 2,048 | 2,048 | 20.972 | 1.1728 | 17.9 | 7.33 | 21.1% | 1.2773 | 16.4 | 6.73 | 19.4% | 1.09x |
| 4,096 | 4,096 | 41.943 | 3.7868 | 11.1 | 9.08 | 26.1% | 3.7117 | 11.3 | 9.26 | 26.7% | 0.98x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| S | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 512 | 2.621 | 0.0333 | 78.6 | 16.13 | 23.2% | 0.0358 | 73.2 | 15.02 | 21.6% | 1.07x |
| 1,024 | 1,024 | 5.243 | 0.0806 | 65.1 | 26.68 | 38.4% | 0.0806 | 65.1 | 26.68 | 38.4% | 1.00x |
| 2,048 | 2,048 | 10.486 | 0.1867 | 56.2 | 46.03 | 66.3% | 0.1874 | 56.0 | 45.86 | 66.1% | 1.00x |
| 4,096 | 4,096 | 20.972 | 0.5536 | 37.9 | 62.08 | 89.4% | 0.6042 | 34.7 | 56.89 | 81.9% | 1.09x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| S | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 512 | 2.621 | 0.0335 | 78.2 | 16.04 | 23.1% | 0.0360 | 72.7 | 14.93 | 21.5% | 1.07x |
| 1,024 | 1,024 | 5.243 | 0.0803 | 65.3 | 26.76 | 38.5% | 0.0806 | 65.1 | 26.68 | 38.4% | 1.00x |
| 2,048 | 2,048 | 10.486 | 0.1871 | 56.1 | 45.95 | 66.2% | 0.1871 | 56.1 | 45.95 | 66.2% | 1.00x |
| 4,096 | 4,096 | 20.972 | 0.5540 | 37.9 | 62.04 | 89.4% | 0.6106 | 34.3 | 56.28 | 81.1% | 1.10x |
