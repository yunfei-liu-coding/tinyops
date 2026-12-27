# grouped_gemm (N=1024, K=2560, experts=64, topk=8, block_m=64, num_rows=num_post) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 5242880
- Bytes moved: read active x rows + active expert weights + write active y rows

## float32

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 FMA)

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 91.226 | 0.3788 | 240.8 | 7.09 | 20.4% | 0.7378 | 123.7 | 3.64 | 10.5% | 1.95x |
| 32 | 3,968 | 707.002 | 2.3995 | 294.6 | 8.67 | 25.0% | 3.3864 | 208.8 | 6.14 | 17.7% | 1.41x |
| 128 | 4,096 | 729.809 | 2.4517 | 297.7 | 8.76 | 25.2% | 3.5459 | 205.8 | 6.06 | 17.4% | 1.45x |
| 512 | 6,080 | 758.252 | 3.5400 | 214.2 | 9.00 | 25.9% | 5.0422 | 150.4 | 6.32 | 18.2% | 1.42x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 45.613 | 0.3142 | 145.2 | 8.54 | 12.3% | 0.4450 | 102.5 | 6.03 | 8.7% | 1.42x |
| 32 | 3,968 | 353.501 | 2.2328 | 158.3 | 9.32 | 13.4% | 2.1856 | 161.7 | 9.52 | 13.7% | 0.98x |
| 128 | 4,096 | 364.904 | 2.2665 | 161.0 | 9.47 | 13.6% | 2.5445 | 143.4 | 8.44 | 12.2% | 1.12x |
| 512 | 6,080 | 379.126 | 3.3084 | 114.6 | 9.64 | 13.9% | 3.2154 | 117.9 | 9.91 | 14.3% | 0.97x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 45.613 | 0.3188 | 143.1 | 8.42 | 12.1% | 0.5226 | 87.3 | 5.14 | 7.4% | 1.64x |
| 32 | 3,968 | 353.501 | 2.2299 | 158.5 | 9.33 | 13.4% | 2.1631 | 163.4 | 9.62 | 13.9% | 0.97x |
| 128 | 4,096 | 364.904 | 2.2672 | 161.0 | 9.47 | 13.6% | 2.3985 | 152.1 | 8.95 | 12.9% | 1.06x |
| 512 | 6,080 | 379.126 | 3.2991 | 114.9 | 9.66 | 13.9% | 3.1276 | 121.2 | 10.19 | 14.7% | 0.95x |
