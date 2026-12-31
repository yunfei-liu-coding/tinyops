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
| 1 | 512 | 91.226 | 0.3787 | 240.9 | 7.09 | 20.4% | 0.7581 | 120.3 | 3.54 | 10.2% | 2.00x |
| 32 | 3,968 | 707.002 | 2.4017 | 294.4 | 8.66 | 25.0% | 3.5382 | 199.8 | 5.88 | 16.9% | 1.47x |
| 128 | 4,096 | 729.809 | 2.4573 | 297.0 | 8.74 | 25.2% | 3.6156 | 201.9 | 5.94 | 17.1% | 1.47x |
| 512 | 6,080 | 758.252 | 3.5363 | 214.4 | 9.01 | 26.0% | 5.4131 | 140.1 | 5.89 | 17.0% | 1.53x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 45.613 | 0.1992 | 229.0 | 13.48 | 19.4% | 0.4405 | 103.5 | 6.09 | 8.8% | 2.21x |
| 32 | 3,968 | 353.501 | 0.9860 | 358.5 | 21.10 | 30.4% | 2.0206 | 175.0 | 10.30 | 14.8% | 2.05x |
| 128 | 4,096 | 364.904 | 0.9762 | 373.8 | 22.00 | 31.7% | 2.1207 | 172.1 | 10.13 | 14.6% | 2.17x |
| 512 | 6,080 | 379.126 | 1.0913 | 347.4 | 29.21 | 42.1% | 3.2793 | 115.6 | 9.72 | 14.0% | 3.00x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 45.613 | 0.1992 | 229.0 | 13.48 | 19.4% | 0.5785 | 78.8 | 4.64 | 6.7% | 2.90x |
| 32 | 3,968 | 353.501 | 0.9650 | 366.3 | 21.56 | 31.1% | 2.6479 | 133.5 | 7.86 | 11.3% | 2.74x |
| 128 | 4,096 | 364.904 | 0.9915 | 368.0 | 21.66 | 31.2% | 2.7532 | 132.5 | 7.80 | 11.2% | 2.78x |
| 512 | 6,080 | 379.126 | 1.0583 | 358.2 | 30.12 | 43.4% | 4.0553 | 93.5 | 7.86 | 11.3% | 3.83x |
