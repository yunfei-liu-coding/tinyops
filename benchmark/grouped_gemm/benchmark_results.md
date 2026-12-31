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
| 1 | 512 | 91.226 | 0.2968 | 307.4 | 9.04 | 26.1% | 0.7294 | 125.1 | 3.68 | 10.6% | 2.46x |
| 32 | 3,968 | 707.002 | 1.7988 | 393.0 | 11.57 | 33.3% | 3.4506 | 204.9 | 6.03 | 17.4% | 1.92x |
| 128 | 4,096 | 729.809 | 1.8341 | 397.9 | 11.71 | 33.7% | 3.4643 | 210.7 | 6.20 | 17.9% | 1.89x |
| 512 | 6,080 | 758.252 | 2.6141 | 290.1 | 12.19 | 35.1% | 4.9945 | 151.8 | 6.38 | 18.4% | 1.91x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 45.613 | 0.1940 | 235.1 | 13.83 | 19.9% | 0.4358 | 104.7 | 6.16 | 8.9% | 2.25x |
| 32 | 3,968 | 353.501 | 0.9402 | 376.0 | 22.13 | 31.9% | 2.1205 | 166.7 | 9.81 | 14.1% | 2.26x |
| 128 | 4,096 | 364.904 | 0.9653 | 378.0 | 22.25 | 32.0% | 2.1699 | 168.2 | 9.90 | 14.3% | 2.25x |
| 512 | 6,080 | 379.126 | 1.0576 | 358.5 | 30.14 | 43.4% | 2.6532 | 142.9 | 12.01 | 17.3% | 2.51x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 45.613 | 0.1940 | 235.1 | 13.84 | 19.9% | 0.4507 | 101.2 | 5.96 | 8.6% | 2.32x |
| 32 | 3,968 | 353.501 | 0.9407 | 375.8 | 22.11 | 31.9% | 2.0628 | 171.4 | 10.09 | 14.5% | 2.19x |
| 128 | 4,096 | 364.904 | 0.9664 | 377.6 | 22.22 | 32.0% | 2.3633 | 154.4 | 9.09 | 13.1% | 2.45x |
| 512 | 6,080 | 379.126 | 1.0583 | 358.2 | 30.12 | 43.4% | 3.4205 | 110.8 | 9.32 | 13.4% | 3.23x |
