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
| 1 | 512 | 91.226 | 0.3788 | 240.8 | 7.09 | 20.4% | 8.4251 | 10.8 | 0.32 | 0.9% | 22.24x |
| 32 | 3,968 | 707.002 | 5.0056 | 141.2 | 4.16 | 12.0% | 19.8400 | 35.6 | 1.05 | 3.0% | 3.96x |
| 128 | 4,096 | 729.809 | 3.8920 | 187.5 | 5.52 | 15.9% | 9.3236 | 78.3 | 2.30 | 6.6% | 2.40x |
| 512 | 6,080 | 758.252 | 3.5411 | 214.1 | 9.00 | 25.9% | 5.6181 | 135.0 | 5.67 | 16.3% | 1.59x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 45.613 | 0.3580 | 127.4 | 7.50 | 10.8% | 0.5310 | 85.9 | 5.06 | 7.3% | 1.48x |
| 32 | 3,968 | 353.501 | 1.1481 | 307.9 | 18.12 | 26.1% | 2.1832 | 161.9 | 9.53 | 13.7% | 1.90x |
| 128 | 4,096 | 364.904 | 1.3024 | 280.2 | 16.49 | 23.8% | 2.1635 | 168.7 | 9.93 | 14.3% | 1.66x |
| 512 | 6,080 | 379.126 | 1.7522 | 216.4 | 18.19 | 26.2% | 3.7775 | 100.4 | 8.44 | 12.2% | 2.16x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core, FP32 accumulate)

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 45.613 | 0.3581 | 127.4 | 7.50 | 10.8% | 0.5305 | 86.0 | 5.06 | 7.3% | 1.48x |
| 32 | 3,968 | 353.501 | 1.1475 | 308.1 | 18.13 | 26.1% | 2.1741 | 162.6 | 9.57 | 13.8% | 1.89x |
| 128 | 4,096 | 364.904 | 1.3013 | 280.4 | 16.50 | 23.8% | 2.6818 | 136.1 | 8.01 | 11.5% | 2.06x |
| 512 | 6,080 | 379.126 | 1.7516 | 216.4 | 18.20 | 26.2% | 3.1792 | 119.3 | 10.03 | 14.4% | 1.82x |
