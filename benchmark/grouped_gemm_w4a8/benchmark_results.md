# grouped_gemm_w4a8 (N=1024, K=2560, group_size=128, experts=64, topk=8, block_m=64, num_rows=num_post) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 5242880
- Bytes moved: read active int8 x rows + active int4 weights/group scales + write active y rows (torch baseline: dequantized fp32 weights, per-expert fp32 matmul)

## float32

- Compute roof (nominal clock): 277.71 TFLOPS (INT8 Tensor Core (TOPS))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 14.631 | 0.1631 | 89.7 | 16.46 | 5.9% | 0.8889 | 16.5 | 3.02 | 1.1% | 5.45x |
| 32 | 3,968 | 113.390 | 0.5917 | 191.6 | 35.16 | 12.7% | 3.5579 | 31.9 | 5.85 | 2.1% | 6.01x |
| 128 | 4,096 | 117.047 | 0.5995 | 195.3 | 35.82 | 12.9% | 3.6417 | 32.1 | 5.90 | 2.1% | 6.07x |
| 512 | 6,080 | 130.253 | 0.7470 | 174.4 | 42.67 | 15.4% | 5.6161 | 23.2 | 5.68 | 2.0% | 7.52x |

## float16

- Compute roof (nominal clock): 277.71 TFLOPS (INT8 Tensor Core (TOPS))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 13.582 | 0.1553 | 87.5 | 17.29 | 6.2% | 0.9103 | 14.9 | 2.95 | 1.1% | 5.86x |
| 32 | 3,968 | 105.263 | 0.5936 | 177.3 | 35.05 | 12.6% | 3.5640 | 29.5 | 5.84 | 2.1% | 6.00x |
| 128 | 4,096 | 108.659 | 0.5972 | 181.9 | 35.96 | 12.9% | 3.6821 | 29.5 | 5.83 | 2.1% | 6.17x |
| 512 | 6,080 | 117.801 | 0.7457 | 158.0 | 42.75 | 15.4% | 5.3946 | 21.8 | 5.91 | 2.1% | 7.23x |

## bfloat16

- Compute roof (nominal clock): 277.71 TFLOPS (INT8 Tensor Core (TOPS))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 13.582 | 0.1553 | 87.5 | 17.28 | 6.2% | 0.8894 | 15.3 | 3.02 | 1.1% | 5.73x |
| 32 | 3,968 | 105.263 | 0.5940 | 177.2 | 35.02 | 12.6% | 3.5118 | 30.0 | 5.92 | 2.1% | 5.91x |
| 128 | 4,096 | 108.659 | 0.5970 | 182.0 | 35.97 | 13.0% | 3.6003 | 30.2 | 5.96 | 2.1% | 6.03x |
| 512 | 6,080 | 117.801 | 0.7457 | 158.0 | 42.75 | 15.4% | 5.3753 | 21.9 | 5.93 | 2.1% | 7.21x |
