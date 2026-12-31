# grouped_gemm_w8a8 (N=1024, K=2560, experts=64, topk=8, block_m=64, num_rows=num_post) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 5242880
- Bytes moved: read active int8 x rows + active int8 weights/scales + write active y rows (torch baseline: dequantized fp32 weights, per-expert fp32 matmul)

## float32

- Compute roof (nominal clock): 277.71 TFLOPS (INT8 Tensor Core (TOPS))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 24.412 | 0.1191 | 205.0 | 22.54 | 8.1% | 0.9517 | 25.7 | 2.82 | 1.0% | 7.99x |
| 32 | 3,968 | 189.194 | 0.6997 | 270.4 | 29.73 | 10.7% | 3.5770 | 52.9 | 5.82 | 2.1% | 5.11x |
| 128 | 4,096 | 195.297 | 0.7178 | 272.1 | 29.92 | 10.8% | 3.6813 | 53.1 | 5.83 | 2.1% | 5.13x |
| 512 | 6,080 | 208.503 | 0.7616 | 273.8 | 41.85 | 15.1% | 5.3412 | 39.0 | 5.97 | 2.1% | 7.01x |

## float16

- Compute roof (nominal clock): 277.71 TFLOPS (INT8 Tensor Core (TOPS))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 23.364 | 0.1086 | 215.1 | 24.72 | 8.9% | 0.9019 | 25.9 | 2.98 | 1.1% | 8.30x |
| 32 | 3,968 | 181.068 | 0.6884 | 263.0 | 30.22 | 10.9% | 3.5993 | 50.3 | 5.78 | 2.1% | 5.23x |
| 128 | 4,096 | 186.909 | 0.7043 | 265.4 | 30.49 | 11.0% | 3.7010 | 50.5 | 5.80 | 2.1% | 5.26x |
| 512 | 6,080 | 196.051 | 0.7414 | 264.4 | 43.00 | 15.5% | 5.3501 | 36.6 | 5.96 | 2.1% | 7.22x |

## bfloat16

- Compute roof (nominal clock): 277.71 TFLOPS (INT8 Tensor Core (TOPS))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 23.364 | 0.1085 | 215.2 | 24.73 | 8.9% | 0.8881 | 26.3 | 3.02 | 1.1% | 8.18x |
| 32 | 3,968 | 181.068 | 0.6885 | 263.0 | 30.22 | 10.9% | 3.5408 | 51.1 | 5.88 | 2.1% | 5.14x |
| 128 | 4,096 | 186.909 | 0.7045 | 265.3 | 30.48 | 11.0% | 3.6731 | 50.9 | 5.85 | 2.1% | 5.21x |
| 512 | 6,080 | 196.051 | 0.7415 | 264.4 | 42.99 | 15.5% | 5.3427 | 36.7 | 5.97 | 2.1% | 7.21x |
