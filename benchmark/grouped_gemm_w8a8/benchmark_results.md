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
| 1 | 512 | 24.412 | 0.1326 | 184.0 | 20.24 | 7.3% | 0.9598 | 25.4 | 2.80 | 1.0% | 7.24x |
| 32 | 3,968 | 189.194 | 0.7115 | 265.9 | 29.24 | 10.5% | 3.6060 | 52.5 | 5.77 | 2.1% | 5.07x |
| 128 | 4,096 | 195.297 | 0.7487 | 260.9 | 28.68 | 10.3% | 3.8697 | 50.5 | 5.55 | 2.0% | 5.17x |
| 512 | 6,080 | 208.503 | 0.7998 | 260.7 | 39.86 | 14.4% | 5.4080 | 38.6 | 5.89 | 2.1% | 6.76x |

## float16

- Compute roof (nominal clock): 277.71 TFLOPS (INT8 Tensor Core (TOPS))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 23.364 | 0.1091 | 214.2 | 24.61 | 8.9% | 0.8927 | 26.2 | 3.01 | 1.1% | 8.19x |
| 32 | 3,968 | 181.068 | 0.7065 | 256.3 | 29.45 | 10.6% | 3.6440 | 49.7 | 5.71 | 2.1% | 5.16x |
| 128 | 4,096 | 186.909 | 0.7353 | 254.2 | 29.20 | 10.5% | 3.7635 | 49.7 | 5.71 | 2.1% | 5.12x |
| 512 | 6,080 | 196.051 | 0.7588 | 258.4 | 42.01 | 15.1% | 5.4141 | 36.2 | 5.89 | 2.1% | 7.13x |

## bfloat16

- Compute roof (nominal clock): 277.71 TFLOPS (INT8 Tensor Core (TOPS))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 23.364 | 0.1089 | 214.6 | 24.65 | 8.9% | 0.8843 | 26.4 | 3.04 | 1.1% | 8.12x |
| 32 | 3,968 | 181.068 | 0.7064 | 256.3 | 29.45 | 10.6% | 3.7718 | 48.0 | 5.52 | 2.0% | 5.34x |
| 128 | 4,096 | 186.909 | 0.7354 | 254.2 | 29.20 | 10.5% | 3.7453 | 49.9 | 5.73 | 2.1% | 5.09x |
| 512 | 6,080 | 196.051 | 0.7586 | 258.4 | 42.02 | 15.1% | 5.5204 | 35.5 | 5.77 | 2.1% | 7.28x |
