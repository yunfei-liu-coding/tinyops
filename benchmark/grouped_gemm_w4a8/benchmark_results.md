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
| 1 | 512 | 14.631 | 0.2195 | 66.6 | 12.23 | 4.4% | 0.9260 | 15.8 | 2.90 | 1.0% | 4.22x |
| 32 | 3,968 | 113.390 | 0.7932 | 143.0 | 26.23 | 9.4% | 3.6379 | 31.2 | 5.72 | 2.1% | 4.59x |
| 128 | 4,096 | 117.047 | 0.8009 | 146.1 | 26.81 | 9.7% | 3.8210 | 30.6 | 5.62 | 2.0% | 4.77x |
| 512 | 6,080 | 130.253 | 1.0102 | 128.9 | 31.55 | 11.4% | 5.4644 | 23.8 | 5.83 | 2.1% | 5.41x |

## float16

- Compute roof (nominal clock): 277.71 TFLOPS (INT8 Tensor Core (TOPS))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 13.582 | 0.2137 | 63.5 | 12.56 | 4.5% | 0.9418 | 14.4 | 2.85 | 1.0% | 4.41x |
| 32 | 3,968 | 105.263 | 0.7925 | 132.8 | 26.25 | 9.5% | 3.7143 | 28.3 | 5.60 | 2.0% | 4.69x |
| 128 | 4,096 | 108.659 | 0.7985 | 136.1 | 26.90 | 9.7% | 3.9041 | 27.8 | 5.50 | 2.0% | 4.89x |
| 512 | 6,080 | 117.801 | 1.0035 | 117.4 | 31.76 | 11.4% | 5.4844 | 21.5 | 5.81 | 2.1% | 5.47x |

## bfloat16

- Compute roof (nominal clock): 277.71 TFLOPS (INT8 Tensor Core (TOPS))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 13.582 | 0.2140 | 63.5 | 12.54 | 4.5% | 0.9118 | 14.9 | 2.94 | 1.1% | 4.26x |
| 32 | 3,968 | 105.263 | 0.7923 | 132.9 | 26.26 | 9.5% | 3.5557 | 29.6 | 5.85 | 2.1% | 4.49x |
| 128 | 4,096 | 108.659 | 0.7983 | 136.1 | 26.90 | 9.7% | 3.6862 | 29.5 | 5.83 | 2.1% | 4.62x |
| 512 | 6,080 | 117.801 | 1.0031 | 117.4 | 31.78 | 11.4% | 5.4810 | 21.5 | 5.82 | 2.1% | 5.46x |
