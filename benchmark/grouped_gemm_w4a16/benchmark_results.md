# grouped_gemm_w4a16 (x=bfloat16, N=1024, K=2560, group_size=128, experts=64, topk=8, block_m=64, num_rows=num_post) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 5242880
- Bytes moved: read active bf16 x rows + active int4 weights/group scales/zeros + write active y rows (torch baseline: dequantized fp32 weights, per-expert fp32 matmul)

## float32

- Compute roof (nominal clock): 69.43 TFLOPS (FP16/BF16 Tensor Core (FP32 accumulate))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 15.614 | 0.2879 | 54.2 | 9.32 | 13.4% | 0.7996 | 19.5 | 3.36 | 4.8% | 2.78x |
| 32 | 3,968 | 121.008 | 0.5307 | 228.0 | 39.20 | 56.5% | 3.4746 | 34.8 | 5.99 | 8.6% | 6.55x |
| 128 | 4,096 | 124.912 | 0.5695 | 219.3 | 37.71 | 54.3% | 3.6335 | 34.4 | 5.91 | 8.5% | 6.38x |
| 512 | 6,080 | 143.196 | 0.8476 | 169.0 | 37.61 | 54.2% | 5.2127 | 27.5 | 6.12 | 8.8% | 6.15x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (FP16/BF16 Tensor Core (FP32 accumulate))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 14.565 | 0.2899 | 50.2 | 9.26 | 13.3% | 0.8507 | 17.1 | 3.16 | 4.5% | 2.93x |
| 32 | 3,968 | 112.882 | 0.5430 | 207.9 | 38.31 | 55.2% | 3.5495 | 31.8 | 5.86 | 8.4% | 6.54x |
| 128 | 4,096 | 116.523 | 0.5647 | 206.4 | 38.03 | 54.8% | 3.6650 | 31.8 | 5.86 | 8.4% | 6.49x |
| 512 | 6,080 | 130.744 | 0.8492 | 154.0 | 37.54 | 54.1% | 5.2684 | 24.8 | 6.05 | 8.7% | 6.20x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (FP16/BF16 Tensor Core (FP32 accumulate))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 14.565 | 0.2899 | 50.2 | 9.26 | 13.3% | 0.8391 | 17.4 | 3.20 | 4.6% | 2.89x |
| 32 | 3,968 | 112.882 | 0.5272 | 214.1 | 39.46 | 56.8% | 3.5775 | 31.6 | 5.82 | 8.4% | 6.79x |
| 128 | 4,096 | 116.523 | 0.5571 | 209.2 | 38.55 | 55.5% | 3.6701 | 31.7 | 5.85 | 8.4% | 6.59x |
| 512 | 6,080 | 130.744 | 0.8579 | 152.4 | 37.16 | 53.5% | 5.3572 | 24.4 | 5.95 | 8.6% | 6.24x |
