# fused_experts (H=2560, I=1024, experts=64, topk=8, block_m=64; f16/bf16 Tensor Core, f32 SIMT) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 15728640
- Bytes moved: gathered hidden rows + active expert weights (w13/w2) + output (baseline: align + permute + grouped_gemm + silu_and_mul + grouped_gemm + sum_reduce)

## float32

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA (fused_experts SIMT path))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 256.911 | 0.9635 | 266.6 | 8.36 | 24.1% | 1.3406 | 191.6 | 6.01 | 17.3% | 1.39x |
| 32 | 4,096 | 2055.537 | 5.9838 | 343.5 | 10.77 | 31.0% | 7.2013 | 285.4 | 8.95 | 25.8% | 1.20x |
| 128 | 4,096 | 2056.520 | 6.1122 | 336.5 | 10.54 | 30.4% | 7.3075 | 281.4 | 8.82 | 25.4% | 1.20x |
| 512 | 6,272 | 2082.734 | 9.5386 | 218.3 | 10.34 | 29.8% | 11.1939 | 186.1 | 8.81 | 25.4% | 1.17x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core fp16/bf16 with FP32 accumulate)

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 128.456 | 0.3749 | 342.7 | 21.48 | 30.9% | 2.6972 | 47.6 | 2.99 | 4.3% | 7.19x |
| 32 | 4,096 | 1027.768 | 2.3199 | 443.0 | 27.77 | 40.0% | 4.0012 | 256.9 | 16.10 | 23.2% | 1.72x |
| 128 | 4,096 | 1028.260 | 2.4260 | 423.9 | 26.56 | 38.3% | 4.5511 | 225.9 | 14.16 | 20.4% | 1.88x |
| 512 | 6,272 | 1041.367 | 3.8286 | 272.0 | 25.77 | 37.1% | 6.3355 | 164.4 | 15.57 | 22.4% | 1.65x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core fp16/bf16 with FP32 accumulate)

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 128.456 | 0.3710 | 346.2 | 21.71 | 31.3% | 2.6974 | 47.6 | 2.99 | 4.3% | 7.27x |
| 32 | 4,096 | 1027.768 | 2.3175 | 443.5 | 27.80 | 40.0% | 4.0048 | 256.6 | 16.09 | 23.2% | 1.73x |
| 128 | 4,096 | 1028.260 | 2.4333 | 422.6 | 26.48 | 38.1% | 4.5612 | 225.4 | 14.12 | 20.3% | 1.87x |
| 512 | 6,272 | 1041.367 | 3.8303 | 271.9 | 25.75 | 37.1% | 6.3342 | 164.4 | 15.57 | 22.4% | 1.65x |
