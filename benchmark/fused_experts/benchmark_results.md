# fused_experts (H=2560, I=1024, experts=64, topk=8, block_m=64, SIMT fp32 accumulate) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 15728640
- Bytes moved: gathered hidden rows + active expert weights (w13/w2) + output (baseline: align + permute + grouped_gemm + silu_and_mul + grouped_gemm + sum_reduce)

## float32

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA (fused_experts SIMT path))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 256.911 | 0.9639 | 266.5 | 8.35 | 24.1% | 1.3372 | 192.1 | 6.02 | 17.3% | 1.39x |
| 32 | 4,096 | 2055.537 | 5.9448 | 345.8 | 10.84 | 31.2% | 7.1691 | 286.7 | 8.99 | 25.9% | 1.21x |
| 128 | 4,096 | 2056.520 | 6.1203 | 336.0 | 10.53 | 30.3% | 7.3042 | 281.6 | 8.82 | 25.4% | 1.19x |
| 512 | 6,272 | 2082.734 | 9.4733 | 219.9 | 10.41 | 30.0% | 11.0768 | 188.0 | 8.91 | 25.7% | 1.17x |

## float16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA (fused_experts SIMT path))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 128.456 | 0.8679 | 148.0 | 9.28 | 26.7% | 1.0422 | 123.3 | 7.73 | 22.3% | 1.20x |
| 32 | 4,096 | 1027.768 | 5.7912 | 177.5 | 11.12 | 32.0% | 6.5566 | 156.8 | 9.83 | 28.3% | 1.13x |
| 128 | 4,096 | 1028.260 | 5.9556 | 172.7 | 10.82 | 31.2% | 6.6899 | 153.7 | 9.63 | 27.7% | 1.12x |
| 512 | 6,272 | 1041.367 | 9.0151 | 115.5 | 10.94 | 31.5% | 10.2482 | 101.6 | 9.63 | 27.7% | 1.14x |

## bfloat16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA (fused_experts SIMT path))

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 128.456 | 0.8584 | 149.6 | 9.38 | 27.0% | 1.0547 | 121.8 | 7.64 | 22.0% | 1.23x |
| 32 | 4,096 | 1027.768 | 5.7926 | 177.4 | 11.12 | 32.0% | 6.5745 | 156.3 | 9.80 | 28.2% | 1.13x |
| 128 | 4,096 | 1028.260 | 5.9305 | 173.4 | 10.86 | 31.3% | 6.6838 | 153.8 | 9.64 | 27.8% | 1.13x |
| 512 | 6,272 | 1041.367 | 8.9986 | 115.7 | 10.96 | 31.6% | 10.1973 | 102.1 | 9.67 | 27.9% | 1.13x |
