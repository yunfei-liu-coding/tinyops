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
| 1 | 512 | 256.911 | 0.4145 | 619.8 | 19.43 | 56.0% | 1.0927 | 235.1 | 7.37 | 21.2% | 2.64x |
| 32 | 4,096 | 2055.537 | 2.6355 | 780.0 | 24.45 | 70.4% | 5.0902 | 403.8 | 12.66 | 36.5% | 1.93x |
| 128 | 4,096 | 2056.520 | 2.6597 | 773.2 | 24.22 | 69.8% | 5.2300 | 393.2 | 12.32 | 35.5% | 1.97x |
| 512 | 6,272 | 2082.734 | 5.4565 | 381.7 | 18.08 | 52.1% | 8.2530 | 252.4 | 11.95 | 34.4% | 1.51x |

## float16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core fp16/bf16 with FP32 accumulate)

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 128.456 | 0.2256 | 569.4 | 35.70 | 51.4% | 1.0014 | 128.3 | 8.04 | 11.6% | 4.44x |
| 32 | 4,096 | 1027.768 | 1.3210 | 778.0 | 48.77 | 70.2% | 2.9086 | 353.4 | 22.15 | 31.9% | 2.20x |
| 128 | 4,096 | 1028.260 | 1.3519 | 760.6 | 47.66 | 68.6% | 3.0196 | 340.5 | 21.34 | 30.7% | 2.23x |
| 512 | 6,272 | 1041.367 | 1.9523 | 533.4 | 50.53 | 72.8% | 3.6324 | 286.7 | 27.16 | 39.1% | 1.86x |

## bfloat16

- Compute roof (nominal clock): 69.43 TFLOPS (Tensor Core fp16/bf16 with FP32 accumulate)

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 128.456 | 0.2201 | 583.7 | 36.60 | 52.7% | 0.9870 | 130.1 | 8.16 | 11.8% | 4.49x |
| 32 | 4,096 | 1027.768 | 1.3206 | 778.3 | 48.79 | 70.3% | 2.9109 | 353.1 | 22.13 | 31.9% | 2.20x |
| 128 | 4,096 | 1028.260 | 1.3530 | 760.0 | 47.62 | 68.6% | 3.0165 | 340.9 | 21.36 | 30.8% | 2.23x |
| 512 | 6,272 | 1041.367 | 1.9526 | 533.3 | 50.52 | 72.8% | 3.6320 | 286.7 | 27.16 | 39.1% | 1.86x |
