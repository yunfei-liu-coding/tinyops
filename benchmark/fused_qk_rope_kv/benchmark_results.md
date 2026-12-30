# fused_qk_norm_rope_append_paged_kv_cache (batch=4, Hq=16, Hk=4, head_dim=128, page_size=16) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 6
- Bytes moved: read q/k/v + weights + cos/sin rows, write q_out + paged k/v cache

## float32

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.101 | 0.0103 | 9.9 | 0.00 | 0.4564 | 0.2 | 44.49x |
| 16 | 49,152 | 0.402 | 0.0112 | 36.0 | 0.00 | 0.4639 | 0.9 | 41.51x |
| 64 | 196,608 | 1.607 | 0.0095 | 168.4 | 0.00 | 0.4673 | 3.4 | 48.99x |
| 256 | 786,432 | 6.424 | 0.0130 | 494.8 | 0.00 | 0.4469 | 14.4 | 34.43x |
| 1,024 | 3,145,728 | 25.691 | 0.0367 | 700.3 | 0.00 | 0.4621 | 55.6 | 12.60x |

## float16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.052 | 0.0096 | 5.4 | 0.00 | 0.5182 | 0.1 | 54.07x |
| 16 | 49,152 | 0.205 | 0.0109 | 18.9 | 0.00 | 0.5347 | 0.4 | 49.26x |
| 64 | 196,608 | 0.820 | 0.0089 | 91.8 | 0.00 | 0.5079 | 1.6 | 56.87x |
| 256 | 786,432 | 3.277 | 0.0114 | 288.3 | 0.00 | 0.5173 | 6.3 | 45.50x |
| 1,024 | 3,145,728 | 13.108 | 0.0253 | 517.6 | 0.00 | 0.5575 | 23.5 | 22.01x |

## bfloat16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.052 | 0.0095 | 5.5 | 0.00 | 0.5331 | 0.1 | 56.29x |
| 16 | 49,152 | 0.205 | 0.0098 | 21.0 | 0.00 | 0.5217 | 0.4 | 53.39x |
| 64 | 196,608 | 0.820 | 0.0098 | 83.5 | 0.00 | 0.5324 | 1.5 | 54.21x |
| 256 | 786,432 | 3.277 | 0.0111 | 294.3 | 0.00 | 0.5201 | 6.3 | 46.71x |
| 1,024 | 3,145,728 | 13.108 | 0.0266 | 492.6 | 0.00 | 0.5690 | 23.0 | 21.38x |
