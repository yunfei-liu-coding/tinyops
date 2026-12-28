# fused_qk_norm_rope_append_paged_kv_cache (batch=4, Hq=16, Hk=4, head_dim=128, page_size=16) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 6
- Bytes moved: read q/k/v + weights + cos/sin rows, write q_out + paged k/v cache

## float32

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.101 | 0.0115 | 8.8 | 0.00 | 0.4903 | 0.2 | 42.79x |
| 16 | 49,152 | 0.402 | 0.0094 | 42.6 | 0.00 | 0.4767 | 0.8 | 50.48x |
| 64 | 196,608 | 1.607 | 0.0109 | 146.9 | 0.00 | 0.5425 | 3.0 | 49.59x |
| 256 | 786,432 | 6.424 | 0.0531 | 121.0 | 0.00 | 0.5308 | 12.1 | 10.00x |
| 1,024 | 3,145,728 | 25.691 | 0.0486 | 528.1 | 0.00 | 0.4595 | 55.9 | 9.44x |

## float16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.052 | 0.0102 | 5.1 | 0.00 | 0.5660 | 0.1 | 55.37x |
| 16 | 49,152 | 0.205 | 0.0111 | 18.4 | 0.00 | 0.5780 | 0.4 | 51.90x |
| 64 | 196,608 | 0.820 | 0.0121 | 68.0 | 0.00 | 0.5647 | 1.5 | 46.85x |
| 256 | 786,432 | 3.277 | 0.0218 | 150.2 | 0.00 | 0.6040 | 5.4 | 27.68x |
| 1,024 | 3,145,728 | 13.108 | 0.0589 | 222.7 | 0.00 | 0.5884 | 22.3 | 10.00x |

## bfloat16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12,288 | 0.052 | 0.0101 | 5.1 | 0.00 | 0.5707 | 0.1 | 56.41x |
| 16 | 49,152 | 0.205 | 0.0101 | 20.3 | 0.00 | 0.5766 | 0.4 | 57.03x |
| 64 | 196,608 | 0.820 | 0.0119 | 68.6 | 0.00 | 0.5881 | 1.4 | 49.25x |
| 256 | 786,432 | 3.277 | 0.0232 | 141.4 | 0.00 | 0.6713 | 4.9 | 28.95x |
| 1,024 | 3,145,728 | 13.108 | 0.0598 | 219.3 | 0.00 | 0.7975 | 16.4 | 13.34x |
