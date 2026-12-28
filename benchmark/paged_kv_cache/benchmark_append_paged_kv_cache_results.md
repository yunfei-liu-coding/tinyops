# append_paged_kv_cache (batch=4, heads=2, head_dim=128, page_size=16) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: read append_k/v, write paged k/v cache

## float32

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1,024 | 0.016 | 0.0056 | 2.9 | 0.00 | 0.0895 | 0.2 | 16.03x |
| 16 | 4,096 | 0.066 | 0.0056 | 11.6 | 0.00 | 0.0894 | 0.7 | 15.89x |
| 64 | 16,384 | 0.262 | 0.0056 | 47.0 | 0.00 | 0.0899 | 2.9 | 16.13x |
| 256 | 65,536 | 1.049 | 0.0055 | 189.1 | 0.00 | 0.0904 | 11.6 | 16.31x |
| 1,024 | 262,144 | 4.194 | 0.0065 | 647.1 | 0.00 | 0.1019 | 41.2 | 15.72x |

## float16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1,024 | 0.008 | 0.0058 | 1.4 | 0.00 | 0.0848 | 0.1 | 14.62x |
| 16 | 4,096 | 0.033 | 0.0080 | 4.1 | 0.00 | 0.0890 | 0.4 | 11.08x |
| 64 | 16,384 | 0.131 | 0.0067 | 19.6 | 0.00 | 0.0855 | 1.5 | 12.79x |
| 256 | 65,536 | 0.524 | 0.0055 | 95.0 | 0.00 | 0.0897 | 5.8 | 16.26x |
| 1,024 | 262,144 | 2.097 | 0.0064 | 329.7 | 0.00 | 0.0904 | 23.2 | 14.21x |

## bfloat16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1,024 | 0.008 | 0.0057 | 1.4 | 0.00 | 0.0935 | 0.1 | 16.52x |
| 16 | 4,096 | 0.033 | 0.0067 | 4.9 | 0.00 | 0.0975 | 0.3 | 14.53x |
| 64 | 16,384 | 0.131 | 0.0084 | 15.6 | 0.00 | 0.0977 | 1.3 | 11.66x |
| 256 | 65,536 | 0.524 | 0.0059 | 89.4 | 0.00 | 0.0951 | 5.5 | 16.22x |
| 1,024 | 262,144 | 2.097 | 0.0061 | 342.7 | 0.00 | 0.0935 | 22.4 | 15.28x |
