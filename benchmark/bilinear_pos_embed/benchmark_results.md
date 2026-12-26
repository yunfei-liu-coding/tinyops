# Bilinear Pos Embed Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: 4 corner reads + output write: 5 * patches * hidden * elem_size

## float32

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 294,912 | 5.898 | 0.0072 | 816.6 | 0.00 | 0.0379 | 155.5 | 5.25x |
| 1,024 | 1,179,648 | 23.593 | 0.0139 | 1691.8 | 0.00 | 0.1197 | 197.1 | 8.58x |
| 4,096 | 4,718,592 | 94.372 | 0.0383 | 2465.8 | 0.00 | 0.4195 | 224.9 | 10.96x |

## float16

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 294,912 | 2.949 | 0.0070 | 421.9 | 0.00 | 0.0500 | 58.9 | 7.16x |
| 1,024 | 1,179,648 | 11.796 | 0.0100 | 1178.7 | 0.00 | 0.0780 | 151.3 | 7.79x |
| 4,096 | 4,718,592 | 47.186 | 0.0254 | 1858.7 | 0.00 | 0.2196 | 214.9 | 8.65x |

## bfloat16

| patches | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 294,912 | 2.949 | 0.0072 | 410.4 | 0.00 | 0.0544 | 54.2 | 7.57x |
| 1,024 | 1,179,648 | 11.796 | 0.0102 | 1153.2 | 0.00 | 0.0671 | 175.7 | 6.56x |
| 4,096 | 4,718,592 | 47.186 | 0.0251 | 1880.8 | 0.00 | 0.2196 | 214.9 | 8.75x |
