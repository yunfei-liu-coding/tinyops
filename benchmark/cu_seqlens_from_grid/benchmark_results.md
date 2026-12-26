# cu_seqlens_from_grid Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: grid_thw read + cu_seqlens write: (num_images * 3 + num_frames + 1) * 4 bytes

## float32

| num_images | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0.000 | 0.0844 | 0.0 | 0.00 | 0.3361 | 0.0 | 3.98x |
| 4 | 10 | 0.000 | 0.1148 | 0.0 | 0.00 | 0.3349 | 0.0 | 2.92x |
| 16 | 37 | 0.000 | 0.1042 | 0.0 | 0.00 | 0.3214 | 0.0 | 3.09x |

## float16

| num_images | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0.000 | 0.1043 | 0.0 | 0.00 | 0.3035 | 0.0 | 2.91x |
| 4 | 10 | 0.000 | 0.1005 | 0.0 | 0.00 | 0.3156 | 0.0 | 3.14x |
| 16 | 37 | 0.000 | 0.0866 | 0.0 | 0.00 | 0.4043 | 0.0 | 4.67x |

## bfloat16

| num_images | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0.000 | 0.0810 | 0.0 | 0.00 | 0.2943 | 0.0 | 3.63x |
| 4 | 10 | 0.000 | 0.0848 | 0.0 | 0.00 | 0.2982 | 0.0 | 3.52x |
| 16 | 37 | 0.000 | 0.0826 | 0.0 | 0.00 | 0.3163 | 0.0 | 3.83x |
