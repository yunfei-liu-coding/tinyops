# Linear W8A8 Prefill Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak HBM bandwidth: 912.1 GB/s
- Theoretical dense INT8 Tensor Core throughput (nominal clock): 277.71 TOPS (8x FP32 FMA / 4x FP32-acc FP16 Tensor Core on GeForce Ampere)
- Configuration: `N = K = 4096`, per-token x_scale, per-channel w_scale, fp32 bias
- Torch baseline: `torch._int_mm` (int8 GEMM) + separate dequant/bias elementwise pass
- Effective FLOPs: `2 * M * N * K`

## out_dtype = float32

| M | numel | bytes (MB) | tinyops (ms) | tinyops TOPS | tinyops %peak | torch (ms) | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 19.432 | 0.0389 | 110.4 | 39.7% | 0.0631 | 68.1 | 24.5% | 1.62x |
| 512 | 2,097,152 | 27.298 | 0.0967 | 177.7 | 64.0% | 0.2185 | 78.6 | 28.3% | 2.26x |
| 2,048 | 8,388,608 | 58.761 | 0.3058 | 224.7 | 80.9% | 0.7133 | 96.3 | 34.7% | 2.33x |
| 4,096 | 16,777,216 | 100.712 | 0.5652 | 243.1 | 87.6% | 1.2882 | 106.7 | 38.4% | 2.28x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TOPS | tinyops %peak | torch (ms) | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 18.383 | 0.0365 | 117.8 | 42.4% | 0.0799 | 53.8 | 19.4% | 2.19x |
| 512 | 2,097,152 | 23.103 | 0.0877 | 196.0 | 70.6% | 0.2286 | 75.2 | 27.1% | 2.61x |
| 2,048 | 8,388,608 | 41.984 | 0.2757 | 249.3 | 89.8% | 0.7533 | 91.2 | 32.9% | 2.73x |
| 4,096 | 16,777,216 | 67.158 | 0.5296 | 259.5 | 93.4% | 1.3883 | 99.0 | 35.6% | 2.62x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TOPS | tinyops %peak | torch (ms) | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 18.383 | 0.0371 | 115.9 | 41.7% | 0.0694 | 61.9 | 22.3% | 1.87x |
| 512 | 2,097,152 | 23.103 | 0.0891 | 192.8 | 69.4% | 0.2300 | 74.7 | 26.9% | 2.58x |
| 2,048 | 8,388,608 | 41.984 | 0.2793 | 246.0 | 88.6% | 0.7485 | 91.8 | 33.1% | 2.68x |
| 4,096 | 16,777,216 | 67.158 | 0.5292 | 259.7 | 93.5% | 1.4668 | 93.7 | 33.7% | 2.77x |
