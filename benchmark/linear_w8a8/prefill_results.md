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
| 128 | 524,288 | 19.432 | 0.0389 | 110.4 | 39.7% | 0.0623 | 69.0 | 24.8% | 1.60x |
| 512 | 2,097,152 | 27.298 | 0.0963 | 178.5 | 64.3% | 0.2185 | 78.6 | 28.3% | 2.27x |
| 2,048 | 8,388,608 | 58.761 | 0.3043 | 225.8 | 81.3% | 0.7117 | 96.6 | 34.8% | 2.34x |
| 4,096 | 16,777,216 | 100.712 | 0.5644 | 243.5 | 87.7% | 1.3111 | 104.8 | 37.7% | 2.32x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TOPS | tinyops %peak | torch (ms) | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 18.383 | 0.0377 | 114.0 | 41.0% | 0.0819 | 52.4 | 18.9% | 2.17x |
| 512 | 2,097,152 | 23.103 | 0.0948 | 181.2 | 65.2% | 0.2376 | 72.3 | 26.0% | 2.51x |
| 2,048 | 8,388,608 | 41.984 | 0.3011 | 228.3 | 82.2% | 0.7786 | 88.3 | 31.8% | 2.59x |
| 4,096 | 16,777,216 | 67.158 | 0.5505 | 249.7 | 89.9% | 1.4543 | 94.5 | 34.0% | 2.64x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TOPS | tinyops %peak | torch (ms) | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 18.383 | 0.0377 | 114.0 | 41.0% | 0.0705 | 61.0 | 22.0% | 1.87x |
| 512 | 2,097,152 | 23.103 | 0.0946 | 181.6 | 65.4% | 0.2327 | 73.8 | 26.6% | 2.46x |
| 2,048 | 8,388,608 | 41.984 | 0.2812 | 244.4 | 88.0% | 0.7492 | 91.7 | 33.0% | 2.66x |
| 4,096 | 16,777,216 | 67.158 | 0.5288 | 259.9 | 93.6% | 1.4158 | 97.1 | 35.0% | 2.68x |
