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
| 512 | 2,097,152 | 27.298 | 0.0963 | 178.5 | 64.3% | 0.2183 | 78.7 | 28.3% | 2.27x |
| 2,048 | 8,388,608 | 58.761 | 0.3060 | 224.6 | 80.9% | 0.7139 | 96.3 | 34.7% | 2.33x |
| 4,096 | 16,777,216 | 100.712 | 0.5775 | 238.0 | 85.7% | 1.3318 | 103.2 | 37.2% | 2.31x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TOPS | tinyops %peak | torch (ms) | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 18.383 | 0.0377 | 114.0 | 41.0% | 0.0705 | 61.0 | 22.0% | 1.87x |
| 512 | 2,097,152 | 23.103 | 0.0952 | 180.4 | 65.0% | 0.2380 | 72.2 | 26.0% | 2.50x |
| 2,048 | 8,388,608 | 41.984 | 0.3027 | 227.0 | 81.7% | 0.7807 | 88.0 | 31.7% | 2.58x |
| 4,096 | 16,777,216 | 67.158 | 0.5564 | 247.0 | 88.9% | 1.4457 | 95.1 | 34.2% | 2.60x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TOPS | tinyops %peak | torch (ms) | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 18.383 | 0.0379 | 113.4 | 40.8% | 0.0709 | 60.6 | 21.8% | 1.87x |
| 512 | 2,097,152 | 23.103 | 0.0948 | 181.2 | 65.2% | 0.2378 | 72.3 | 26.0% | 2.51x |
| 2,048 | 8,388,608 | 41.984 | 0.3027 | 227.0 | 81.7% | 0.7813 | 88.0 | 31.7% | 2.58x |
| 4,096 | 16,777,216 | 67.158 | 0.5349 | 256.9 | 92.5% | 1.4486 | 94.9 | 34.2% | 2.71x |
