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
| 128 | 524,288 | 19.432 | 0.0455 | 94.5 | 34.0% | 0.0635 | 67.7 | 24.4% | 1.40x |
| 512 | 2,097,152 | 27.298 | 0.1167 | 147.2 | 53.0% | 0.2195 | 78.3 | 28.2% | 1.88x |
| 2,048 | 8,388,608 | 58.761 | 0.3918 | 175.4 | 63.2% | 0.7141 | 96.2 | 34.7% | 1.82x |
| 4,096 | 16,777,216 | 100.712 | 0.7893 | 174.1 | 62.7% | 1.3119 | 104.8 | 37.7% | 1.66x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TOPS | tinyops %peak | torch (ms) | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 18.383 | 0.0453 | 94.9 | 34.2% | 0.0707 | 60.8 | 21.9% | 1.56x |
| 512 | 2,097,152 | 23.103 | 0.1102 | 155.9 | 56.1% | 0.2382 | 72.1 | 26.0% | 2.16x |
| 2,048 | 8,388,608 | 41.984 | 0.3715 | 185.0 | 66.6% | 0.7797 | 88.1 | 31.7% | 2.10x |
| 4,096 | 16,777,216 | 67.158 | 0.7006 | 196.2 | 70.6% | 1.4350 | 95.8 | 34.5% | 2.05x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TOPS | tinyops %peak | torch (ms) | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 18.383 | 0.0444 | 96.6 | 34.8% | 0.0684 | 62.8 | 22.6% | 1.54x |
| 512 | 2,097,152 | 23.103 | 0.1049 | 163.8 | 59.0% | 0.2302 | 74.6 | 26.9% | 2.20x |
| 2,048 | 8,388,608 | 41.984 | 0.3422 | 200.8 | 72.3% | 0.7526 | 91.3 | 32.9% | 2.20x |
| 4,096 | 16,777,216 | 67.158 | 0.7039 | 195.3 | 70.3% | 1.4191 | 96.9 | 34.9% | 2.02x |
