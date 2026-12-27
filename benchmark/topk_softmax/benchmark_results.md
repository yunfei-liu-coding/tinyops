# topk_softmax (experts=64, k=8, normalize=True) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: read logits + write fp32 weights + int32 ids: T * (E * elem_size + k * 8)

## float32

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 0.000 | 0.0105 | 0.0 | 0.00 | 0.0568 | 0.0 | 5.43x |
| 16 | 1,024 | 0.005 | 0.0106 | 0.5 | 0.00 | 0.0403 | 0.1 | 3.81x |
| 128 | 8,192 | 0.041 | 0.0109 | 3.8 | 0.00 | 0.0443 | 0.9 | 4.06x |
| 1,024 | 65,536 | 0.328 | 0.0303 | 10.8 | 0.00 | 0.0458 | 7.2 | 1.51x |
| 8,192 | 524,288 | 2.621 | 0.1823 | 14.4 | 0.00 | 0.0918 | 28.6 | 0.50x |

## float16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 0.000 | 0.0103 | 0.0 | 0.00 | 0.0474 | 0.0 | 4.59x |
| 16 | 1,024 | 0.003 | 0.0092 | 0.3 | 0.00 | 0.0435 | 0.1 | 4.74x |
| 128 | 8,192 | 0.025 | 0.0095 | 2.6 | 0.00 | 0.0475 | 0.5 | 4.98x |
| 1,024 | 65,536 | 0.197 | 0.0261 | 7.5 | 0.00 | 0.0460 | 4.3 | 1.76x |
| 8,192 | 524,288 | 1.573 | 0.1542 | 10.2 | 0.00 | 0.0901 | 17.5 | 0.58x |

## bfloat16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 0.000 | 0.0091 | 0.0 | 0.00 | 0.0450 | 0.0 | 4.92x |
| 16 | 1,024 | 0.003 | 0.0093 | 0.3 | 0.00 | 0.0445 | 0.1 | 4.78x |
| 128 | 8,192 | 0.025 | 0.0097 | 2.5 | 0.00 | 0.0440 | 0.6 | 4.53x |
| 1,024 | 65,536 | 0.197 | 0.0262 | 7.5 | 0.00 | 0.0465 | 4.2 | 1.77x |
| 8,192 | 524,288 | 1.573 | 0.1551 | 10.1 | 0.00 | 0.1205 | 13.1 | 0.78x |
