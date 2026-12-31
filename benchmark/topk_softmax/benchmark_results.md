# topk_softmax (experts=64, k=8, normalize=True) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: read logits + write fp32 weights + int32 ids: T * (E * elem_size + k * 8)

## float32

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 0.000 | 0.0081 | 0.0 | 0.00 | 0.0368 | 0.0 | 4.52x |
| 16 | 1,024 | 0.005 | 0.0096 | 0.5 | 0.00 | 0.0403 | 0.1 | 4.22x |
| 128 | 8,192 | 0.041 | 0.0095 | 4.3 | 0.00 | 0.0423 | 1.0 | 4.47x |
| 1,024 | 65,536 | 0.328 | 0.0108 | 30.4 | 0.00 | 0.0449 | 7.3 | 4.17x |
| 8,192 | 524,288 | 2.621 | 0.0331 | 79.3 | 0.00 | 0.0914 | 28.7 | 2.76x |

## float16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 0.000 | 0.0083 | 0.0 | 0.00 | 0.0426 | 0.0 | 5.10x |
| 16 | 1,024 | 0.003 | 0.0085 | 0.4 | 0.00 | 0.0450 | 0.1 | 5.28x |
| 128 | 8,192 | 0.025 | 0.0086 | 2.9 | 0.00 | 0.0454 | 0.5 | 5.29x |
| 1,024 | 65,536 | 0.197 | 0.0092 | 21.3 | 0.00 | 0.0493 | 4.0 | 5.35x |
| 8,192 | 524,288 | 1.573 | 0.0282 | 55.9 | 0.00 | 0.0926 | 17.0 | 3.29x |

## bfloat16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 0.000 | 0.0074 | 0.0 | 0.00 | 0.0445 | 0.0 | 6.04x |
| 16 | 1,024 | 0.003 | 0.0088 | 0.3 | 0.00 | 0.0492 | 0.1 | 5.58x |
| 128 | 8,192 | 0.025 | 0.0088 | 2.8 | 0.00 | 0.0474 | 0.5 | 5.41x |
| 1,024 | 65,536 | 0.197 | 0.0094 | 20.8 | 0.00 | 0.0463 | 4.2 | 4.91x |
| 8,192 | 524,288 | 1.573 | 0.0284 | 55.5 | 0.00 | 0.0927 | 17.0 | 3.27x |
