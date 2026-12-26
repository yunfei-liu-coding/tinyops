# Masked Embedding Lookup Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: embedding lookup + masked visual rows + output write: (2 * seq + visual) * hidden * elem_size

## float32

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1,048,576 | 9.441 | 0.0201 | 470.3 | 0.00 | 0.0886 | 106.6 | 4.41x |
| 2,048 | 4,194,304 | 37.765 | 0.0570 | 662.5 | 0.00 | 0.2630 | 143.6 | 4.61x |
| 8,192 | 16,777,216 | 151.060 | 0.1995 | 757.3 | 0.00 | 0.9516 | 158.8 | 4.77x |

## float16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1,048,576 | 4.723 | 0.0119 | 395.9 | 0.00 | 0.0685 | 68.9 | 5.74x |
| 2,048 | 4,194,304 | 18.891 | 0.0366 | 516.3 | 0.00 | 0.1982 | 95.3 | 5.42x |
| 8,192 | 16,777,216 | 75.563 | 0.1181 | 640.0 | 0.00 | 0.6975 | 108.3 | 5.91x |

## bfloat16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1,048,576 | 4.723 | 0.0200 | 236.3 | 0.00 | 0.0689 | 68.6 | 3.45x |
| 2,048 | 4,194,304 | 18.891 | 0.0366 | 515.8 | 0.00 | 0.1983 | 95.3 | 5.41x |
| 8,192 | 16,777,216 | 75.563 | 0.1179 | 640.7 | 0.00 | 0.6978 | 108.3 | 5.92x |
