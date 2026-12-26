# Masked Scatter Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: input copy + output write + 25% visual rows: (2 * tokens + visual) * hidden * elem_size

## float32

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1,048,576 | 9.437 | 0.0193 | 488.0 | 0.00 | 0.0735 | 128.4 | 3.80x |
| 2,048 | 4,194,304 | 37.749 | 0.0569 | 663.8 | 0.00 | 0.2185 | 172.8 | 3.84x |
| 8,192 | 16,777,216 | 150.995 | 0.1996 | 756.3 | 0.00 | 0.7835 | 192.7 | 3.92x |

## float16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1,048,576 | 4.719 | 0.0107 | 441.3 | 0.00 | 0.0602 | 78.4 | 5.63x |
| 2,048 | 4,194,304 | 18.874 | 0.0359 | 525.1 | 0.00 | 0.1747 | 108.0 | 4.86x |
| 8,192 | 16,777,216 | 75.497 | 0.1185 | 637.2 | 0.00 | 0.6112 | 123.5 | 5.16x |

## bfloat16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1,048,576 | 4.719 | 0.0106 | 444.3 | 0.00 | 0.0600 | 78.7 | 5.65x |
| 2,048 | 4,194,304 | 18.874 | 0.0361 | 522.6 | 0.00 | 0.1750 | 107.8 | 4.85x |
| 8,192 | 16,777,216 | 75.497 | 0.1183 | 638.1 | 0.00 | 0.6116 | 123.4 | 5.17x |
