# unpad Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: zero-fill padded + read packed + write valid rows: (B*S + 2*kept) * hidden * elem_size (75% valid)

## float32

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 2,097,152 | 20.972 | 0.0330 | 634.8 | 0.00 | 0.0350 | 599.9 | 1.06x |
| 2,048 | 8,388,608 | 83.886 | 0.1094 | 767.1 | 0.00 | 0.1112 | 754.3 | 1.02x |
| 8,192 | 33,554,432 | 335.544 | 0.4072 | 824.0 | 0.00 | 0.4075 | 823.4 | 1.00x |

## float16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 2,097,152 | 10.486 | 0.0165 | 637.0 | 0.00 | 0.0227 | 462.0 | 1.38x |
| 2,048 | 8,388,608 | 41.943 | 0.0595 | 705.0 | 0.00 | 0.0661 | 634.3 | 1.11x |
| 8,192 | 33,554,432 | 167.772 | 0.2090 | 802.7 | 0.00 | 0.2329 | 720.4 | 1.11x |

## bfloat16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 2,097,152 | 10.486 | 0.0162 | 646.1 | 0.00 | 0.0225 | 466.8 | 1.38x |
| 2,048 | 8,388,608 | 41.943 | 0.0594 | 706.3 | 0.00 | 0.0667 | 628.4 | 1.12x |
| 8,192 | 33,554,432 | 167.772 | 0.2091 | 802.5 | 0.00 | 0.2329 | 720.4 | 1.11x |
