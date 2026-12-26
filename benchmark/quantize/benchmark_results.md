# Quantize / Dequantize Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak HBM bandwidth: 912.1 GB/s
- Configuration: `K = 4096`, rows in {1024, 4096}
- Bytes moved: algorithmic minimum (read inputs once + write outputs; row kernels read inputs in two passes, second pass hits L1/L2)

## quantize_per_token

### float32

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4,194,304 | 20.976 | 0.0365 | 574.8 | 0.3545 | 59.2 | 9.71x |
| 4,096 | 16,777,216 | 83.902 | 0.1366 | 614.4 | 1.2220 | 68.7 | 8.95x |

### float16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4,194,304 | 12.587 | 0.0206 | 610.7 | 0.3887 | 32.4 | 18.86x |
| 4,096 | 16,777,216 | 50.348 | 0.0773 | 651.6 | 1.3481 | 37.3 | 17.45x |

### bfloat16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4,194,304 | 12.587 | 0.0204 | 617.2 | 0.3869 | 32.5 | 18.97x |
| 4,096 | 16,777,216 | 50.348 | 0.0774 | 650.8 | 1.3458 | 37.4 | 17.40x |


## quantize_per_channel

### float32

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4,194,304 | 20.976 | 0.0359 | 583.8 | 0.3498 | 60.0 | 9.74x |
| 4,096 | 16,777,216 | 83.902 | 0.1357 | 618.2 | 1.2167 | 69.0 | 8.96x |

### float16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4,194,304 | 12.587 | 0.0239 | 527.1 | 0.3857 | 32.6 | 16.15x |
| 4,096 | 16,777,216 | 50.348 | 0.0775 | 650.1 | 1.3441 | 37.5 | 17.35x |

### bfloat16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4,194,304 | 12.587 | 0.0242 | 519.1 | 0.3879 | 32.4 | 16.00x |
| 4,096 | 16,777,216 | 50.348 | 0.0772 | 652.4 | 1.3455 | 37.4 | 17.44x |


## dequantize

### float32

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4,194,304 | 20.976 | 0.0301 | 696.6 | 0.0788 | 266.0 | 2.62x |
| 4,096 | 16,777,216 | 83.902 | 0.1074 | 781.0 | 0.2811 | 298.4 | 2.62x |

### float16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4,194,304 | 12.587 | 0.0194 | 647.7 | 0.1144 | 110.0 | 5.89x |
| 4,096 | 16,777,216 | 50.348 | 0.0653 | 771.5 | 0.4076 | 123.5 | 6.25x |

### bfloat16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4,194,304 | 12.587 | 0.0230 | 548.1 | 0.1145 | 110.0 | 4.98x |
| 4,096 | 16,777,216 | 50.348 | 0.0653 | 771.5 | 0.4080 | 123.4 | 6.25x |


## silu_and_mul_quant

### float32

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4,194,304 | 37.753 | 0.0905 | 417.1 | 0.4624 | 81.7 | 5.11x |
| 4,096 | 16,777,216 | 151.011 | 0.3385 | 446.1 | 1.6378 | 92.2 | 4.84x |

### float16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4,194,304 | 20.976 | 0.0428 | 489.7 | 0.4422 | 47.4 | 10.32x |
| 4,096 | 16,777,216 | 83.902 | 0.1645 | 510.1 | 1.5561 | 53.9 | 9.46x |

### bfloat16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4,194,304 | 20.976 | 0.0428 | 489.9 | 0.4393 | 47.7 | 10.26x |
| 4,096 | 16,777,216 | 83.902 | 0.1653 | 507.5 | 1.5553 | 53.9 | 9.41x |

