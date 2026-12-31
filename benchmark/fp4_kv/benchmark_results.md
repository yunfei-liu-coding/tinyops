# quantize_compressed_kv_fp4 + dequant_compressed_kv_fp4 (E2M1, block-16 E4M3 scale, D=512) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 4
- Bytes moved: x read + out write + packed codes + block scales for both quantize and dequantize (baseline: torch reference composition)

## float32

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 32,768 | 0.561 | 0.0145 | 38.7 | 0.01 | 0.6456 | 0.9 | 44.55x |
| 256 | 131,072 | 2.245 | 0.0150 | 149.6 | 0.03 | 0.6765 | 3.3 | 45.10x |
| 1,024 | 524,288 | 8.978 | 0.0202 | 445.1 | 0.10 | 0.9266 | 9.7 | 45.93x |

## float16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 32,768 | 0.299 | 0.0145 | 20.6 | 0.01 | 0.6564 | 0.5 | 45.30x |
| 256 | 131,072 | 1.196 | 0.0143 | 83.4 | 0.04 | 0.6911 | 1.7 | 48.21x |
| 1,024 | 524,288 | 4.784 | 0.0164 | 291.1 | 0.13 | 0.8695 | 5.5 | 52.91x |

## bfloat16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 32,768 | 0.299 | 0.0141 | 21.2 | 0.01 | 0.6474 | 0.5 | 45.98x |
| 256 | 131,072 | 1.196 | 0.0145 | 82.5 | 0.04 | 0.6801 | 1.8 | 46.94x |
| 1,024 | 524,288 | 4.784 | 0.0164 | 291.1 | 0.13 | 0.8746 | 5.5 | 53.22x |
