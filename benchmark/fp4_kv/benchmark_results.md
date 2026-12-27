# quantize_compressed_kv_fp4 + dequant_compressed_kv_fp4 (E2M1, block-16 E4M3 scale, D=512) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 4
- Bytes moved: x read + out write + packed codes + block scales for both quantize and dequantize (baseline: torch reference composition)

## float32

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 32,768 | 0.561 | 0.0160 | 35.1 | 0.01 | 0.7941 | 0.7 | 49.71x |
| 256 | 131,072 | 2.245 | 0.0169 | 132.4 | 0.03 | 0.9550 | 2.4 | 56.35x |
| 1,024 | 524,288 | 8.978 | 0.0457 | 196.4 | 0.05 | 1.5048 | 6.0 | 32.91x |

## float16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 32,768 | 0.299 | 0.0144 | 20.8 | 0.01 | 1.5703 | 0.2 | 109.14x |
| 256 | 131,072 | 1.196 | 0.0146 | 81.7 | 0.04 | 3.0798 | 0.4 | 210.33x |
| 1,024 | 524,288 | 4.784 | 0.0464 | 103.0 | 0.05 | 2.0893 | 2.3 | 44.99x |

## bfloat16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 32,768 | 0.299 | 0.0138 | 21.7 | 0.01 | 2.6512 | 0.1 | 192.49x |
| 256 | 131,072 | 1.196 | 0.0143 | 83.4 | 0.04 | 2.0903 | 0.6 | 145.81x |
| 1,024 | 524,288 | 4.784 | 0.0711 | 67.3 | 0.03 | 2.2637 | 2.1 | 31.83x |
