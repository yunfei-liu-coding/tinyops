# M-RoPE cos/sin Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: cos + sin output write: 2 * B * S * rotary_dim * 4 bytes

## float32

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 32,768 | 0.262 | 0.0075 | 34.8 | 0.00 | 0.0994 | 2.6 | 13.19x |
| 1,024 | 131,072 | 1.049 | 0.0080 | 130.3 | 0.00 | 0.0968 | 10.8 | 12.04x |
| 4,096 | 524,288 | 4.194 | 0.0088 | 474.9 | 0.00 | 0.0981 | 42.8 | 11.10x |

## float16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 32,768 | 0.262 | 0.0087 | 30.1 | 0.00 | 0.0996 | 2.6 | 11.43x |
| 1,024 | 131,072 | 1.049 | 0.0133 | 78.7 | 0.00 | 0.0929 | 11.3 | 6.97x |
| 4,096 | 524,288 | 4.194 | 0.0088 | 477.2 | 0.00 | 0.1054 | 39.8 | 11.99x |

## bfloat16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 32,768 | 0.262 | 0.0080 | 32.9 | 0.00 | 0.1166 | 2.2 | 14.61x |
| 1,024 | 131,072 | 1.049 | 0.0074 | 142.4 | 0.00 | 0.1140 | 9.2 | 15.48x |
| 4,096 | 524,288 | 4.194 | 0.0088 | 478.4 | 0.00 | 0.0961 | 43.6 | 10.96x |
