# merge_states (K=4, heads=32, head_dim=128) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 16
- Bytes moved: read 4 states, write merged v (+ s f32)

## float32

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.083 | 0.0074 | 11.1 | 0.01 | 0.2816 | 0.3 | 37.92x |
| 4 | 16,384 | 0.330 | 0.0067 | 48.9 | 0.04 | 0.2692 | 1.2 | 39.89x |
| 16 | 65,536 | 1.321 | 0.0077 | 171.5 | 0.14 | 0.2862 | 4.6 | 37.16x |
| 64 | 262,144 | 5.284 | 0.0132 | 399.9 | 0.32 | 0.2778 | 19.0 | 21.02x |
| 256 | 1,048,576 | 21.135 | 0.0359 | 588.7 | 0.47 | 0.2872 | 73.6 | 8.00x |

## float16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.042 | 0.0068 | 6.1 | 0.01 | 0.3307 | 0.1 | 48.74x |
| 4 | 16,384 | 0.166 | 0.0067 | 24.7 | 0.04 | 0.3480 | 0.5 | 51.75x |
| 16 | 65,536 | 0.666 | 0.0083 | 80.7 | 0.13 | 0.3509 | 1.9 | 42.52x |
| 64 | 262,144 | 2.662 | 0.0129 | 206.4 | 0.33 | 0.3789 | 7.0 | 29.38x |
| 256 | 1,048,576 | 10.650 | 0.0357 | 298.2 | 0.47 | 0.3737 | 28.5 | 10.46x |

## bfloat16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.042 | 0.0069 | 6.0 | 0.01 | 0.3233 | 0.1 | 46.62x |
| 4 | 16,384 | 0.166 | 0.0071 | 23.3 | 0.04 | 0.3495 | 0.5 | 48.94x |
| 16 | 65,536 | 0.666 | 0.0080 | 83.6 | 0.13 | 0.3536 | 1.9 | 44.42x |
| 64 | 262,144 | 2.662 | 0.0133 | 200.5 | 0.32 | 0.3516 | 7.6 | 26.48x |
| 256 | 1,048,576 | 10.650 | 0.0342 | 311.5 | 0.49 | 0.3716 | 28.7 | 10.87x |
