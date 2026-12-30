# merge_states (K=4, heads=32, head_dim=128) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 16
- Bytes moved: read 4 states, write merged v (+ s f32)

## float32

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.083 | 0.0073 | 11.3 | 0.01 | 0.2780 | 0.3 | 37.95x |
| 4 | 16,384 | 0.330 | 0.0072 | 46.1 | 0.04 | 0.2774 | 1.2 | 38.69x |
| 16 | 65,536 | 1.321 | 0.0094 | 140.7 | 0.11 | 0.2889 | 4.6 | 30.77x |
| 64 | 262,144 | 5.284 | 0.0088 | 599.8 | 0.48 | 0.2895 | 18.3 | 32.87x |
| 256 | 1,048,576 | 21.135 | 0.0313 | 674.4 | 0.54 | 0.2954 | 71.5 | 9.43x |

## float16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.042 | 0.0073 | 5.7 | 0.01 | 0.3512 | 0.1 | 48.38x |
| 4 | 16,384 | 0.166 | 0.0076 | 21.9 | 0.03 | 0.3541 | 0.5 | 46.56x |
| 16 | 65,536 | 0.666 | 0.0073 | 91.7 | 0.14 | 0.3569 | 1.9 | 49.20x |
| 64 | 262,144 | 2.662 | 0.0085 | 315.0 | 0.50 | 0.3191 | 8.3 | 37.75x |
| 256 | 1,048,576 | 10.650 | 0.0209 | 509.0 | 0.80 | 0.3787 | 28.1 | 18.10x |

## bfloat16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.042 | 0.0070 | 5.9 | 0.01 | 0.3370 | 0.1 | 48.17x |
| 4 | 16,384 | 0.166 | 0.0075 | 22.2 | 0.04 | 0.3690 | 0.5 | 49.33x |
| 16 | 65,536 | 0.666 | 0.0075 | 89.3 | 0.14 | 0.3636 | 1.8 | 48.79x |
| 64 | 262,144 | 2.662 | 0.0085 | 313.7 | 0.49 | 0.3501 | 7.6 | 41.25x |
| 256 | 1,048,576 | 10.650 | 0.0213 | 499.5 | 0.79 | 0.3777 | 28.2 | 17.71x |
