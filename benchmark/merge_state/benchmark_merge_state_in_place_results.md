# merge_state_in_place (heads=32, head_dim=128) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 4
- Bytes moved: read v+v_other, write v (+ s f32)

## float32

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.066 | 0.0054 | 12.2 | 0.00 | 0.0898 | 0.7 | 16.62x |
| 4 | 16,384 | 0.264 | 0.0054 | 48.6 | 0.01 | 0.0916 | 2.9 | 16.84x |
| 16 | 65,536 | 1.057 | 0.0052 | 201.6 | 0.05 | 0.0926 | 11.4 | 17.66x |
| 64 | 262,144 | 4.227 | 0.0068 | 621.8 | 0.15 | 0.0883 | 47.9 | 12.98x |
| 256 | 1,048,576 | 16.908 | 0.0210 | 805.9 | 0.20 | 0.1099 | 153.9 | 5.24x |

## float16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.033 | 0.0051 | 6.6 | 0.00 | 0.1144 | 0.3 | 22.65x |
| 4 | 16,384 | 0.133 | 0.0053 | 25.0 | 0.01 | 0.1132 | 1.2 | 21.28x |
| 16 | 65,536 | 0.532 | 0.0055 | 97.6 | 0.05 | 0.1152 | 4.6 | 21.12x |
| 64 | 262,144 | 2.130 | 0.0067 | 318.7 | 0.16 | 0.1081 | 19.7 | 16.18x |
| 256 | 1,048,576 | 8.520 | 0.0104 | 819.1 | 0.40 | 0.1277 | 66.7 | 12.28x |

## bfloat16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.033 | 0.0051 | 6.5 | 0.00 | 0.1124 | 0.3 | 21.94x |
| 4 | 16,384 | 0.133 | 0.0053 | 25.1 | 0.01 | 0.1070 | 1.2 | 20.19x |
| 16 | 65,536 | 0.532 | 0.0063 | 83.9 | 0.04 | 0.1183 | 4.5 | 18.64x |
| 64 | 262,144 | 2.130 | 0.0069 | 307.2 | 0.15 | 0.1150 | 18.5 | 16.58x |
| 256 | 1,048,576 | 8.520 | 0.0117 | 725.8 | 0.36 | 0.1282 | 66.4 | 10.93x |
