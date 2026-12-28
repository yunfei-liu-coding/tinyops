# merge_state_in_place (heads=32, head_dim=128) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 4
- Bytes moved: read v+v_other, write v (+ s f32)

## float32

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.066 | 0.0054 | 12.3 | 0.00 | 0.0851 | 0.8 | 15.90x |
| 4 | 16,384 | 0.264 | 0.0052 | 50.4 | 0.01 | 0.0946 | 2.8 | 18.05x |
| 16 | 65,536 | 1.057 | 0.0062 | 171.6 | 0.04 | 0.0938 | 11.3 | 15.23x |
| 64 | 262,144 | 4.227 | 0.0091 | 466.3 | 0.12 | 0.0832 | 50.8 | 9.18x |
| 256 | 1,048,576 | 16.908 | 0.0279 | 605.2 | 0.15 | 0.1065 | 158.8 | 3.81x |

## float16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.033 | 0.0050 | 6.6 | 0.00 | 0.1081 | 0.3 | 21.59x |
| 4 | 16,384 | 0.133 | 0.0051 | 26.0 | 0.01 | 0.1112 | 1.2 | 21.73x |
| 16 | 65,536 | 0.532 | 0.0062 | 86.3 | 0.04 | 0.1055 | 5.0 | 17.09x |
| 64 | 262,144 | 2.130 | 0.0083 | 256.8 | 0.13 | 0.1084 | 19.7 | 13.07x |
| 256 | 1,048,576 | 8.520 | 0.0194 | 439.2 | 0.22 | 0.1284 | 66.4 | 6.62x |

## bfloat16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.033 | 0.0050 | 6.6 | 0.00 | 0.1110 | 0.3 | 22.06x |
| 4 | 16,384 | 0.133 | 0.0053 | 25.0 | 0.01 | 0.1051 | 1.3 | 19.75x |
| 16 | 65,536 | 0.532 | 0.0060 | 88.7 | 0.04 | 0.1085 | 4.9 | 18.08x |
| 64 | 262,144 | 2.130 | 0.0085 | 250.2 | 0.12 | 0.1019 | 20.9 | 11.97x |
| 256 | 1,048,576 | 8.520 | 0.0225 | 379.3 | 0.19 | 0.1263 | 67.4 | 5.62x |
