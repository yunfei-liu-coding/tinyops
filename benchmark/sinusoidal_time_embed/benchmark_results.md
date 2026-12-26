# Sinusoidal Time Embed Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Config: dimension=1024, min_period=0.004, max_period=4.0

## float32

| batch | tinyops (ms) | torch (ms) | speedup |
|---:|---:|---:|---:|
| 1 | 0.0053 | 0.0831 | 15.61x |
| 4 | 0.0054 | 0.0894 | 16.47x |
| 16 | 0.0054 | 0.0905 | 16.82x |
| 64 | 0.0060 | 0.0827 | 13.79x |

## float16

| batch | tinyops (ms) | torch (ms) | speedup |
|---:|---:|---:|---:|
| 1 | 0.0054 | 0.1006 | 18.76x |
| 4 | 0.0056 | 0.0986 | 17.53x |
| 16 | 0.0054 | 0.1073 | 19.90x |
| 64 | 0.0058 | 0.1020 | 17.67x |

## bfloat16

| batch | tinyops (ms) | torch (ms) | speedup |
|---:|---:|---:|---:|
| 1 | 0.0055 | 0.0998 | 18.23x |
| 4 | 0.0054 | 0.0977 | 17.95x |
| 16 | 0.0054 | 0.1033 | 19.03x |
| 64 | 0.0058 | 0.1051 | 18.17x |
