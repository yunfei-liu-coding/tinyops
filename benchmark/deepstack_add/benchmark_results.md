# DeepStack Add Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: clone + masked add: (2 * tokens + 25% visual) * hidden * elem_size

## float32

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1,048,576 | 9.437 | 0.0217 | 434.2 | 0.00 | 0.3110 | 30.3 | 14.31x |
| 2,048 | 4,194,304 | 37.749 | 0.0633 | 596.5 | 0.00 | 0.3801 | 99.3 | 6.01x |
| 8,192 | 16,777,216 | 150.995 | 0.2241 | 673.8 | 0.00 | 0.6637 | 227.5 | 2.96x |

## float16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1,048,576 | 4.719 | 0.0118 | 400.7 | 0.00 | 0.2873 | 16.4 | 24.40x |
| 2,048 | 4,194,304 | 18.874 | 0.0387 | 488.1 | 0.00 | 0.3264 | 57.8 | 8.44x |
| 8,192 | 16,777,216 | 75.497 | 0.1278 | 590.6 | 0.00 | 0.4894 | 154.3 | 3.83x |

## bfloat16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1,048,576 | 4.719 | 0.0117 | 403.3 | 0.00 | 0.2782 | 17.0 | 23.78x |
| 2,048 | 4,194,304 | 18.874 | 0.0383 | 493.1 | 0.00 | 0.3385 | 55.8 | 8.84x |
| 8,192 | 16,777,216 | 75.497 | 0.1278 | 590.6 | 0.00 | 0.5291 | 142.7 | 4.14x |
