# Attention Decode Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 8
- Bytes moved: 2 * B * Hk * seq_len * D * elem_size (+ q / out)

## float32

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA)

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 131,072 | 1.053 | 0.0215 | 49.0 | 0.10 | 0.3% | 0.4635 | 2.3 | 0.00 | 0.0% | 21.57x |
| 1,024 | 262,144 | 2.101 | 0.0196 | 107.0 | 0.21 | 0.6% | 0.6056 | 3.5 | 0.01 | 0.0% | 30.84x |
| 2,048 | 524,288 | 4.198 | 0.0275 | 152.8 | 0.31 | 0.9% | 0.9064 | 4.6 | 0.01 | 0.0% | 33.00x |
| 4,096 | 1,048,576 | 8.393 | 0.0304 | 276.5 | 0.55 | 1.6% | 1.5015 | 5.6 | 0.01 | 0.0% | 49.46x |
| 8,192 | 2,097,152 | 16.781 | 0.0451 | 371.8 | 0.74 | 2.1% | 2.6810 | 6.3 | 0.01 | 0.0% | 59.39x |

## float16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA)

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 131,072 | 0.526 | 0.0196 | 26.9 | 0.11 | 0.3% | 0.3278 | 1.6 | 0.01 | 0.0% | 16.73x |
| 1,024 | 262,144 | 1.051 | 0.0198 | 53.0 | 0.21 | 0.6% | 0.3409 | 3.1 | 0.01 | 0.0% | 17.20x |
| 2,048 | 524,288 | 2.099 | 0.0295 | 71.2 | 0.28 | 0.8% | 0.3609 | 5.8 | 0.02 | 0.1% | 12.24x |
| 4,096 | 1,048,576 | 4.196 | 0.0265 | 158.4 | 0.63 | 1.8% | 0.4484 | 9.4 | 0.04 | 0.1% | 16.93x |
| 8,192 | 2,097,152 | 8.391 | 0.0431 | 194.5 | 0.78 | 2.2% | 0.5540 | 15.1 | 0.06 | 0.2% | 12.84x |

## bfloat16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA)

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 131,072 | 0.526 | 0.0242 | 21.8 | 0.09 | 0.2% | 0.3297 | 1.6 | 0.01 | 0.0% | 13.63x |
| 1,024 | 262,144 | 1.051 | 0.0222 | 47.4 | 0.19 | 0.5% | 0.3580 | 2.9 | 0.01 | 0.0% | 16.14x |
| 2,048 | 524,288 | 2.099 | 0.0254 | 82.5 | 0.33 | 1.0% | 0.4291 | 4.9 | 0.02 | 0.1% | 16.87x |
| 4,096 | 1,048,576 | 4.196 | 0.0335 | 125.2 | 0.50 | 1.4% | 0.5191 | 8.1 | 0.03 | 0.1% | 15.49x |
| 8,192 | 2,097,152 | 8.391 | 0.0554 | 151.4 | 0.61 | 1.7% | 0.7225 | 11.6 | 0.05 | 0.1% | 13.04x |
