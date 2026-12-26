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
| 512 | 131,072 | 1.053 | 0.0303 | 34.8 | 0.07 | 0.2% | 0.4990 | 2.1 | 0.00 | 0.0% | 16.49x |
| 1,024 | 262,144 | 2.101 | 0.0271 | 77.5 | 0.15 | 0.4% | 0.6296 | 3.3 | 0.01 | 0.0% | 23.23x |
| 2,048 | 524,288 | 4.198 | 0.0337 | 124.6 | 0.25 | 0.7% | 0.9522 | 4.4 | 0.01 | 0.0% | 28.26x |
| 4,096 | 1,048,576 | 8.393 | 0.0406 | 206.9 | 0.41 | 1.2% | 1.5758 | 5.3 | 0.01 | 0.0% | 38.86x |
| 8,192 | 2,097,152 | 16.781 | 0.0673 | 249.4 | 0.50 | 1.4% | 2.7125 | 6.2 | 0.01 | 0.0% | 40.31x |

## float16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA)

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 131,072 | 0.526 | 0.0264 | 19.9 | 0.08 | 0.2% | 0.3553 | 1.5 | 0.01 | 0.0% | 13.45x |
| 1,024 | 262,144 | 1.051 | 0.0275 | 38.2 | 0.15 | 0.4% | 0.3726 | 2.8 | 0.01 | 0.0% | 13.56x |
| 2,048 | 524,288 | 2.099 | 0.0288 | 72.9 | 0.29 | 0.8% | 0.4223 | 5.0 | 0.02 | 0.1% | 14.67x |
| 4,096 | 1,048,576 | 4.196 | 0.0308 | 136.3 | 0.54 | 1.6% | 0.4529 | 9.3 | 0.04 | 0.1% | 14.71x |
| 8,192 | 2,097,152 | 8.391 | 0.0656 | 127.9 | 0.51 | 1.5% | 0.5831 | 14.4 | 0.06 | 0.2% | 8.89x |

## bfloat16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 SIMT FMA)

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 131,072 | 0.526 | 0.0266 | 19.8 | 0.08 | 0.2% | 0.3431 | 1.5 | 0.01 | 0.0% | 12.90x |
| 1,024 | 262,144 | 1.051 | 0.0272 | 38.7 | 0.15 | 0.4% | 0.3711 | 2.8 | 0.01 | 0.0% | 13.67x |
| 2,048 | 524,288 | 2.099 | 0.0290 | 72.3 | 0.29 | 0.8% | 0.3943 | 5.3 | 0.02 | 0.1% | 13.59x |
| 4,096 | 1,048,576 | 4.196 | 0.0339 | 123.9 | 0.50 | 1.4% | 0.4757 | 8.8 | 0.04 | 0.1% | 14.04x |
| 8,192 | 2,097,152 | 8.391 | 0.0657 | 127.7 | 0.51 | 1.5% | 0.6008 | 14.0 | 0.06 | 0.2% | 9.14x |
