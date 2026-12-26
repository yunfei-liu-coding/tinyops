# Causal Conv Decode Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 8
- Bytes moved: read x + read state + read weight + write state + write out: (2 * batch + 1) * C * K * elem_size

## float32

| batch | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8,192 | 0.393 | 0.0239 | 16.5 | 0.00 | 0.0353 | 11.1 | 1.48x |
| 8 | 65,536 | 2.228 | 0.0239 | 93.3 | 0.00 | 0.0330 | 67.6 | 1.38x |
| 32 | 262,144 | 8.520 | 0.0241 | 352.8 | 0.00 | 0.0687 | 124.1 | 2.84x |
| 128 | 1,048,576 | 33.686 | 0.0602 | 559.8 | 0.00 | 0.1257 | 267.9 | 2.09x |

## float16

| batch | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8,192 | 0.197 | 0.0239 | 8.2 | 0.00 | 0.0397 | 5.0 | 1.66x |
| 8 | 65,536 | 1.114 | 0.0241 | 46.2 | 0.00 | 0.0697 | 16.0 | 2.89x |
| 32 | 262,144 | 4.260 | 0.0285 | 149.3 | 0.00 | 0.1956 | 21.8 | 6.85x |
| 128 | 1,048,576 | 16.843 | 0.0473 | 355.7 | 0.00 | 0.7720 | 21.8 | 16.30x |

## bfloat16

| batch | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8,192 | 0.197 | 0.0197 | 10.0 | 0.00 | 0.0366 | 5.4 | 1.85x |
| 8 | 65,536 | 1.114 | 0.0200 | 55.7 | 0.00 | 0.0385 | 28.9 | 1.93x |
| 32 | 262,144 | 4.260 | 0.0202 | 211.2 | 0.00 | 0.0517 | 82.4 | 2.56x |
| 128 | 1,048,576 | 16.843 | 0.0414 | 406.9 | 0.00 | 0.0830 | 203.0 | 2.00x |
