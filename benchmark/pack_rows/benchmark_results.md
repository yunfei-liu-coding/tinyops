# pack_rows Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: read kept rows + write packed rows: 2 * kept * hidden * elem_size (75% valid)

## float32

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1,572,864 | 12.583 | 0.1798 | 70.0 | 0.00 | 0.2777 | 45.3 | 1.54x |
| 2,048 | 6,291,456 | 50.332 | 0.2194 | 229.5 | 0.00 | 0.2933 | 171.6 | 1.34x |
| 8,192 | 25,165,824 | 201.327 | 0.4253 | 473.4 | 0.00 | 0.5527 | 364.3 | 1.30x |

## float16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1,572,864 | 6.291 | 0.1521 | 41.4 | 0.00 | 0.2080 | 30.2 | 1.37x |
| 2,048 | 6,291,456 | 25.166 | 0.1571 | 160.2 | 0.00 | 0.2880 | 87.4 | 1.83x |
| 8,192 | 25,165,824 | 100.663 | 0.3230 | 311.7 | 0.00 | 0.4410 | 228.3 | 1.37x |

## bfloat16

| seq_len | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1,572,864 | 6.291 | 0.1480 | 42.5 | 0.00 | 0.2581 | 24.4 | 1.74x |
| 2,048 | 6,291,456 | 25.166 | 0.1769 | 142.3 | 0.00 | 0.2644 | 95.2 | 1.49x |
| 8,192 | 25,165,824 | 100.663 | 0.2943 | 342.0 | 0.00 | 0.3591 | 280.3 | 1.22x |
