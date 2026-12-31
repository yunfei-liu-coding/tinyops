# moe_sum_reduce (hidden=2560, experts=64, topk=8, block_size=64) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: read x rows + fp32 weights + write out rows: (T*k*H + T*H) * elem_size + T*k*4

## float32

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,560 | 0.092 | 0.0174 | 5.3 | 0.00 | 0.3629 | 0.3 | 20.81x |
| 8 | 20,480 | 0.738 | 0.0177 | 41.7 | 0.00 | 0.3505 | 2.1 | 19.80x |
| 32 | 81,920 | 2.950 | 0.0231 | 127.9 | 0.00 | 0.4185 | 7.1 | 18.14x |
| 128 | 327,680 | 11.801 | 0.0374 | 315.9 | 0.00 | 0.4797 | 24.6 | 12.84x |
| 512 | 1,310,720 | 47.202 | 0.0882 | 535.4 | 0.00 | 0.7601 | 62.1 | 8.62x |

## float16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,560 | 0.046 | 0.0176 | 2.6 | 0.00 | 0.3681 | 0.1 | 20.95x |
| 8 | 20,480 | 0.369 | 0.0165 | 22.3 | 0.00 | 0.3724 | 1.0 | 22.54x |
| 32 | 81,920 | 1.476 | 0.0191 | 77.2 | 0.00 | 0.4184 | 3.5 | 21.90x |
| 128 | 327,680 | 5.902 | 0.0243 | 243.0 | 0.00 | 0.4947 | 11.9 | 20.37x |
| 512 | 1,310,720 | 23.609 | 0.0570 | 414.0 | 0.00 | 0.7790 | 30.3 | 13.66x |

## bfloat16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,560 | 0.046 | 0.0161 | 2.9 | 0.00 | 0.3727 | 0.1 | 23.08x |
| 8 | 20,480 | 0.369 | 0.0204 | 18.1 | 0.00 | 0.3730 | 1.0 | 18.31x |
| 32 | 81,920 | 1.476 | 0.0194 | 76.0 | 0.00 | 0.4151 | 3.6 | 21.37x |
| 128 | 327,680 | 5.902 | 0.0244 | 241.5 | 0.00 | 0.5104 | 11.6 | 20.89x |
| 512 | 1,310,720 | 23.609 | 0.0569 | 414.9 | 0.00 | 0.7886 | 29.9 | 13.86x |
