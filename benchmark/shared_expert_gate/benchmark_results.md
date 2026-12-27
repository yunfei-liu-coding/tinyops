# shared_expert_gate (hidden=2560) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 0
- Bytes moved: read x + weight + out, write y: (3 * T * H + H) * elem_size

## float32

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,560 | 0.041 | 0.0059 | 6.9 | 0.00 | 0.0241 | 1.7 | 4.07x |
| 8 | 20,480 | 0.256 | 0.0059 | 43.2 | 0.00 | 0.0250 | 10.2 | 4.23x |
| 32 | 81,920 | 0.993 | 0.0064 | 155.0 | 0.00 | 0.0255 | 38.9 | 3.98x |
| 128 | 327,680 | 3.942 | 0.0088 | 448.7 | 0.00 | 0.0445 | 88.6 | 5.06x |
| 512 | 1,310,720 | 15.739 | 0.0240 | 654.5 | 0.00 | 0.0356 | 442.1 | 1.48x |

## float16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,560 | 0.020 | 0.0060 | 3.4 | 0.00 | 0.0516 | 0.4 | 8.54x |
| 8 | 20,480 | 0.128 | 0.0060 | 21.4 | 0.00 | 0.0576 | 2.2 | 9.62x |
| 32 | 81,920 | 0.497 | 0.0058 | 85.5 | 0.00 | 0.0500 | 9.9 | 8.62x |
| 128 | 327,680 | 1.971 | 0.0071 | 278.8 | 0.00 | 0.0510 | 38.6 | 7.22x |
| 512 | 1,310,720 | 7.869 | 0.0161 | 488.8 | 0.00 | 0.0710 | 110.8 | 4.41x |

## bfloat16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,560 | 0.020 | 0.0055 | 3.7 | 0.00 | 0.0659 | 0.3 | 12.01x |
| 8 | 20,480 | 0.128 | 0.0101 | 12.6 | 0.00 | 0.0716 | 1.8 | 7.07x |
| 32 | 81,920 | 0.497 | 0.0072 | 69.2 | 0.00 | 0.0844 | 5.9 | 11.76x |
| 128 | 327,680 | 1.971 | 0.0113 | 173.8 | 0.00 | 0.0517 | 38.1 | 4.56x |
| 512 | 1,310,720 | 7.869 | 0.0161 | 488.6 | 0.00 | 0.0692 | 113.8 | 4.29x |
