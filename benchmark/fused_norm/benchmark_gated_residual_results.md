# gated_residual_rmsnorm (hidden=4096, residual fp32) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 12
- Bytes moved: read branch+residual+weight+alpha+beta, write out

## float32

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.147 | 0.0070 | 21.1 | 0.01 | 0.0638 | 2.3 | 9.10x |
| 16 | 65,536 | 1.622 | 0.0074 | 220.3 | 0.11 | 0.0657 | 24.7 | 8.92x |
| 128 | 524,288 | 12.632 | 0.0167 | 758.6 | 0.38 | 0.0739 | 170.9 | 4.44x |
| 1,024 | 4,194,304 | 100.712 | 0.0819 | 1229.1 | 0.61 | 0.3345 | 301.1 | 4.08x |
| 4,096 | 16,777,216 | 402.702 | 0.3180 | 1266.3 | 0.63 | 1.1869 | 339.3 | 3.73x |

## float16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.123 | 0.0069 | 17.7 | 0.01 | 0.0716 | 1.7 | 10.30x |
| 16 | 65,536 | 1.229 | 0.0071 | 172.1 | 0.11 | 0.0679 | 18.1 | 9.52x |
| 128 | 524,288 | 9.486 | 0.0097 | 982.9 | 0.65 | 0.0821 | 115.5 | 8.51x |
| 1,024 | 4,194,304 | 75.547 | 0.0606 | 1247.3 | 0.83 | 0.3721 | 203.0 | 6.14x |
| 4,096 | 16,777,216 | 302.039 | 0.2312 | 1306.6 | 0.87 | 1.3170 | 229.3 | 5.70x |

## bfloat16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.123 | 0.0069 | 17.7 | 0.01 | 0.0738 | 1.7 | 10.66x |
| 16 | 65,536 | 1.229 | 0.0070 | 175.8 | 0.11 | 0.0674 | 18.2 | 9.64x |
| 128 | 524,288 | 9.486 | 0.0125 | 759.7 | 0.50 | 0.0810 | 117.1 | 6.49x |
| 1,024 | 4,194,304 | 75.547 | 0.0606 | 1246.8 | 0.83 | 0.3736 | 202.2 | 6.17x |
| 4,096 | 16,777,216 | 302.039 | 0.2312 | 1306.3 | 0.87 | 1.3175 | 229.3 | 5.70x |
