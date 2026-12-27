# qsa_index_q_norm_rope_store (nq=16, D=128, rot=64, M-RoPE, raw-K/pos store) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 6
- Bytes moved: qk read + q_out write + raw key state store + cos/sin cache reads + weight (baseline: unfused torch norm + M-RoPE + store)

## float32

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 131,072 | 1.426 | 0.0122 | 116.5 | 0.06 | 2.1224 | 0.7 | 173.45x |
| 256 | 524,288 | 5.702 | 0.0122 | 467.9 | 0.26 | 1.9793 | 2.9 | 162.43x |
| 1,024 | 2,097,152 | 22.807 | 0.0367 | 621.3 | 0.34 | 2.0332 | 11.2 | 55.38x |

## float16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 131,072 | 0.852 | 0.0103 | 82.8 | 0.08 | 2.0910 | 0.4 | 203.18x |
| 256 | 524,288 | 3.408 | 0.0119 | 286.9 | 0.26 | 2.3164 | 1.5 | 195.01x |
| 1,024 | 2,097,152 | 13.632 | 0.0273 | 499.5 | 0.46 | 2.1534 | 6.3 | 78.91x |

## bfloat16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 131,072 | 0.852 | 0.0103 | 82.8 | 0.08 | 2.0633 | 0.4 | 200.49x |
| 256 | 524,288 | 3.408 | 0.0124 | 275.1 | 0.25 | 2.1921 | 1.6 | 176.92x |
| 1,024 | 2,097,152 | 13.632 | 0.0272 | 500.5 | 0.46 | 2.3848 | 5.7 | 87.55x |
