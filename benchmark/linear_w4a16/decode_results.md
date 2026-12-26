# Linear W4A16 Decode Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak HBM bandwidth: 912.1 GB/s
- Theoretical peak FP16/BF16 Tensor Core throughput (nominal clock): 69.43 TFLOPS
- Configuration: `N = K = 4096`, AWQ group_size = 128, bfloat16 activation, fp32 bias
- Torch baseline: `tinyops.awq_dequantize` (AWQ int4 -> bfloat16) + `F.linear` per call
- Effective FLOPs: `2 * M * N * K`; bytes: AWQ int4 weights + scales/qzeros + x + bias + out

## out_dtype = float32

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | torch TFLOPS | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 8.757 | 0.0460 | 190.3 | 0.73 | 0.1176 | 74.5 | 0.29 | 2.56x |
| 4 | 16,384 | 8.831 | 0.0453 | 195.1 | 2.97 | 0.1172 | 75.3 | 1.14 | 2.59x |
| 8 | 32,768 | 8.929 | 0.0466 | 191.6 | 5.76 | 0.1181 | 75.6 | 2.27 | 2.54x |
| 16 | 65,536 | 9.126 | 0.0475 | 192.1 | 11.30 | 0.1180 | 77.3 | 4.55 | 2.48x |
| 32 | 131,072 | 9.519 | 0.0800 | 119.0 | 13.42 | 0.1185 | 80.3 | 9.06 | 1.48x |
| 64 | 262,144 | 10.306 | 0.0856 | 120.5 | 25.10 | 0.1202 | 85.8 | 17.87 | 1.40x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | torch TFLOPS | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 8.749 | 0.0458 | 190.9 | 0.73 | 0.1187 | 73.7 | 0.28 | 2.59x |
| 4 | 16,384 | 8.798 | 0.0451 | 195.1 | 2.98 | 0.1180 | 74.6 | 1.14 | 2.62x |
| 8 | 32,768 | 8.864 | 0.0455 | 194.7 | 5.90 | 0.1186 | 74.7 | 2.26 | 2.61x |
| 16 | 65,536 | 8.995 | 0.0476 | 188.9 | 11.28 | 0.1162 | 77.4 | 4.62 | 2.44x |
| 32 | 131,072 | 9.257 | 0.0691 | 134.0 | 15.55 | 0.1174 | 78.9 | 9.15 | 1.70x |
| 64 | 262,144 | 9.781 | 0.0745 | 131.3 | 28.83 | 0.1169 | 83.7 | 18.37 | 1.57x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | torch TFLOPS | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 8.749 | 0.0406 | 215.6 | 0.83 | 0.1085 | 80.7 | 0.31 | 2.67x |
| 4 | 16,384 | 8.798 | 0.0408 | 215.9 | 3.29 | 0.1087 | 80.9 | 1.23 | 2.67x |
| 8 | 32,768 | 8.864 | 0.0412 | 215.1 | 6.51 | 0.1085 | 81.7 | 2.47 | 2.63x |
| 16 | 65,536 | 8.995 | 0.0420 | 214.2 | 12.79 | 0.1096 | 82.1 | 4.90 | 2.61x |
| 32 | 131,072 | 9.257 | 0.0697 | 132.7 | 15.40 | 0.1097 | 84.4 | 9.79 | 1.57x |
| 64 | 262,144 | 9.781 | 0.0739 | 132.4 | 29.07 | 0.1102 | 88.7 | 19.48 | 1.49x |
