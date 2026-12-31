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
| 1 | 4,096 | 8.757 | 0.0481 | 182.0 | 0.70 | 0.1177 | 74.4 | 0.29 | 2.45x |
| 4 | 16,384 | 8.831 | 0.0479 | 184.5 | 2.80 | 0.1163 | 75.9 | 1.15 | 2.43x |
| 8 | 32,768 | 8.929 | 0.0486 | 183.8 | 5.52 | 0.1166 | 76.6 | 2.30 | 2.40x |
| 16 | 65,536 | 9.126 | 0.0493 | 185.1 | 10.89 | 0.1179 | 77.4 | 4.55 | 2.39x |
| 32 | 131,072 | 9.519 | 0.0678 | 140.3 | 15.83 | 0.1195 | 79.7 | 8.99 | 1.76x |
| 64 | 262,144 | 10.306 | 0.0720 | 143.2 | 29.83 | 0.1196 | 86.2 | 17.96 | 1.66x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | torch TFLOPS | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 8.749 | 0.0479 | 182.6 | 0.70 | 0.1162 | 75.3 | 0.29 | 2.42x |
| 4 | 16,384 | 8.798 | 0.0428 | 205.6 | 3.14 | 0.1151 | 76.4 | 1.17 | 2.69x |
| 8 | 32,768 | 8.864 | 0.0429 | 206.8 | 6.26 | 0.1148 | 77.2 | 2.34 | 2.68x |
| 16 | 65,536 | 8.995 | 0.0433 | 207.7 | 12.39 | 0.1161 | 77.5 | 4.63 | 2.68x |
| 32 | 131,072 | 9.257 | 0.0586 | 158.0 | 18.33 | 0.1158 | 79.9 | 9.27 | 1.98x |
| 64 | 262,144 | 9.781 | 0.0642 | 152.5 | 33.47 | 0.1168 | 83.7 | 18.38 | 1.82x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | torch TFLOPS | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 8.749 | 0.0427 | 205.1 | 0.79 | 0.1085 | 80.7 | 0.31 | 2.54x |
| 4 | 16,384 | 8.798 | 0.0421 | 208.8 | 3.19 | 0.1088 | 80.9 | 1.23 | 2.58x |
| 8 | 32,768 | 8.864 | 0.0429 | 206.8 | 6.26 | 0.1086 | 81.6 | 2.47 | 2.54x |
| 16 | 65,536 | 8.995 | 0.0434 | 207.2 | 12.37 | 0.1095 | 82.1 | 4.90 | 2.52x |
| 32 | 131,072 | 9.257 | 0.0584 | 158.5 | 18.38 | 0.1095 | 84.5 | 9.80 | 1.87x |
| 64 | 262,144 | 9.781 | 0.0641 | 152.7 | 33.53 | 0.1102 | 88.7 | 19.48 | 1.72x |
