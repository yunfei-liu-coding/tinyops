# Linear W4A8 Decode Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak HBM bandwidth: 912.1 GB/s
- Theoretical peak INT8 Tensor Core throughput (nominal clock): 277.71 TOPS
- Configuration: `N = K = 4096`, AWQ group_size = 128, per-token per-group int8 activation, fp32 bias
- Torch baseline: `tinyops.awq_dequantize` (AWQ int4 -> bfloat16) + activation dequant + `F.linear` per call
- Effective FLOPs: `2 * M * N * K`; bytes: AWQ int4 weights + fp32 scales/qzeros + int8 x + x_scale + bias + out

## out_dtype = float32

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TOPS | torch (ms) | torch GB/s | torch TOPS | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 9.015 | 0.0486 | 185.6 | 0.69 | 0.1397 | 64.5 | 0.24 | 2.88x |
| 4 | 16,384 | 9.077 | 0.0490 | 185.3 | 2.74 | 0.1391 | 65.3 | 0.96 | 2.84x |
| 8 | 32,768 | 9.160 | 0.0516 | 177.5 | 5.20 | 0.1400 | 65.4 | 1.92 | 2.71x |
| 16 | 65,536 | 9.325 | 0.0550 | 169.4 | 9.75 | 0.1411 | 66.1 | 3.81 | 2.56x |
| 32 | 131,072 | 9.654 | 0.0846 | 114.1 | 12.69 | 0.1414 | 68.3 | 7.59 | 1.67x |
| 64 | 262,144 | 10.314 | 0.0938 | 110.0 | 22.89 | 0.1414 | 73.0 | 15.19 | 1.51x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TOPS | torch (ms) | torch GB/s | torch TOPS | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 9.007 | 0.0444 | 202.9 | 0.76 | 0.1362 | 66.1 | 0.25 | 3.07x |
| 4 | 16,384 | 9.044 | 0.0444 | 203.7 | 3.02 | 0.1368 | 66.1 | 0.98 | 3.08x |
| 8 | 32,768 | 9.094 | 0.0483 | 188.4 | 5.56 | 0.1370 | 66.4 | 1.96 | 2.84x |
| 16 | 65,536 | 9.193 | 0.0502 | 183.0 | 10.69 | 0.1372 | 67.0 | 3.91 | 2.73x |
| 32 | 131,072 | 9.392 | 0.0764 | 122.9 | 14.06 | 0.1386 | 67.7 | 7.74 | 1.82x |
| 64 | 262,144 | 9.789 | 0.0841 | 116.4 | 25.53 | 0.1412 | 69.4 | 15.21 | 1.68x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TOPS | torch (ms) | torch GB/s | torch TOPS | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 9.007 | 0.0452 | 199.1 | 0.74 | 0.1519 | 59.3 | 0.22 | 3.36x |
| 4 | 16,384 | 9.044 | 0.0443 | 204.0 | 3.03 | 0.1410 | 64.1 | 0.95 | 3.18x |
| 8 | 32,768 | 9.094 | 0.0476 | 191.0 | 5.64 | 0.1360 | 66.9 | 1.97 | 2.86x |
| 16 | 65,536 | 9.193 | 0.0500 | 183.8 | 10.73 | 0.1357 | 67.8 | 3.96 | 2.71x |
| 32 | 131,072 | 9.392 | 0.0756 | 124.3 | 14.21 | 0.1368 | 68.7 | 7.85 | 1.81x |
| 64 | 262,144 | 9.789 | 0.0843 | 116.2 | 25.48 | 0.1404 | 69.7 | 15.29 | 1.67x |
