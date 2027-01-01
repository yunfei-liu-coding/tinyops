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
| 1 | 4,096 | 9.015 | 0.0431 | 209.1 | 0.78 | 0.1387 | 65.0 | 0.24 | 3.22x |
| 4 | 16,384 | 9.077 | 0.0426 | 213.1 | 3.15 | 0.1380 | 65.8 | 0.97 | 3.24x |
| 8 | 32,768 | 9.160 | 0.0431 | 212.7 | 6.23 | 0.1387 | 66.0 | 1.94 | 3.22x |
| 16 | 65,536 | 9.325 | 0.0444 | 210.1 | 12.09 | 0.1393 | 67.0 | 3.86 | 3.14x |
| 32 | 131,072 | 9.654 | 0.0782 | 123.4 | 13.72 | 0.1418 | 68.1 | 7.57 | 1.81x |
| 64 | 262,144 | 10.314 | 0.0850 | 121.3 | 25.27 | 0.1467 | 70.3 | 14.63 | 1.73x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TOPS | torch (ms) | torch GB/s | torch TOPS | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 9.007 | 0.0428 | 210.6 | 0.78 | 0.1395 | 64.6 | 0.24 | 3.26x |
| 4 | 16,384 | 9.044 | 0.0386 | 234.3 | 3.48 | 0.1471 | 61.5 | 0.91 | 3.81x |
| 8 | 32,768 | 9.094 | 0.0381 | 238.7 | 7.05 | 0.1361 | 66.8 | 1.97 | 3.57x |
| 16 | 65,536 | 9.193 | 0.0393 | 233.8 | 13.65 | 0.1487 | 61.8 | 3.61 | 3.78x |
| 32 | 131,072 | 9.392 | 0.0695 | 135.2 | 15.45 | 0.1378 | 68.2 | 7.79 | 1.98x |
| 64 | 262,144 | 9.789 | 0.0753 | 130.1 | 28.53 | 0.1416 | 69.1 | 15.16 | 1.88x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TOPS | torch (ms) | torch GB/s | torch TOPS | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 9.007 | 0.0382 | 235.5 | 0.88 | 0.1333 | 67.6 | 0.25 | 3.49x |
| 4 | 16,384 | 9.044 | 0.0379 | 238.7 | 3.54 | 0.1337 | 67.7 | 1.00 | 3.53x |
| 8 | 32,768 | 9.094 | 0.0381 | 238.7 | 7.05 | 0.1330 | 68.4 | 2.02 | 3.49x |
| 16 | 65,536 | 9.193 | 0.0401 | 229.0 | 13.37 | 0.1344 | 68.4 | 3.99 | 3.35x |
| 32 | 131,072 | 9.392 | 0.0702 | 133.7 | 15.29 | 0.1391 | 67.5 | 7.72 | 1.98x |
| 64 | 262,144 | 9.789 | 0.0751 | 130.4 | 28.61 | 0.1395 | 70.2 | 15.40 | 1.86x |
