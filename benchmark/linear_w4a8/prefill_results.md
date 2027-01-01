# Linear W4A8 Prefill Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak HBM bandwidth: 912.1 GB/s
- Theoretical peak INT8 Tensor Core throughput (nominal clock): 277.71 TOPS
- Configuration: `N = K = 4096`, AWQ group_size = 128, per-token per-group int8 activation, fp32 bias
- Torch baseline: `tinyops.awq_dequantize` (AWQ int4 -> bfloat16) + activation dequant + `F.linear` per call
- Effective FLOPs: `2 * M * N * K`

## out_dtype = float32

| M | numel | bytes (MB) | tinyops (ms) | tinyops TOPS | tinyops %peak | torch (ms) | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 11.633 | 0.1497 | 28.69 | 10.3% | 0.1884 | 22.80 | 8.2% | 1.26x |
| 512 | 2,097,152 | 19.546 | 0.4231 | 40.60 | 14.6% | 0.4950 | 34.71 | 12.5% | 1.17x |
| 2,048 | 8,388,608 | 51.200 | 1.2861 | 53.43 | 19.2% | 1.4060 | 48.88 | 17.6% | 1.09x |
| 4,096 | 16,777,216 | 93.405 | 2.3677 | 58.05 | 20.9% | 2.7441 | 50.08 | 18.0% | 1.16x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TOPS | tinyops %peak | torch (ms) | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 10.584 | 0.1319 | 32.56 | 11.7% | 0.1739 | 24.70 | 8.9% | 1.32x |
| 512 | 2,097,152 | 15.352 | 0.3713 | 46.27 | 16.7% | 0.4413 | 38.93 | 14.0% | 1.19x |
| 2,048 | 8,388,608 | 34.423 | 1.1387 | 60.35 | 21.7% | 1.3933 | 49.32 | 17.8% | 1.22x |
| 4,096 | 16,777,216 | 59.851 | 2.3949 | 57.39 | 20.7% | 2.7630 | 49.74 | 17.9% | 1.15x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TOPS | tinyops %peak | torch (ms) | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 10.584 | 0.1321 | 32.51 | 11.7% | 0.1712 | 25.09 | 9.0% | 1.30x |
| 512 | 2,097,152 | 15.352 | 0.3734 | 46.02 | 16.6% | 0.4307 | 39.89 | 14.4% | 1.15x |
| 2,048 | 8,388,608 | 34.423 | 1.1534 | 59.58 | 21.5% | 1.3586 | 50.58 | 18.2% | 1.18x |
| 4,096 | 16,777,216 | 59.851 | 2.3800 | 57.75 | 20.8% | 2.6188 | 52.48 | 18.9% | 1.10x |
