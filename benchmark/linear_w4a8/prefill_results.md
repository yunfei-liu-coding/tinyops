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
| 128 | 524,288 | 11.633 | 0.1513 | 28.38 | 10.2% | 0.1726 | 24.88 | 9.0% | 1.14x |
| 512 | 2,097,152 | 19.546 | 0.4213 | 40.78 | 14.7% | 0.4456 | 38.55 | 13.9% | 1.06x |
| 2,048 | 8,388,608 | 51.200 | 1.2737 | 53.95 | 19.4% | 1.3566 | 50.66 | 18.2% | 1.07x |
| 4,096 | 16,777,216 | 93.405 | 2.5207 | 54.52 | 19.6% | 3.9578 | 34.73 | 12.5% | 1.57x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TOPS | tinyops %peak | torch (ms) | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 10.584 | 0.1522 | 28.23 | 10.2% | 0.2906 | 14.78 | 5.3% | 1.91x |
| 512 | 2,097,152 | 15.352 | 0.4159 | 41.30 | 14.9% | 0.4436 | 38.73 | 13.9% | 1.07x |
| 2,048 | 8,388,608 | 34.423 | 1.2575 | 54.65 | 19.7% | 1.3947 | 49.27 | 17.7% | 1.11x |
| 4,096 | 16,777,216 | 59.851 | 2.5375 | 54.16 | 19.5% | 2.7814 | 49.41 | 17.8% | 1.10x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TOPS | tinyops %peak | torch (ms) | torch TOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 10.584 | 0.1520 | 28.26 | 10.2% | 0.1671 | 25.70 | 9.3% | 1.10x |
| 512 | 2,097,152 | 15.352 | 0.4153 | 41.36 | 14.9% | 0.4286 | 40.08 | 14.4% | 1.03x |
| 2,048 | 8,388,608 | 34.423 | 1.2612 | 54.49 | 19.6% | 1.3648 | 50.35 | 18.1% | 1.08x |
| 4,096 | 16,777,216 | 59.851 | 2.5737 | 53.40 | 19.2% | 3.8250 | 35.93 | 12.9% | 1.49x |
