# Linear W4A16 Prefill Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak HBM bandwidth: 912.1 GB/s
- Theoretical peak FP16/BF16 Tensor Core throughput (nominal clock): 69.43 TFLOPS
- Configuration: `N = K = 4096`, AWQ group_size = 128, bfloat16 activation, fp32 bias
- Torch baseline: `tinyops.awq_dequantize` (AWQ int4 -> bfloat16) + `F.linear` per call
- Effective FLOPs: `2 * M * N * K`

## out_dtype = float32

| M | numel | bytes (MB) | tinyops (ms) | tinyops TFLOPS | tinyops %peak | torch (ms) | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 11.878 | 0.1505 | 28.53 | 41.1% | 0.1548 | 27.74 | 40.0% | 1.03x |
| 512 | 2,097,152 | 21.316 | 0.4403 | 39.02 | 56.2% | 0.4020 | 42.73 | 61.6% | 0.91x |
| 2,048 | 8,388,608 | 59.064 | 1.5688 | 43.80 | 63.1% | 1.1921 | 57.64 | 83.0% | 0.76x |
| 4,096 | 16,777,216 | 109.396 | 3.1257 | 43.97 | 63.3% | 2.1996 | 62.48 | 90.0% | 0.70x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TFLOPS | tinyops %peak | torch (ms) | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 10.830 | 0.1305 | 32.92 | 47.4% | 0.1434 | 29.96 | 43.2% | 1.10x |
| 512 | 2,097,152 | 17.121 | 0.3813 | 45.05 | 64.9% | 0.3510 | 48.94 | 70.5% | 0.92x |
| 2,048 | 8,388,608 | 42.287 | 1.4418 | 47.66 | 68.7% | 1.1127 | 61.76 | 89.0% | 0.77x |
| 4,096 | 16,777,216 | 75.842 | 2.9989 | 45.83 | 66.0% | 2.1711 | 63.30 | 91.2% | 0.72x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TFLOPS | tinyops %peak | torch (ms) | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 10.830 | 0.1305 | 32.92 | 47.4% | 0.1337 | 32.12 | 46.3% | 1.03x |
| 512 | 2,097,152 | 17.121 | 0.3809 | 45.10 | 65.0% | 0.3355 | 51.21 | 73.8% | 0.88x |
| 2,048 | 8,388,608 | 42.287 | 1.4131 | 48.63 | 70.0% | 1.0727 | 64.06 | 92.3% | 0.76x |
| 4,096 | 16,777,216 | 75.842 | 2.9981 | 45.84 | 66.0% | 2.0896 | 65.77 | 94.7% | 0.70x |
