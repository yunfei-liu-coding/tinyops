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
| 128 | 524,288 | 11.878 | 0.1272 | 33.77 | 48.6% | 0.1548 | 27.74 | 40.0% | 1.22x |
| 512 | 2,097,152 | 21.316 | 0.3783 | 45.42 | 65.4% | 0.4018 | 42.76 | 61.6% | 1.06x |
| 2,048 | 8,388,608 | 59.064 | 1.2941 | 53.10 | 76.5% | 1.1923 | 57.63 | 83.0% | 0.92x |
| 4,096 | 16,777,216 | 109.396 | 2.3507 | 58.47 | 84.2% | 2.1987 | 62.51 | 90.0% | 0.94x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TFLOPS | tinyops %peak | torch (ms) | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 10.830 | 0.1090 | 39.42 | 56.8% | 0.1427 | 30.09 | 43.3% | 1.31x |
| 512 | 2,097,152 | 17.121 | 0.3254 | 52.79 | 76.0% | 0.3502 | 49.06 | 70.7% | 1.08x |
| 2,048 | 8,388,608 | 42.287 | 1.1198 | 61.37 | 88.4% | 1.0686 | 64.31 | 92.6% | 0.95x |
| 4,096 | 16,777,216 | 75.842 | 2.1367 | 64.32 | 92.6% | 2.1219 | 64.77 | 93.3% | 0.99x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TFLOPS | tinyops %peak | torch (ms) | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 10.830 | 0.1096 | 39.20 | 56.5% | 0.1327 | 32.36 | 46.6% | 1.21x |
| 512 | 2,097,152 | 17.121 | 0.3273 | 52.49 | 75.6% | 0.3379 | 50.84 | 73.2% | 1.03x |
| 2,048 | 8,388,608 | 42.287 | 1.1237 | 61.15 | 88.1% | 1.0056 | 68.34 | 98.4% | 0.89x |
| 4,096 | 16,777,216 | 75.842 | 2.1434 | 64.12 | 92.4% | 2.0294 | 67.73 | 97.5% | 0.95x |
