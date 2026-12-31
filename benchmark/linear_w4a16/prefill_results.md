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
| 128 | 524,288 | 11.878 | 0.1276 | 33.66 | 48.5% | 0.1546 | 27.78 | 40.0% | 1.21x |
| 512 | 2,097,152 | 21.316 | 0.3785 | 45.39 | 65.4% | 0.4020 | 42.73 | 61.6% | 1.06x |
| 2,048 | 8,388,608 | 59.064 | 1.3699 | 50.16 | 72.3% | 1.1958 | 57.47 | 82.8% | 0.87x |
| 4,096 | 16,777,216 | 109.396 | 2.3278 | 59.04 | 85.0% | 2.1987 | 62.51 | 90.0% | 0.94x |

## out_dtype = float16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TFLOPS | tinyops %peak | torch (ms) | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 10.830 | 0.1085 | 39.57 | 57.0% | 0.1430 | 30.05 | 43.3% | 1.32x |
| 512 | 2,097,152 | 17.121 | 0.3260 | 52.69 | 75.9% | 0.3504 | 49.03 | 70.6% | 1.07x |
| 2,048 | 8,388,608 | 42.287 | 1.1975 | 57.39 | 82.7% | 1.0617 | 64.73 | 93.2% | 0.89x |
| 4,096 | 16,777,216 | 75.842 | 2.2641 | 60.70 | 87.4% | 2.1230 | 64.74 | 93.2% | 0.94x |

## out_dtype = bfloat16

| M | numel | bytes (MB) | tinyops (ms) | tinyops TFLOPS | tinyops %peak | torch (ms) | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 524,288 | 10.830 | 0.1100 | 39.05 | 56.3% | 0.1335 | 32.16 | 46.3% | 1.21x |
| 512 | 2,097,152 | 17.121 | 0.3285 | 52.30 | 75.3% | 0.3346 | 51.34 | 73.9% | 1.02x |
| 2,048 | 8,388,608 | 42.287 | 1.2104 | 56.78 | 81.8% | 0.9994 | 68.76 | 99.0% | 0.83x |
| 4,096 | 16,777,216 | 75.842 | 2.2686 | 60.58 | 87.3% | 2.0421 | 67.30 | 96.9% | 0.90x |
