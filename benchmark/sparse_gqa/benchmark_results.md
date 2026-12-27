# sparse_gqa_decode (Hq=16, Hkv=2, D=128, topk=64, 8 requests x 512 tokens) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 524288
- Bytes moved: q read + out write + gathered K/V rows (baseline: torch gather + repeat_interleave + einsum)

## float32

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 FMA (sparse decode SIMT kernel))

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 512 | 1.180 | 0.1204 | 9.8 | 0.03 | 0.1% | 0.5487 | 2.1 | 0.01 | 0.0% | 4.56x |
| 32 | 2,048 | 4.719 | 0.1055 | 44.7 | 0.16 | 0.5% | 0.4720 | 10.0 | 0.04 | 0.1% | 4.47x |
| 128 | 8,192 | 18.874 | 0.1463 | 129.0 | 0.46 | 1.3% | 1.0556 | 17.9 | 0.06 | 0.2% | 7.22x |

## float16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 FMA (sparse decode SIMT kernel))

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 512 | 0.590 | 0.1096 | 5.4 | 0.04 | 0.1% | 0.4218 | 1.4 | 0.01 | 0.0% | 3.85x |
| 32 | 2,048 | 2.359 | 0.1249 | 18.9 | 0.13 | 0.4% | 0.5750 | 4.1 | 0.03 | 0.1% | 4.60x |
| 128 | 8,192 | 9.437 | 0.1399 | 67.4 | 0.48 | 1.4% | 1.2488 | 7.6 | 0.05 | 0.2% | 8.92x |

## bfloat16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 FMA (sparse decode SIMT kernel))

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 512 | 0.590 | 0.1147 | 5.1 | 0.04 | 0.1% | 0.4271 | 1.4 | 0.01 | 0.0% | 3.72x |
| 32 | 2,048 | 2.359 | 0.1165 | 20.3 | 0.14 | 0.4% | 0.5575 | 4.2 | 0.03 | 0.1% | 4.79x |
| 128 | 8,192 | 9.437 | 0.1081 | 87.3 | 0.62 | 1.8% | 1.0062 | 9.4 | 0.07 | 0.2% | 9.31x |
