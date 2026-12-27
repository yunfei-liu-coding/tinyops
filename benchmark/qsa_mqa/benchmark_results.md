# qsa_mqa_logits (heads=4, D=128, keys=8192, window=512) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 524288
- Bytes moved: q read + active k window + fp32 logits write (baseline: per-row torch matmul/relu/sum)

## float32

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 FMA (softmax-free SIMT kernel))

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 0.297 | 0.0097 | 30.5 | 0.05 | 0.2% | 0.2711 | 1.1 | 0.00 | 0.0% | 27.87x |
| 4 | 2,048 | 1.188 | 0.0122 | 97.2 | 0.17 | 0.5% | 0.9520 | 1.2 | 0.00 | 0.0% | 77.91x |
| 16 | 8,192 | 4.751 | 0.0374 | 127.0 | 0.22 | 0.6% | 3.4325 | 1.4 | 0.00 | 0.0% | 91.75x |

## float16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 FMA (softmax-free SIMT kernel))

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 0.165 | 0.0099 | 16.7 | 0.05 | 0.2% | 0.2399 | 0.7 | 0.00 | 0.0% | 24.24x |
| 4 | 2,048 | 0.659 | 0.0137 | 48.1 | 0.15 | 0.4% | 0.8965 | 0.7 | 0.00 | 0.0% | 65.33x |
| 16 | 8,192 | 2.638 | 0.0444 | 59.4 | 0.19 | 0.5% | 3.7297 | 0.7 | 0.00 | 0.0% | 83.92x |

## bfloat16

- Compute roof (nominal clock): 34.71 TFLOPS (FP32 FMA (softmax-free SIMT kernel))

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 0.165 | 0.0134 | 12.3 | 0.04 | 0.1% | 0.2520 | 0.7 | 0.00 | 0.0% | 18.79x |
| 4 | 2,048 | 0.659 | 0.0135 | 48.8 | 0.16 | 0.4% | 0.9536 | 0.7 | 0.00 | 0.0% | 70.55x |
| 16 | 8,192 | 2.638 | 0.0442 | 59.6 | 0.19 | 0.5% | 3.6813 | 0.7 | 0.00 | 0.0% | 83.22x |
