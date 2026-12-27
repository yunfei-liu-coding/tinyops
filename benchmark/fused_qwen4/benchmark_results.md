# fused_qk_gemma_rmsnorm_rope_gate (nq=16, nkv=4, D=128, rot=64, gate=True) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 6
- Bytes moved: q_gate/k read + q_out/k_out/gate_out write + cos/sin cache reads (baseline: unfused torch norm + M-RoPE + gate split)

## float32

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 163,840 | 2.696 | 0.0120 | 225.0 | 0.08 | 2.1975 | 1.2 | 183.41x |
| 256 | 655,360 | 10.757 | 0.0201 | 535.9 | 0.20 | 2.1822 | 4.9 | 108.73x |
| 1,024 | 2,621,440 | 43.000 | 0.0592 | 725.9 | 0.27 | 2.2487 | 19.1 | 37.96x |

## float16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 163,840 | 1.512 | 0.0124 | 122.0 | 0.08 | 2.4645 | 0.6 | 198.90x |
| 256 | 655,360 | 6.034 | 0.0141 | 427.0 | 0.28 | 2.4948 | 2.4 | 176.55x |
| 1,024 | 2,621,440 | 24.122 | 0.0416 | 580.2 | 0.38 | 2.5611 | 9.4 | 61.60x |

## bfloat16

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 163,840 | 1.512 | 0.0115 | 131.2 | 0.09 | 2.3428 | 0.6 | 203.37x |
| 256 | 655,360 | 6.034 | 0.0142 | 423.9 | 0.28 | 2.4963 | 2.4 | 175.38x |
| 1,024 | 2,621,440 | 24.122 | 0.0417 | 578.8 | 0.38 | 2.5843 | 9.3 | 62.01x |
