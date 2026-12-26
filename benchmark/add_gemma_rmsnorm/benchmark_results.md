# Add Gemma RMSNorm / Gemma RMSNorm Quant Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak HBM bandwidth: 912.1 GB/s
- Configuration: hidden = 4096, eps = 1e-06; baseline = unfused tinyops composition (`gemma_rmsnorm` + torch add + `quantize_per_token`)
- Outputs verified against the unfused composition (residual_out exact, normed within dtype tolerance, q exact, scale within 1e-6).

## dtype = float32

| rows | add+norm (ms) fused / unfused | speedup | norm+quant (ms) fused / unfused | speedup | add+norm+quant (ms) fused / unfused | speedup | fused GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0084 / 0.0131 | 1.56x | 0.0084 / 0.0141 | 1.67x | 0.0107 / 0.0212 | 1.99x | 7 |
| 16 | 0.0077 / 0.0169 | 2.18x | 0.0114 / 0.0132 | 1.16x | 0.0100 / 0.0201 | 2.00x | 87 |
| 128 | 0.0136 / 0.0195 | 1.43x | 0.0082 / 0.0139 | 1.70x | 0.0116 / 0.0267 | 2.30x | 587 |
| 1,024 | 0.0861 / 0.1193 | 1.39x | 0.0352 / 0.0909 | 2.58x | 0.0719 / 0.1568 | 2.18x | 759 |
| 4,096 | 0.3298 / 0.4640 | 1.41x | 0.1097 / 0.3540 | 3.23x | 0.2701 / 0.6001 | 2.22x | 808 |

## dtype = float16

| rows | add+norm (ms) fused / unfused | speedup | norm+quant (ms) fused / unfused | speedup | add+norm+quant (ms) fused / unfused | speedup | fused GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0093 / 0.0128 | 1.38x | 0.0081 / 0.0182 | 2.26x | 0.0095 / 0.0202 | 2.14x | 4 |
| 16 | 0.0078 / 0.0134 | 1.72x | 0.0110 / 0.0150 | 1.37x | 0.0095 / 0.0194 | 2.04x | 49 |
| 128 | 0.0075 / 0.0119 | 1.59x | 0.0077 / 0.0134 | 1.75x | 0.0095 / 0.0186 | 1.97x | 389 |
| 1,024 | 0.0453 / 0.0614 | 1.35x | 0.0234 / 0.0522 | 2.24x | 0.0433 / 0.0806 | 1.86x | 679 |
| 4,096 | 0.1677 / 0.2251 | 1.34x | 0.0695 / 0.1769 | 2.55x | 0.1504 / 0.3034 | 2.02x | 781 |

## dtype = bfloat16

| rows | add+norm (ms) fused / unfused | speedup | norm+quant (ms) fused / unfused | speedup | add+norm+quant (ms) fused / unfused | speedup | fused GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0085 / 0.0139 | 1.64x | 0.0074 / 0.0171 | 2.31x | 0.0093 / 0.0202 | 2.17x | 4 |
| 16 | 0.0081 / 0.0118 | 1.46x | 0.0073 / 0.0141 | 1.93x | 0.0100 / 0.0195 | 1.95x | 47 |
| 128 | 0.0082 / 0.0117 | 1.44x | 0.0074 / 0.0130 | 1.76x | 0.0088 / 0.0195 | 2.22x | 419 |
| 1,024 | 0.0453 / 0.0615 | 1.36x | 0.0235 / 0.0452 | 1.92x | 0.0433 / 0.0807 | 1.86x | 678 |
| 4,096 | 0.1676 / 0.2249 | 1.34x | 0.0695 / 0.1766 | 2.54x | 0.1507 / 0.3025 | 2.01x | 780 |
