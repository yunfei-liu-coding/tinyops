# Paged KV Write Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak HBM bandwidth: 912.1 GB/s
- Configuration: 8 layers, Hk = 2, head_dim = 128, block_size = 16
- Baseline: per-layer torch advanced-indexing scatter (K and V separately, 2 kernels per layer)
- `per-layer`: the fused op launched once per layer (8 launches); `fused`: all layers in one launch

## dtype = float32

| tokens | bytes (MB) | fused (ms) | fused GB/s | per-layer (ms) | torch scatter (ms) | speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.016 | 0.0093 | 1.8 | 0.0588 | 0.4156 | 44.56x |
| 4 | 0.066 | 0.0099 | 6.6 | 0.0566 | 0.4003 | 40.41x |
| 16 | 0.262 | 0.0097 | 27.2 | 0.0501 | 0.4051 | 41.97x |
| 64 | 1.049 | 0.0088 | 118.5 | 0.0552 | 0.3839 | 43.39x |
| 256 | 4.194 | 0.0148 | 284.2 | 0.0560 | 0.3662 | 24.82x |
| 1,024 | 16.777 | 0.0474 | 354.2 | 0.0796 | 0.3653 | 7.71x |

## dtype = float16

| tokens | bytes (MB) | fused (ms) | fused GB/s | per-layer (ms) | torch scatter (ms) | speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.008 | 0.0113 | 0.7 | 0.0597 | 0.4519 | 39.89x |
| 4 | 0.033 | 0.0103 | 3.2 | 0.0634 | 0.4110 | 39.73x |
| 16 | 0.131 | 0.0091 | 14.4 | 0.0575 | 0.4247 | 46.72x |
| 64 | 0.524 | 0.0118 | 44.6 | 0.0640 | 0.4575 | 38.91x |
| 256 | 2.097 | 0.0088 | 239.6 | 0.0512 | 0.3853 | 44.02x |
| 1,024 | 8.389 | 0.0452 | 185.6 | 0.1281 | 0.4009 | 8.87x |

## dtype = bfloat16

| tokens | bytes (MB) | fused (ms) | fused GB/s | per-layer (ms) | torch scatter (ms) | speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.008 | 0.0105 | 0.8 | 0.0632 | 0.4638 | 44.02x |
| 4 | 0.033 | 0.0096 | 3.4 | 0.0585 | 0.4145 | 43.39x |
| 16 | 0.131 | 0.0121 | 10.9 | 0.0628 | 0.4417 | 36.60x |
| 64 | 0.524 | 0.0086 | 61.3 | 0.0523 | 0.4332 | 50.66x |
| 256 | 2.097 | 0.0147 | 142.8 | 0.0522 | 0.3969 | 27.03x |
| 1,024 | 8.389 | 0.0273 | 306.9 | 0.0655 | 0.3491 | 12.77x |
