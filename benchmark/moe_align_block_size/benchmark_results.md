# moe_align_block_size Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Effective FLOPs per element: 0
- Bytes moved: read int32 topk_ids + fill/scatter sorted_token_ids + fill/set expert_ids (int32)
- Input: `topk_ids (tokens, 8)` int32, `num_experts=64`, `block_size=64`

## int32

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0.017 | 0.0149 | 1.1 | 0.00 | 0.9527 | 0.0 | 64.08x |
| 8 | 64 | 0.017 | 0.0169 | 1.0 | 0.00 | 0.9065 | 0.0 | 53.62x |
| 32 | 256 | 0.020 | 0.0257 | 0.8 | 0.00 | 0.9339 | 0.0 | 36.29x |
| 128 | 1,024 | 0.029 | 0.0192 | 1.5 | 0.00 | 0.9644 | 0.0 | 50.17x |
| 512 | 4,096 | 0.066 | 0.0251 | 2.6 | 0.00 | 1.0216 | 0.1 | 40.72x |
