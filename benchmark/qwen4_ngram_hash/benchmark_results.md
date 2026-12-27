# qwen4_ngram_hash Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Effective FLOPs per element: 0 (integer hash: 3 int64 multiplies + xor + 64-bit remainder per id)
- Bytes moved: read contexts (tokens x 3 int64) + write ids (tokens x 16 int64) + 35 int64 params
- Input: `contexts (tokens, 3)` int64, `ngram_vocab_size_base=20,000,000`, `eos_token_id=151645`

## int64

| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 0.000 | 0.0080 | 0.1 | 0.00 | 0.4046 | 0.0 | 50.64x |
| 8 | 128 | 0.001 | 0.0059 | 0.3 | 0.00 | 0.4066 | 0.0 | 68.41x |
| 32 | 512 | 0.005 | 0.0065 | 0.8 | 0.00 | 0.4084 | 0.0 | 63.00x |
| 128 | 2,048 | 0.020 | 0.0067 | 2.9 | 0.00 | 0.4112 | 0.0 | 60.97x |
| 512 | 8,192 | 0.078 | 0.0113 | 6.9 | 0.00 | 0.4072 | 0.2 | 36.14x |
| 2,048 | 32,768 | 0.312 | 0.0073 | 42.5 | 0.00 | 0.4108 | 0.8 | 56.09x |
| 8,192 | 131,072 | 1.245 | 0.0105 | 118.6 | 0.00 | 0.3964 | 3.1 | 37.76x |
| 32,768 | 524,288 | 4.981 | 0.0150 | 333.1 | 0.00 | 0.4203 | 11.9 | 28.10x |
| 131,072 | 2,097,152 | 19.923 | 0.0414 | 481.1 | 0.00 | 0.5129 | 38.8 | 12.39x |
| 262,144 | 4,194,304 | 39.846 | 0.0744 | 535.7 | 0.00 | 0.8492 | 46.9 | 11.42x |
