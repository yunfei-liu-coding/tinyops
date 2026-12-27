# moe_permute_quant Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Shape: `hidden=2560`, `experts=64`, `topk=8`, `block_m=64`, tokens in `[1, 8, 32, 128, 512]`
- Fused bytes: padded rows * (read hidden row + write int8 q + write fp32 scale)
- Baseline: `moe_permute` + `quantize_per_token` / `quantize_per_token_group_int8` (materializes the permuted tensor)

## per-token (group_size=0)


### float32

| tokens | padded rows | tinyops (ms) | unfused (ms) | speedup | tinyops GB/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.0211 | 0.1203 | 5.71x | 2489.8 |
| 8 | 4,096 | 0.0208 | 0.1217 | 5.85x | 2523.0 |
| 32 | 4,288 | 0.0212 | 0.1297 | 6.11x | 2586.4 |
| 128 | 5,056 | 0.0257 | 0.1575 | 6.12x | 2516.7 |
| 512 | 8,128 | 0.0569 | 0.2852 | 5.01x | 1828.2 |

### float16

| tokens | padded rows | tinyops (ms) | unfused (ms) | speedup | tinyops GB/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.0199 | 0.0717 | 3.60x | 1579.4 |
| 8 | 4,096 | 0.0197 | 0.0718 | 3.64x | 1596.7 |
| 32 | 4,288 | 0.0215 | 0.0755 | 3.52x | 1534.4 |
| 128 | 5,056 | 0.0258 | 0.0893 | 3.46x | 1504.4 |
| 512 | 8,128 | 0.0500 | 0.1497 | 2.99x | 1248.3 |

### bfloat16

| tokens | padded rows | tinyops (ms) | unfused (ms) | speedup | tinyops GB/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.0198 | 0.0718 | 3.62x | 1586.8 |
| 8 | 4,096 | 0.0197 | 0.0718 | 3.65x | 1597.5 |
| 32 | 4,288 | 0.0216 | 0.0755 | 3.49x | 1523.5 |
| 128 | 5,056 | 0.0258 | 0.0892 | 3.45x | 1503.2 |
| 512 | 8,128 | 0.0502 | 0.1494 | 2.97x | 1244.0 |

## per-token-group (group_size=128)


### float32

| tokens | padded rows | tinyops (ms) | unfused (ms) | speedup | tinyops GB/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.0209 | 0.1204 | 5.77x | 2526.7 |
| 8 | 4,096 | 0.0261 | 0.1216 | 4.66x | 2023.6 |
| 32 | 4,288 | 0.0228 | 0.1303 | 5.71x | 2420.8 |
| 128 | 5,056 | 0.0301 | 0.1553 | 5.15x | 2160.9 |
| 512 | 8,128 | 0.0640 | 0.2682 | 4.19x | 1636.8 |

### float16

| tokens | padded rows | tinyops (ms) | unfused (ms) | speedup | tinyops GB/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.0261 | 0.0721 | 2.77x | 1220.1 |
| 8 | 4,096 | 0.0207 | 0.0724 | 3.49x | 1532.1 |
| 32 | 4,288 | 0.0274 | 0.0760 | 2.77x | 1213.0 |
| 128 | 5,056 | 0.0298 | 0.0905 | 3.04x | 1317.1 |
| 512 | 8,128 | 0.0617 | 0.1518 | 2.46x | 1021.8 |

### bfloat16

| tokens | padded rows | tinyops (ms) | unfused (ms) | speedup | tinyops GB/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 0.0262 | 0.0728 | 2.78x | 1211.6 |
| 8 | 4,096 | 0.0259 | 0.0728 | 2.81x | 1226.4 |
| 32 | 4,288 | 0.0232 | 0.0763 | 3.29x | 1436.6 |
| 128 | 5,056 | 0.0299 | 0.0909 | 3.04x | 1310.8 |
| 512 | 8,128 | 0.0622 | 0.1521 | 2.45x | 1013.9 |
