# softmax (vocab=151936) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 5
- Bytes moved: logits read + fp32 probabilities write (baseline: torch.softmax)

## float32

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 151,936 | 1.215 | 0.0217 | 56.0 | 0.03 | 0.0511 | 23.8 | 2.35x |
| 8 | 1,215,488 | 9.724 | 0.0411 | 236.7 | 0.15 | 0.0518 | 187.6 | 1.26x |
| 32 | 4,861,952 | 38.896 | 0.0954 | 407.6 | 0.25 | 0.1010 | 385.0 | 1.06x |
| 128 | 19,447,808 | 155.582 | 0.3248 | 479.0 | 0.30 | 0.3791 | 410.4 | 1.17x |

## float16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 151,936 | 0.912 | 0.0201 | 45.2 | 0.04 | 0.0488 | 18.7 | 2.42x |
| 8 | 1,215,488 | 7.293 | 0.0352 | 207.2 | 0.17 | 0.0616 | 118.4 | 1.75x |
| 32 | 4,861,952 | 29.172 | 0.0736 | 396.5 | 0.33 | 0.1382 | 211.1 | 1.88x |
| 128 | 19,447,808 | 116.687 | 0.2406 | 484.9 | 0.40 | 0.5241 | 222.6 | 2.18x |

## bfloat16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 151,936 | 0.912 | 0.0203 | 44.9 | 0.04 | 0.0488 | 18.7 | 2.41x |
| 8 | 1,215,488 | 7.293 | 0.0346 | 210.7 | 0.18 | 0.0614 | 118.7 | 1.77x |
| 32 | 4,861,952 | 29.172 | 0.0741 | 393.5 | 0.33 | 0.1380 | 211.3 | 1.86x |
| 128 | 19,447,808 | 116.687 | 0.2413 | 483.7 | 0.40 | 0.5237 | 222.8 | 2.17x |

## Full logits / sampling pipeline latency (ms)

### float32

| rows | op | tinyops (ms) | baseline (ms) | speedup |
|---:|---|---:|---:|---:|
| 1 | softmax | 0.0217 | 0.0511 | 2.35x |
| 1 | log_softmax | 0.0289 | 0.0444 | 1.54x |
| 1 | top_k | 0.5261 | 0.1324 | 0.25x |
| 1 | top_p_renorm_probs | 1.0430 | 0.1760 | 0.17x |
| 1 | min_p_renorm_prob | 0.0781 | 0.0677 | 0.87x |
| 1 | sampling_from_logits | 0.1394 | 0.1275 | 0.92x |
| 1 | row_logsumexp | 0.0449 | 0.0731 | 1.63x |
| 8 | softmax | 0.0411 | 0.0518 | 1.26x |
| 8 | log_softmax | 0.0384 | 0.0455 | 1.18x |
| 8 | top_k | 0.5531 | 0.1422 | 0.26x |
| 8 | top_p_renorm_probs | 1.1488 | 0.8034 | 0.70x |
| 8 | min_p_renorm_prob | 0.1458 | 0.0947 | 0.65x |
| 8 | sampling_from_logits | 0.1430 | 0.1566 | 1.09x |
| 8 | row_logsumexp | 0.0461 | 0.0925 | 2.01x |
| 32 | softmax | 0.0954 | 0.1010 | 1.06x |
| 32 | log_softmax | 0.0895 | 0.1002 | 1.12x |
| 32 | top_k | 1.0050 | 0.2571 | 0.26x |
| 32 | top_p_renorm_probs | 2.1386 | 1.9875 | 0.93x |
| 32 | min_p_renorm_prob | 0.1847 | 0.2742 | 1.48x |
| 32 | sampling_from_logits | 0.2809 | 0.3453 | 1.23x |
| 32 | row_logsumexp | 0.0887 | 0.2400 | 2.70x |
| 128 | softmax | 0.3248 | 0.3791 | 1.17x |
| 128 | log_softmax | 0.3017 | 0.3789 | 1.26x |
| 128 | top_k | 1.0551 | 0.7064 | 0.67x |
| 128 | top_p_renorm_probs | 5.2480 | 7.6556 | 1.46x |
| 128 | min_p_renorm_prob | 0.3879 | 0.9464 | 2.44x |
| 128 | sampling_from_logits | 0.6347 | 1.1340 | 1.79x |
| 128 | row_logsumexp | 0.1894 | 0.7447 | 3.93x |

### float16

| rows | op | tinyops (ms) | baseline (ms) | speedup |
|---:|---|---:|---:|---:|
| 1 | softmax | 0.0201 | 0.0488 | 2.42x |
| 1 | log_softmax | 0.0270 | 0.0429 | 1.59x |
| 1 | top_k | 0.5433 | 0.1251 | 0.23x |
| 1 | top_p_renorm_probs | 3.1144 | 0.1809 | 0.06x |
| 1 | min_p_renorm_prob | 0.2751 | 0.0907 | 0.33x |
| 1 | sampling_from_logits | 0.2046 | 0.1248 | 0.61x |
| 1 | row_logsumexp | 0.1343 | 0.0789 | 0.59x |
| 8 | softmax | 0.0352 | 0.0616 | 1.75x |
| 8 | log_softmax | 0.0343 | 0.0547 | 1.59x |
| 8 | top_k | 0.5625 | 0.1502 | 0.27x |
| 8 | top_p_renorm_probs | 3.2309 | 0.7933 | 0.25x |
| 8 | min_p_renorm_prob | 0.2875 | 0.1147 | 0.40x |
| 8 | sampling_from_logits | 0.2105 | 0.1964 | 0.93x |
| 8 | row_logsumexp | 0.1392 | 0.1019 | 0.73x |
| 32 | softmax | 0.0736 | 0.1382 | 1.88x |
| 32 | log_softmax | 0.0718 | 0.1375 | 1.91x |
| 32 | top_k | 1.0092 | 0.2947 | 0.29x |
| 32 | top_p_renorm_probs | 6.1287 | 2.0108 | 0.33x |
| 32 | min_p_renorm_prob | 0.5650 | 0.3549 | 0.63x |
| 32 | sampling_from_logits | 0.3249 | 0.3815 | 1.17x |
| 32 | row_logsumexp | 0.2278 | 0.2767 | 1.21x |
| 128 | softmax | 0.2406 | 0.5241 | 2.18x |
| 128 | log_softmax | 0.2365 | 0.5229 | 2.21x |
| 128 | top_k | 1.0418 | 0.8483 | 0.81x |
| 128 | top_p_renorm_probs | 7.1354 | 7.4936 | 1.05x |
| 128 | min_p_renorm_prob | 0.5958 | 1.2397 | 2.08x |
| 128 | sampling_from_logits | 0.4960 | 1.2802 | 2.58x |
| 128 | row_logsumexp | 0.2372 | 0.8923 | 3.76x |

### bfloat16

| rows | op | tinyops (ms) | baseline (ms) | speedup |
|---:|---|---:|---:|---:|
| 1 | softmax | 0.0203 | 0.0488 | 2.41x |
| 1 | log_softmax | 0.0190 | 0.0429 | 2.26x |
| 1 | top_k | 0.5426 | 0.1253 | 0.23x |
| 1 | top_p_renorm_probs | 3.0167 | 0.1763 | 0.06x |
| 1 | min_p_renorm_prob | 0.2742 | 0.0785 | 0.29x |
| 1 | sampling_from_logits | 0.2043 | 0.1246 | 0.61x |
| 1 | row_logsumexp | 0.1339 | 0.0814 | 0.61x |
| 8 | softmax | 0.0346 | 0.0614 | 1.77x |
| 8 | log_softmax | 0.0345 | 0.0547 | 1.59x |
| 8 | top_k | 0.5636 | 0.1481 | 0.26x |
| 8 | top_p_renorm_probs | 3.2200 | 0.8070 | 0.25x |
| 8 | min_p_renorm_prob | 0.2866 | 0.1147 | 0.40x |
| 8 | sampling_from_logits | 0.2104 | 0.1616 | 0.77x |
| 8 | row_logsumexp | 0.1388 | 0.1033 | 0.74x |
| 32 | softmax | 0.0741 | 0.1380 | 1.86x |
| 32 | log_softmax | 0.0720 | 0.1376 | 1.91x |
| 32 | top_k | 1.0107 | 0.2956 | 0.29x |
| 32 | top_p_renorm_probs | 6.1168 | 2.0289 | 0.33x |
| 32 | min_p_renorm_prob | 0.5641 | 0.3541 | 0.63x |
| 32 | sampling_from_logits | 0.3250 | 0.3813 | 1.17x |
| 32 | row_logsumexp | 0.2275 | 0.2771 | 1.22x |
| 128 | softmax | 0.2413 | 0.5237 | 2.17x |
| 128 | log_softmax | 0.2361 | 0.5229 | 2.21x |
| 128 | top_k | 1.0437 | 0.8489 | 0.81x |
| 128 | top_p_renorm_probs | 7.1021 | 7.4869 | 1.05x |
| 128 | min_p_renorm_prob | 0.5929 | 1.2384 | 2.09x |
| 128 | sampling_from_logits | 0.4944 | 1.2790 | 2.59x |
| 128 | row_logsumexp | 0.2357 | 0.8915 | 3.78x |

## Chain speculative sampling latency (B=rows, S=2, vocab=151936)

| dtype | rows | tinyops (ms) |
|---|---:|---:|
| float32 | 1 | 0.1394 |
| float32 | 8 | 0.2018 |
| float32 | 32 | 0.2708 |
| float32 | 128 | 0.9845 |
| float16 | 1 | 0.1473 |
| float16 | 8 | 0.1524 |
| float16 | 32 | 0.2384 |
| float16 | 128 | 0.5870 |
| bfloat16 | 1 | 0.1474 |
| bfloat16 | 8 | 0.1532 |
| bfloat16 | 32 | 0.2390 |
| bfloat16 | 128 | 0.5749 |

