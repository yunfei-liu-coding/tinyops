# softmax (vocab=151936) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 5
- Bytes moved: logits read + fp32 probabilities write (baseline: torch.softmax)

## float32

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 151,936 | 1.215 | 0.0218 | 55.8 | 0.03 | 0.0508 | 23.9 | 2.33x |
| 8 | 1,215,488 | 9.724 | 0.0414 | 234.8 | 0.15 | 0.0522 | 186.2 | 1.26x |
| 32 | 4,861,952 | 38.896 | 0.0956 | 406.9 | 0.25 | 0.1008 | 385.8 | 1.05x |
| 128 | 19,447,808 | 155.582 | 0.3240 | 480.2 | 0.30 | 0.3795 | 410.0 | 1.17x |

## float16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 151,936 | 0.912 | 0.0196 | 46.6 | 0.04 | 0.0483 | 18.9 | 2.47x |
| 8 | 1,215,488 | 7.293 | 0.0346 | 210.8 | 0.18 | 0.0611 | 119.4 | 1.76x |
| 32 | 4,861,952 | 29.172 | 0.0736 | 396.2 | 0.33 | 0.1381 | 211.3 | 1.88x |
| 128 | 19,447,808 | 116.687 | 0.2404 | 485.3 | 0.40 | 0.5241 | 222.6 | 2.18x |

## bfloat16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 151,936 | 0.912 | 0.0217 | 42.1 | 0.04 | 0.0486 | 18.8 | 2.24x |
| 8 | 1,215,488 | 7.293 | 0.0346 | 210.7 | 0.18 | 0.0612 | 119.1 | 1.77x |
| 32 | 4,861,952 | 29.172 | 0.0735 | 396.8 | 0.33 | 0.1381 | 211.3 | 1.88x |
| 128 | 19,447,808 | 116.687 | 0.2400 | 486.1 | 0.41 | 0.5239 | 222.7 | 2.18x |

## Full logits / sampling pipeline latency (ms)

### float32

| rows | op | tinyops (ms) | baseline (ms) | speedup |
|---:|---|---:|---:|---:|
| 1 | softmax | 0.0218 | 0.0508 | 2.33x |
| 1 | log_softmax | 0.0206 | 0.0442 | 2.14x |
| 1 | top_k | 0.1243 | 0.1239 | 1.00x |
| 1 | top_p_renorm_probs | 0.1615 | 0.1785 | 1.11x |
| 1 | min_p_renorm_prob | 0.0389 | 0.0807 | 2.08x |
| 1 | sampling_from_logits | 0.0239 | 0.1255 | 5.24x |
| 1 | row_logsumexp | 0.0279 | 0.0717 | 2.57x |
| 8 | softmax | 0.0414 | 0.0522 | 1.26x |
| 8 | log_softmax | 0.0386 | 0.0456 | 1.18x |
| 8 | top_k | 0.1119 | 0.1380 | 1.23x |
| 8 | top_p_renorm_probs | 0.1864 | 0.8008 | 4.30x |
| 8 | min_p_renorm_prob | 0.0518 | 0.0951 | 1.84x |
| 8 | sampling_from_logits | 0.0261 | 0.1581 | 6.06x |
| 8 | row_logsumexp | 0.0290 | 0.0930 | 3.20x |
| 32 | softmax | 0.0956 | 0.1008 | 1.05x |
| 32 | log_softmax | 0.0894 | 0.1002 | 1.12x |
| 32 | top_k | 0.2170 | 0.2548 | 1.17x |
| 32 | top_p_renorm_probs | 0.2891 | 1.9876 | 6.88x |
| 32 | min_p_renorm_prob | 0.0999 | 0.2747 | 2.75x |
| 32 | sampling_from_logits | 0.0473 | 0.3445 | 7.28x |
| 32 | row_logsumexp | 0.0540 | 0.2415 | 4.47x |
| 128 | softmax | 0.3240 | 0.3795 | 1.17x |
| 128 | log_softmax | 0.3013 | 0.3797 | 1.26x |
| 128 | top_k | 0.4694 | 0.7078 | 1.51x |
| 128 | top_p_renorm_probs | 0.8278 | 7.6538 | 9.25x |
| 128 | min_p_renorm_prob | 0.3809 | 0.9476 | 2.49x |
| 128 | sampling_from_logits | 0.1159 | 1.1334 | 9.78x |
| 128 | row_logsumexp | 0.1847 | 0.7434 | 4.02x |

### float16

| rows | op | tinyops (ms) | baseline (ms) | speedup |
|---:|---|---:|---:|---:|
| 1 | softmax | 0.0196 | 0.0483 | 2.47x |
| 1 | log_softmax | 0.0193 | 0.0425 | 2.20x |
| 1 | top_k | 0.1060 | 0.1245 | 1.17x |
| 1 | top_p_renorm_probs | 0.1988 | 0.2416 | 1.22x |
| 1 | min_p_renorm_prob | 0.0254 | 0.0741 | 2.92x |
| 1 | sampling_from_logits | 0.0249 | 0.1278 | 5.13x |
| 1 | row_logsumexp | 0.0534 | 0.0799 | 1.49x |
| 8 | softmax | 0.0346 | 0.0611 | 1.76x |
| 8 | log_softmax | 0.0343 | 0.0544 | 1.59x |
| 8 | top_k | 0.1068 | 0.1544 | 1.45x |
| 8 | top_p_renorm_probs | 0.2021 | 0.7949 | 3.93x |
| 8 | min_p_renorm_prob | 0.0261 | 0.1129 | 4.33x |
| 8 | sampling_from_logits | 0.0314 | 0.1587 | 5.05x |
| 8 | row_logsumexp | 0.0539 | 0.1021 | 1.89x |
| 32 | softmax | 0.0736 | 0.1381 | 1.88x |
| 32 | log_softmax | 0.0719 | 0.1372 | 1.91x |
| 32 | top_k | 0.1757 | 0.2929 | 1.67x |
| 32 | top_p_renorm_probs | 0.2437 | 2.0085 | 8.24x |
| 32 | min_p_renorm_prob | 0.0553 | 0.3550 | 6.41x |
| 32 | sampling_from_logits | 0.0352 | 0.3808 | 10.81x |
| 32 | row_logsumexp | 0.0579 | 0.2764 | 4.77x |
| 128 | softmax | 0.2404 | 0.5241 | 2.18x |
| 128 | log_softmax | 0.2359 | 0.5224 | 2.21x |
| 128 | top_k | 0.3256 | 0.8509 | 2.61x |
| 128 | top_p_renorm_probs | 0.4399 | 7.4885 | 17.02x |
| 128 | min_p_renorm_prob | 0.1982 | 1.2388 | 6.25x |
| 128 | sampling_from_logits | 0.0707 | 1.2780 | 18.09x |
| 128 | row_logsumexp | 0.0700 | 0.8905 | 12.71x |

### bfloat16

| rows | op | tinyops (ms) | baseline (ms) | speedup |
|---:|---|---:|---:|---:|
| 1 | softmax | 0.0217 | 0.0486 | 2.24x |
| 1 | log_softmax | 0.0190 | 0.0423 | 2.23x |
| 1 | top_k | 0.1055 | 0.1242 | 1.18x |
| 1 | top_p_renorm_probs | 0.1997 | 0.1757 | 0.88x |
| 1 | min_p_renorm_prob | 0.0275 | 0.1018 | 3.69x |
| 1 | sampling_from_logits | 0.0304 | 0.1274 | 4.19x |
| 1 | row_logsumexp | 0.0535 | 0.1139 | 2.13x |
| 8 | softmax | 0.0346 | 0.0612 | 1.77x |
| 8 | log_softmax | 0.0342 | 0.0545 | 1.60x |
| 8 | top_k | 0.1087 | 0.1476 | 1.36x |
| 8 | top_p_renorm_probs | 0.2030 | 0.8053 | 3.97x |
| 8 | min_p_renorm_prob | 0.0287 | 0.1264 | 4.41x |
| 8 | sampling_from_logits | 0.0263 | 0.1591 | 6.05x |
| 8 | row_logsumexp | 0.0540 | 0.1015 | 1.88x |
| 32 | softmax | 0.0735 | 0.1381 | 1.88x |
| 32 | log_softmax | 0.0718 | 0.1376 | 1.92x |
| 32 | top_k | 0.1772 | 0.2933 | 1.66x |
| 32 | top_p_renorm_probs | 0.2439 | 2.0270 | 8.31x |
| 32 | min_p_renorm_prob | 0.0558 | 0.3554 | 6.37x |
| 32 | sampling_from_logits | 0.0351 | 0.3813 | 10.87x |
| 32 | row_logsumexp | 0.0578 | 0.2761 | 4.78x |
| 128 | softmax | 0.2400 | 0.5239 | 2.18x |
| 128 | log_softmax | 0.2359 | 0.5226 | 2.22x |
| 128 | top_k | 0.3285 | 0.8497 | 2.59x |
| 128 | top_p_renorm_probs | 0.4391 | 7.4818 | 17.04x |
| 128 | min_p_renorm_prob | 0.1956 | 1.2394 | 6.34x |
| 128 | sampling_from_logits | 0.0709 | 1.2784 | 18.04x |
| 128 | row_logsumexp | 0.0702 | 0.8921 | 12.70x |

## Chain speculative sampling latency (B=rows, S=2, vocab=151936)

| dtype | rows | tinyops (ms) |
|---|---:|---:|
| float32 | 1 | 0.1404 |
| float32 | 8 | 0.2021 |
| float32 | 32 | 0.2699 |
| float32 | 128 | 0.9875 |
| float16 | 1 | 0.1462 |
| float16 | 8 | 0.1512 |
| float16 | 32 | 0.2372 |
| float16 | 128 | 0.5853 |
| bfloat16 | 1 | 0.1462 |
| bfloat16 | 8 | 0.1520 |
| bfloat16 | 32 | 0.2374 |
| bfloat16 | 128 | 0.5751 |

