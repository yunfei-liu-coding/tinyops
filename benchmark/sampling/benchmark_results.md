# softmax (vocab=151936) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 5
- Bytes moved: logits read + fp32 probabilities write (baseline: torch.softmax)

## float32

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 151,936 | 1.215 | 0.0220 | 55.3 | 0.03 | 0.0511 | 23.8 | 2.32x |
| 8 | 1,215,488 | 9.724 | 0.0424 | 229.6 | 0.14 | 0.0521 | 186.6 | 1.23x |
| 32 | 4,861,952 | 38.896 | 0.0952 | 408.4 | 0.26 | 0.1008 | 385.8 | 1.06x |
| 128 | 19,447,808 | 155.582 | 0.3248 | 479.0 | 0.30 | 0.3799 | 409.5 | 1.17x |

## float16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 151,936 | 0.912 | 0.0197 | 46.2 | 0.04 | 0.0490 | 18.6 | 2.48x |
| 8 | 1,215,488 | 7.293 | 0.0348 | 209.3 | 0.17 | 0.0617 | 118.3 | 1.77x |
| 32 | 4,861,952 | 29.172 | 0.0741 | 393.8 | 0.33 | 0.1380 | 211.3 | 1.86x |
| 128 | 19,447,808 | 116.687 | 0.2413 | 483.7 | 0.40 | 0.5235 | 222.9 | 2.17x |

## bfloat16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 151,936 | 0.912 | 0.0246 | 37.0 | 0.03 | 0.0490 | 18.6 | 1.99x |
| 8 | 1,215,488 | 7.293 | 0.0351 | 208.1 | 0.17 | 0.0616 | 118.4 | 1.76x |
| 32 | 4,861,952 | 29.172 | 0.0749 | 389.7 | 0.32 | 0.1383 | 210.9 | 1.85x |
| 128 | 19,447,808 | 116.687 | 0.2413 | 483.7 | 0.40 | 0.5239 | 222.7 | 2.17x |

## Full logits / sampling pipeline latency (ms)

### float32

| rows | op | tinyops (ms) | baseline (ms) | speedup |
|---:|---|---:|---:|---:|
| 1 | softmax | 0.0220 | 0.0511 | 2.32x |
| 1 | log_softmax | 0.0213 | 0.0444 | 2.09x |
| 1 | top_k | 0.1120 | 0.1237 | 1.10x |
| 1 | top_p_renorm_probs | 0.1619 | 0.1782 | 1.10x |
| 1 | min_p_renorm_prob | 0.0390 | 0.0641 | 1.64x |
| 1 | sampling_from_logits | 0.1412 | 0.1287 | 0.91x |
| 1 | row_logsumexp | 0.0283 | 0.0739 | 2.61x |
| 8 | softmax | 0.0424 | 0.0521 | 1.23x |
| 8 | log_softmax | 0.0393 | 0.0456 | 1.16x |
| 8 | top_k | 0.1135 | 0.1391 | 1.23x |
| 8 | top_p_renorm_probs | 0.1856 | 0.8008 | 4.32x |
| 8 | min_p_renorm_prob | 0.0517 | 0.0942 | 1.82x |
| 8 | sampling_from_logits | 0.1431 | 0.1574 | 1.10x |
| 8 | row_logsumexp | 0.0289 | 0.0933 | 3.22x |
| 32 | softmax | 0.0952 | 0.1008 | 1.06x |
| 32 | log_softmax | 0.0893 | 0.1002 | 1.12x |
| 32 | top_k | 0.2190 | 0.2550 | 1.16x |
| 32 | top_p_renorm_probs | 0.2890 | 1.9900 | 6.89x |
| 32 | min_p_renorm_prob | 0.1000 | 0.2748 | 2.75x |
| 32 | sampling_from_logits | 0.2814 | 0.3459 | 1.23x |
| 32 | row_logsumexp | 0.0540 | 0.2403 | 4.45x |
| 128 | softmax | 0.3248 | 0.3799 | 1.17x |
| 128 | log_softmax | 0.3017 | 0.3791 | 1.26x |
| 128 | top_k | 0.4712 | 0.7068 | 1.50x |
| 128 | top_p_renorm_probs | 0.8282 | 7.6528 | 9.24x |
| 128 | min_p_renorm_prob | 0.3815 | 0.9476 | 2.48x |
| 128 | sampling_from_logits | 0.6361 | 1.1342 | 1.78x |
| 128 | row_logsumexp | 0.1849 | 0.7438 | 4.02x |

### float16

| rows | op | tinyops (ms) | baseline (ms) | speedup |
|---:|---|---:|---:|---:|
| 1 | softmax | 0.0197 | 0.0490 | 2.48x |
| 1 | log_softmax | 0.0194 | 0.0429 | 2.21x |
| 1 | top_k | 0.1071 | 0.1261 | 1.18x |
| 1 | top_p_renorm_probs | 0.2015 | 0.1817 | 0.90x |
| 1 | min_p_renorm_prob | 0.0254 | 0.0750 | 2.95x |
| 1 | sampling_from_logits | 0.2062 | 0.1299 | 0.63x |
| 1 | row_logsumexp | 0.0543 | 0.0804 | 1.48x |
| 8 | softmax | 0.0348 | 0.0617 | 1.77x |
| 8 | log_softmax | 0.0346 | 0.0550 | 1.59x |
| 8 | top_k | 0.1084 | 0.1490 | 1.37x |
| 8 | top_p_renorm_probs | 0.2046 | 0.7994 | 3.91x |
| 8 | min_p_renorm_prob | 0.0263 | 0.1133 | 4.30x |
| 8 | sampling_from_logits | 0.2119 | 0.1603 | 0.76x |
| 8 | row_logsumexp | 0.0545 | 0.1015 | 1.86x |
| 32 | softmax | 0.0741 | 0.1380 | 1.86x |
| 32 | log_softmax | 0.0722 | 0.1375 | 1.90x |
| 32 | top_k | 0.1762 | 0.2941 | 1.67x |
| 32 | top_p_renorm_probs | 0.2464 | 2.0133 | 8.17x |
| 32 | min_p_renorm_prob | 0.0556 | 0.3557 | 6.40x |
| 32 | sampling_from_logits | 0.3262 | 0.3818 | 1.17x |
| 32 | row_logsumexp | 0.0585 | 0.2773 | 4.74x |
| 128 | softmax | 0.2413 | 0.5235 | 2.17x |
| 128 | log_softmax | 0.2367 | 0.5233 | 2.21x |
| 128 | top_k | 0.3283 | 0.8526 | 2.60x |
| 128 | top_p_renorm_probs | 0.4409 | 7.4955 | 17.00x |
| 128 | min_p_renorm_prob | 0.1980 | 1.2382 | 6.25x |
| 128 | sampling_from_logits | 0.4979 | 1.2800 | 2.57x |
| 128 | row_logsumexp | 0.0707 | 0.8911 | 12.61x |

### bfloat16

| rows | op | tinyops (ms) | baseline (ms) | speedup |
|---:|---|---:|---:|---:|
| 1 | softmax | 0.0246 | 0.0490 | 1.99x |
| 1 | log_softmax | 0.0195 | 0.0431 | 2.21x |
| 1 | top_k | 0.1079 | 0.1272 | 1.18x |
| 1 | top_p_renorm_probs | 0.2025 | 0.1781 | 0.88x |
| 1 | min_p_renorm_prob | 0.0279 | 0.0751 | 2.69x |
| 1 | sampling_from_logits | 0.2059 | 0.1277 | 0.62x |
| 1 | row_logsumexp | 0.0544 | 0.0785 | 1.44x |
| 8 | softmax | 0.0351 | 0.0616 | 1.76x |
| 8 | log_softmax | 0.0345 | 0.0550 | 1.59x |
| 8 | top_k | 0.1106 | 0.1494 | 1.35x |
| 8 | top_p_renorm_probs | 0.2054 | 0.8128 | 3.96x |
| 8 | min_p_renorm_prob | 0.0289 | 0.1134 | 3.92x |
| 8 | sampling_from_logits | 0.2117 | 0.1608 | 0.76x |
| 8 | row_logsumexp | 0.0547 | 0.1018 | 1.86x |
| 32 | softmax | 0.0749 | 0.1383 | 1.85x |
| 32 | log_softmax | 0.0722 | 0.1376 | 1.91x |
| 32 | top_k | 0.1791 | 0.2941 | 1.64x |
| 32 | top_p_renorm_probs | 0.2463 | 2.0318 | 8.25x |
| 32 | min_p_renorm_prob | 0.0560 | 0.3555 | 6.35x |
| 32 | sampling_from_logits | 0.3263 | 0.3814 | 1.17x |
| 32 | row_logsumexp | 0.0585 | 0.2769 | 4.73x |
| 128 | softmax | 0.2413 | 0.5239 | 2.17x |
| 128 | log_softmax | 0.2365 | 0.5226 | 2.21x |
| 128 | top_k | 0.3310 | 0.8577 | 2.59x |
| 128 | top_p_renorm_probs | 0.4409 | 7.4899 | 16.99x |
| 128 | min_p_renorm_prob | 0.1954 | 1.2394 | 6.34x |
| 128 | sampling_from_logits | 0.4979 | 1.2788 | 2.57x |
| 128 | row_logsumexp | 0.0711 | 0.8921 | 12.55x |

## Chain speculative sampling latency (B=rows, S=2, vocab=151936)

| dtype | rows | tinyops (ms) |
|---|---:|---:|
| float32 | 1 | 0.1410 |
| float32 | 8 | 0.2017 |
| float32 | 32 | 0.2711 |
| float32 | 128 | 0.9855 |
| float16 | 1 | 0.1482 |
| float16 | 8 | 0.1533 |
| float16 | 32 | 0.2395 |
| float16 | 128 | 0.5874 |
| bfloat16 | 1 | 0.1484 |
| bfloat16 | 8 | 0.1542 |
| bfloat16 | 32 | 0.2394 |
| bfloat16 | 128 | 0.5769 |

