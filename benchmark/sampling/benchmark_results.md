# softmax (vocab=151936) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 5
- Bytes moved: logits read + fp32 probabilities write (baseline: torch.softmax)

## float32

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 151,936 | 1.215 | 0.0220 | 55.3 | 0.03 | 0.0508 | 23.9 | 2.31x |
| 8 | 1,215,488 | 9.724 | 0.0425 | 228.8 | 0.14 | 0.0522 | 186.2 | 1.23x |
| 32 | 4,861,952 | 38.896 | 0.1060 | 366.8 | 0.23 | 0.1006 | 386.8 | 0.95x |
| 128 | 19,447,808 | 155.582 | 0.3779 | 411.8 | 0.26 | 0.3801 | 409.3 | 1.01x |

## float16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 151,936 | 0.912 | 0.0204 | 44.8 | 0.04 | 0.0487 | 18.7 | 2.39x |
| 8 | 1,215,488 | 7.293 | 0.0371 | 196.6 | 0.16 | 0.0614 | 118.7 | 1.66x |
| 32 | 4,861,952 | 29.172 | 0.0861 | 338.9 | 0.28 | 0.1377 | 211.9 | 1.60x |
| 128 | 19,447,808 | 116.687 | 0.2775 | 420.5 | 0.35 | 0.5233 | 223.0 | 1.89x |

## bfloat16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 151,936 | 0.912 | 0.0205 | 44.4 | 0.04 | 0.0488 | 18.7 | 2.37x |
| 8 | 1,215,488 | 7.293 | 0.0371 | 196.8 | 0.16 | 0.0615 | 118.7 | 1.66x |
| 32 | 4,861,952 | 29.172 | 0.0860 | 339.3 | 0.28 | 0.1374 | 212.3 | 1.60x |
| 128 | 19,447,808 | 116.687 | 0.2775 | 420.5 | 0.35 | 0.5229 | 223.2 | 1.88x |

## Full logits / sampling pipeline latency (ms)

### float32

| rows | op | tinyops (ms) | baseline (ms) | speedup |
|---:|---|---:|---:|---:|
| 1 | softmax | 0.0220 | 0.0508 | 2.31x |
| 1 | log_softmax | 0.0214 | 0.0443 | 2.07x |
| 1 | top_k | 0.5262 | 0.1206 | 0.23x |
| 1 | top_p_renorm_probs | 1.0437 | 0.1737 | 0.17x |
| 1 | min_p_renorm_prob | 0.0782 | 0.0593 | 0.76x |
| 1 | sampling_from_logits | 0.1392 | 0.1250 | 0.90x |
| 1 | row_logsumexp | 0.0448 | 0.0707 | 1.58x |
| 8 | softmax | 0.0425 | 0.0522 | 1.23x |
| 8 | log_softmax | 0.0398 | 0.0456 | 1.15x |
| 8 | top_k | 0.5491 | 0.1384 | 0.25x |
| 8 | top_p_renorm_probs | 1.1395 | 0.7966 | 0.70x |
| 8 | min_p_renorm_prob | 0.1452 | 0.0932 | 0.64x |
| 8 | sampling_from_logits | 0.1419 | 0.1559 | 1.10x |
| 8 | row_logsumexp | 0.0456 | 0.0921 | 2.02x |
| 32 | softmax | 0.1060 | 0.1006 | 0.95x |
| 32 | log_softmax | 0.0998 | 0.1004 | 1.01x |
| 32 | top_k | 1.0017 | 0.2543 | 0.25x |
| 32 | top_p_renorm_probs | 2.1378 | 1.9854 | 0.93x |
| 32 | min_p_renorm_prob | 0.1850 | 0.2741 | 1.48x |
| 32 | sampling_from_logits | 0.2813 | 0.3448 | 1.23x |
| 32 | row_logsumexp | 0.0886 | 0.2401 | 2.71x |
| 128 | softmax | 0.3779 | 0.3801 | 1.01x |
| 128 | log_softmax | 0.3598 | 0.3795 | 1.05x |
| 128 | top_k | 1.0535 | 0.7053 | 0.67x |
| 128 | top_p_renorm_probs | 5.2347 | 7.6491 | 1.46x |
| 128 | min_p_renorm_prob | 0.3877 | 0.9482 | 2.45x |
| 128 | sampling_from_logits | 0.6306 | 1.1332 | 1.80x |
| 128 | row_logsumexp | 0.1884 | 0.7432 | 3.94x |

### float16

| rows | op | tinyops (ms) | baseline (ms) | speedup |
|---:|---|---:|---:|---:|
| 1 | softmax | 0.0204 | 0.0487 | 2.39x |
| 1 | log_softmax | 0.0206 | 0.0426 | 2.07x |
| 1 | top_k | 0.5434 | 0.1223 | 0.23x |
| 1 | top_p_renorm_probs | 3.1128 | 0.1791 | 0.06x |
| 1 | min_p_renorm_prob | 0.2750 | 0.0734 | 0.27x |
| 1 | sampling_from_logits | 0.2048 | 0.1244 | 0.61x |
| 1 | row_logsumexp | 0.1878 | 0.0782 | 0.42x |
| 8 | softmax | 0.0371 | 0.0614 | 1.66x |
| 8 | log_softmax | 0.0375 | 0.0547 | 1.46x |
| 8 | top_k | 0.5624 | 0.1480 | 0.26x |
| 8 | top_p_renorm_probs | 3.2294 | 0.7909 | 0.24x |
| 8 | min_p_renorm_prob | 0.2878 | 0.1138 | 0.40x |
| 8 | sampling_from_logits | 0.2106 | 0.1600 | 0.76x |
| 8 | row_logsumexp | 0.1959 | 0.1005 | 0.51x |
| 32 | softmax | 0.0861 | 0.1377 | 1.60x |
| 32 | log_softmax | 0.0842 | 0.1369 | 1.63x |
| 32 | top_k | 1.0102 | 0.2961 | 0.29x |
| 32 | top_p_renorm_probs | 6.1433 | 2.0107 | 0.33x |
| 32 | min_p_renorm_prob | 0.5642 | 0.3540 | 0.63x |
| 32 | sampling_from_logits | 0.3255 | 0.3795 | 1.17x |
| 32 | row_logsumexp | 0.3752 | 0.2755 | 0.73x |
| 128 | softmax | 0.2775 | 0.5233 | 1.89x |
| 128 | log_softmax | 0.2722 | 0.5222 | 1.92x |
| 128 | top_k | 1.0408 | 0.8526 | 0.82x |
| 128 | top_p_renorm_probs | 7.1365 | 7.4863 | 1.05x |
| 128 | min_p_renorm_prob | 0.5958 | 1.2386 | 2.08x |
| 128 | sampling_from_logits | 0.4995 | 1.2780 | 2.56x |
| 128 | row_logsumexp | 0.3863 | 0.8905 | 2.31x |

### bfloat16

| rows | op | tinyops (ms) | baseline (ms) | speedup |
|---:|---|---:|---:|---:|
| 1 | softmax | 0.0205 | 0.0488 | 2.37x |
| 1 | log_softmax | 0.0203 | 0.0429 | 2.11x |
| 1 | top_k | 0.5428 | 0.1229 | 0.23x |
| 1 | top_p_renorm_probs | 3.0130 | 0.1738 | 0.06x |
| 1 | min_p_renorm_prob | 0.2741 | 0.0796 | 0.29x |
| 1 | sampling_from_logits | 0.2045 | 0.1294 | 0.63x |
| 1 | row_logsumexp | 0.1877 | 0.0817 | 0.44x |
| 8 | softmax | 0.0371 | 0.0615 | 1.66x |
| 8 | log_softmax | 0.0370 | 0.0547 | 1.48x |
| 8 | top_k | 0.5637 | 0.1481 | 0.26x |
| 8 | top_p_renorm_probs | 3.2196 | 0.8025 | 0.25x |
| 8 | min_p_renorm_prob | 0.2869 | 0.1129 | 0.39x |
| 8 | sampling_from_logits | 0.2104 | 0.1599 | 0.76x |
| 8 | row_logsumexp | 0.1955 | 0.1005 | 0.51x |
| 32 | softmax | 0.0860 | 0.1374 | 1.60x |
| 32 | log_softmax | 0.0841 | 0.1369 | 1.63x |
| 32 | top_k | 1.0115 | 0.2943 | 0.29x |
| 32 | top_p_renorm_probs | 6.1371 | 2.0300 | 0.33x |
| 32 | min_p_renorm_prob | 0.5638 | 0.3559 | 0.63x |
| 32 | sampling_from_logits | 0.3258 | 0.3823 | 1.17x |
| 32 | row_logsumexp | 0.3750 | 0.2755 | 0.73x |
| 128 | softmax | 0.2775 | 0.5229 | 1.88x |
| 128 | log_softmax | 0.2728 | 0.5226 | 1.92x |
| 128 | top_k | 1.0418 | 0.8548 | 0.82x |
| 128 | top_p_renorm_probs | 7.0855 | 7.4787 | 1.06x |
| 128 | min_p_renorm_prob | 0.5951 | 1.2401 | 2.08x |
| 128 | sampling_from_logits | 0.4991 | 1.2780 | 2.56x |
| 128 | row_logsumexp | 0.3858 | 0.8913 | 2.31x |

## Chain speculative sampling latency (B=rows, S=2, vocab=151936)

| dtype | rows | tinyops (ms) |
|---|---:|---:|
| float32 | 1 | 0.1392 |
| float32 | 8 | 0.1974 |
| float32 | 32 | 0.2592 |
| float32 | 128 | 0.9894 |
| float16 | 1 | 0.1475 |
| float16 | 8 | 0.1544 |
| float16 | 32 | 0.2379 |
| float16 | 128 | 0.5941 |
| bfloat16 | 1 | 0.1477 |
| bfloat16 | 8 | 0.1564 |
| bfloat16 | 32 | 0.2370 |
| bfloat16 | 128 | 0.5798 |

