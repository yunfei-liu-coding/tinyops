# softmax (vocab=151936) Benchmark Results (NVIDIA GeForce RTX 3080 Ti)

- Device: `NVIDIA GeForce RTX 3080 Ti` (80 SMs, 12.0 GB)
- Theoretical peak bandwidth: 912.1 GB/s
- Theoretical peak FP32 FMA throughput: 34.71 TFLOPS
- Effective FLOPs per element: 5
- Bytes moved: logits read + fp32 probabilities write (baseline: torch.softmax)

## float32

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 151,936 | 1.215 | 0.4118 | 3.0 | 0.00 | 0.0747 | 16.3 | 0.18x |
| 8 | 1,215,488 | 9.724 | 0.6374 | 15.3 | 0.01 | 0.0545 | 178.5 | 0.09x |
| 32 | 4,861,952 | 38.896 | 1.1598 | 33.5 | 0.02 | 0.1012 | 384.3 | 0.09x |
| 128 | 19,447,808 | 155.582 | 0.6726 | 231.3 | 0.14 | 0.3803 | 409.1 | 0.57x |

## float16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 151,936 | 0.912 | 0.4427 | 2.1 | 0.00 | 0.1024 | 8.9 | 0.23x |
| 8 | 1,215,488 | 7.293 | 0.5271 | 13.8 | 0.01 | 0.0617 | 118.3 | 0.12x |
| 32 | 4,861,952 | 29.172 | 1.1727 | 24.9 | 0.02 | 0.1378 | 211.6 | 0.12x |
| 128 | 19,447,808 | 116.687 | 0.6506 | 179.3 | 0.15 | 0.5261 | 221.8 | 0.81x |

## bfloat16

| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 151,936 | 0.912 | 0.4480 | 2.0 | 0.00 | 0.1046 | 8.7 | 0.23x |
| 8 | 1,215,488 | 7.293 | 0.5256 | 13.9 | 0.01 | 0.0613 | 118.9 | 0.12x |
| 32 | 4,861,952 | 29.172 | 1.1667 | 25.0 | 0.02 | 0.1380 | 211.4 | 0.12x |
| 128 | 19,447,808 | 116.687 | 0.6509 | 179.3 | 0.15 | 0.5253 | 222.1 | 0.81x |

## Full logits / sampling pipeline latency (ms)

### float32

| rows | op | tinyops (ms) | baseline (ms) | speedup |
|---:|---|---:|---:|---:|
| 1 | softmax | 0.4118 | 0.0747 | 0.18x |
| 1 | log_softmax | 0.4076 | 0.0678 | 0.17x |
| 1 | top_k | 7.1977 | 0.2118 | 0.03x |
| 1 | top_p_renorm_probs | 1.4091 | 0.3647 | 0.26x |
| 1 | min_p_renorm_prob | 0.1319 | 0.1115 | 0.85x |
| 1 | sampling_from_logits | 0.2201 | 0.2599 | 1.18x |
| 8 | softmax | 0.6374 | 0.0545 | 0.09x |
| 8 | log_softmax | 0.5984 | 0.0481 | 0.08x |
| 8 | top_k | 7.4993 | 0.2751 | 0.04x |
| 8 | top_p_renorm_probs | 1.4914 | 1.6044 | 1.08x |
| 8 | min_p_renorm_prob | 0.2114 | 0.1664 | 0.79x |
| 8 | sampling_from_logits | 0.2156 | 0.3012 | 1.40x |
| 32 | softmax | 1.1598 | 0.1012 | 0.09x |
| 32 | log_softmax | 1.1316 | 0.1119 | 0.10x |
| 32 | top_k | 15.5564 | 0.5266 | 0.03x |
| 32 | top_p_renorm_probs | 3.2954 | 3.7197 | 1.13x |
| 32 | min_p_renorm_prob | 0.1982 | 0.5734 | 2.89x |
| 32 | sampling_from_logits | 0.2863 | 0.6295 | 2.20x |
| 128 | softmax | 0.6726 | 0.3803 | 0.57x |
| 128 | log_softmax | 0.6519 | 0.3795 | 0.58x |
| 128 | top_k | 14.9957 | 0.7062 | 0.05x |
| 128 | top_p_renorm_probs | 7.5991 | 9.8013 | 1.29x |
| 128 | min_p_renorm_prob | 0.3889 | 1.0375 | 2.67x |
| 128 | sampling_from_logits | 0.6375 | 1.6792 | 2.63x |

### float16

| rows | op | tinyops (ms) | baseline (ms) | speedup |
|---:|---|---:|---:|---:|
| 1 | softmax | 0.4427 | 0.1024 | 0.23x |
| 1 | log_softmax | 0.3780 | 0.0708 | 0.19x |
| 1 | top_k | 7.2473 | 0.2631 | 0.04x |
| 1 | top_p_renorm_probs | 4.3947 | 0.3849 | 0.09x |
| 1 | min_p_renorm_prob | 0.4144 | 0.1485 | 0.36x |
| 1 | sampling_from_logits | 0.2880 | 0.2663 | 0.92x |
| 8 | softmax | 0.5271 | 0.0617 | 0.12x |
| 8 | log_softmax | 0.4895 | 0.1230 | 0.25x |
| 8 | top_k | 7.9490 | 0.2848 | 0.04x |
| 8 | top_p_renorm_probs | 4.4137 | 1.6218 | 0.37x |
| 8 | min_p_renorm_prob | 0.4277 | 0.2524 | 0.59x |
| 8 | sampling_from_logits | 0.2800 | 0.3012 | 1.08x |
| 32 | softmax | 1.1727 | 0.1378 | 0.12x |
| 32 | log_softmax | 1.1333 | 0.1484 | 0.13x |
| 32 | top_k | 15.4707 | 0.5888 | 0.04x |
| 32 | top_p_renorm_probs | 9.5990 | 3.6977 | 0.39x |
| 32 | min_p_renorm_prob | 1.1335 | 0.6496 | 0.57x |
| 32 | sampling_from_logits | 0.3355 | 0.6774 | 2.02x |
| 128 | softmax | 0.6506 | 0.5261 | 0.81x |
| 128 | log_softmax | 0.6201 | 0.5243 | 0.85x |
| 128 | top_k | 15.0272 | 1.9094 | 0.13x |
| 128 | top_p_renorm_probs | 9.4880 | 12.0801 | 1.27x |
| 128 | min_p_renorm_prob | 0.5966 | 1.2397 | 2.08x |
| 128 | sampling_from_logits | 0.5001 | 2.3800 | 4.76x |

### bfloat16

| rows | op | tinyops (ms) | baseline (ms) | speedup |
|---:|---|---:|---:|---:|
| 1 | softmax | 0.4480 | 0.1046 | 0.23x |
| 1 | log_softmax | 0.3472 | 0.0712 | 0.21x |
| 1 | top_k | 7.2581 | 0.2623 | 0.04x |
| 1 | top_p_renorm_probs | 4.3535 | 0.3726 | 0.09x |
| 1 | min_p_renorm_prob | 0.4117 | 0.1499 | 0.36x |
| 1 | sampling_from_logits | 0.2765 | 0.2679 | 0.97x |
| 8 | softmax | 0.5256 | 0.0613 | 0.12x |
| 8 | log_softmax | 0.4876 | 0.1218 | 0.25x |
| 8 | top_k | 7.8725 | 0.2896 | 0.04x |
| 8 | top_p_renorm_probs | 4.2008 | 1.6283 | 0.39x |
| 8 | min_p_renorm_prob | 0.3817 | 0.2533 | 0.66x |
| 8 | sampling_from_logits | 0.2807 | 0.3002 | 1.07x |
| 32 | softmax | 1.1667 | 0.1380 | 0.12x |
| 32 | log_softmax | 1.1331 | 0.1376 | 0.12x |
| 32 | top_k | 15.1598 | 0.5808 | 0.04x |
| 32 | top_p_renorm_probs | 9.5866 | 3.7532 | 0.39x |
| 32 | min_p_renorm_prob | 1.1369 | 0.6648 | 0.58x |
| 32 | sampling_from_logits | 0.3350 | 0.6956 | 2.08x |
| 128 | softmax | 0.6509 | 0.5253 | 0.81x |
| 128 | log_softmax | 0.6195 | 0.5241 | 0.85x |
| 128 | top_k | 13.1215 | 1.9100 | 0.15x |
| 128 | top_p_renorm_probs | 11.7033 | 11.0635 | 0.95x |
| 128 | min_p_renorm_prob | 0.5962 | 1.2861 | 2.16x |
| 128 | sampling_from_logits | 0.4999 | 2.3642 | 4.73x |

