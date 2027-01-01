<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="TinyOps logo" width="420">
  </picture>
</p>

# TinyOps

一个小型算子库：手写 C++/CUDA kernel，通过 PyTorch 自定义算子接口（`TORCH_LIBRARY`）注册并暴露为 `tinyops.<op>` / `torch.ops.tinyops.<op>`。

所有算子均支持 CPU / CUDA 双实现、CUDA Graph capture/replay 与非默认 `stream=` 参数；除量化算子外浮点 dtype 支持 float32 / float16 / bfloat16。详细的实现说明、完整使用示例、平台编译细节与测试分布见 [docs/details.md](docs/details.md)，算子规划见 [docs/roadmap.md](docs/roadmap.md)。

## 快速开始

```bash
pip install ninja pytest            # 依赖：CUDA 版 PyTorch + 匹配的 CUDA Toolkit
python -c "import tinyops"          # 首次导入自动用 ninja 增量编译扩展（产物在 build/）
python -m pytest -q                 # 运行全部测试（8096 个用例）
```

```python
import torch
import tinyops

x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
y = tinyops.silu(x)
w = torch.ones(1024, device="cuda", dtype=torch.bfloat16)
y = tinyops.rmsnorm(x, w, eps=1e-5)

# 量化 GEMM：W8A8 int8 / AWQ W4A16 / AWQ W4A8
x_q, x_scale = tinyops.quantize_per_token(x)
w_q, w_scale = tinyops.quantize_per_channel(torch.randn(4096, 1024, device="cuda", dtype=torch.bfloat16))
y_q = tinyops.linear_w8a8(x_q, x_scale, w_q, w_scale, out_dtype=torch.bfloat16)

qw, awq_scales, qzeros = tinyops.quantize_awq_weight(
    torch.randn(4096, 1024, device="cuda", dtype=torch.bfloat16), group_size=128
)
y_w4a16 = tinyops.linear_w4a16(x, qw, awq_scales, qzeros, out_dtype=torch.bfloat16)
xq_g, xs_g = tinyops.quantize_per_token_group_int8(x, 128)
y_w4a8 = tinyops.linear_w4a8(xq_g, xs_g, qw, awq_scales.float(), qzeros, out_dtype=torch.bfloat16)
```

## 算子列表

| 算子 | 签名 | 说明 | 文档 |
|---|---|---|---|
| `silu` | `silu(x) -> y` | SiLU 激活 | [docs/silu](docs/silu/README.md) |
| `gelu` | `gelu(x) -> y` | 精确 GELU（erf） | [docs/gelu](docs/gelu/README.md) |
| `gelu_tanh` | `gelu_tanh(x) -> y` | tanh 近似 GELU | [docs/gelu_tanh](docs/gelu_tanh/README.md) |
| `gated_activation` | `gated_activation(x, activation="silu") -> y` | 门控激活（`act(gate) * up`，GeGLU 等） | [docs/gated_activation](docs/gated_activation/README.md) |
| `gelu_and_mul` | `gelu_and_mul(x) -> y` | 精确 GELU 门控（`gelu(gate) * up`） | [docs/gated_activation](docs/gated_activation/README.md) |
| `gelu_tanh_and_mul` | `gelu_tanh_and_mul(x) -> y` | tanh 近似 GELU 门控 | [docs/gated_activation](docs/gated_activation/README.md) |
| `silu_and_mul` | `silu_and_mul(gate, up) -> y` | 分离输入 SwiGLU | [docs/silu_and_mul](docs/silu_and_mul/README.md) |
| `sigmoid_gate_mul` | `sigmoid_gate_mul(x, gate) -> y` | Sigmoid 输出门控 | [docs/sigmoid_gate_mul](docs/sigmoid_gate_mul/README.md) |
| `sigmoid_gate_mul_quant` | `sigmoid_gate_mul_quant(x, gate) -> (q, scale)` | 融合 Sigmoid 门控 + per-token int8 量化 | [docs/sigmoid_gate_mul_quant](docs/sigmoid_gate_mul_quant/README.md) |
| `gated_residual` | `gated_residual(residual, out, gate) -> y` | 门控残差（支持广播） | [docs/gated_residual](docs/gated_residual/README.md) |
| `rmsnorm` | `rmsnorm(x, weight, eps=1e-5) -> y` | RMSNorm | [docs/rmsnorm](docs/rmsnorm/README.md) |
| `gemma_rmsnorm` | `gemma_rmsnorm(x, weight, eps=1e-6) -> y` | Gemma RMSNorm（`1 + weight`） | [docs/gemma_rmsnorm](docs/gemma_rmsnorm/README.md) |
| `grouped_gemma_rmsnorm` | `grouped_gemma_rmsnorm(x, weight, group_size, eps=1e-6) -> y` | 分组 Gemma RMSNorm（按 `group_size` 分组求方差，Qwen4 mHC / PLE） | [docs/grouped_gemma_rmsnorm](docs/grouped_gemma_rmsnorm/README.md) |
| `hc_mix` | `hc_mix(x, w_down, w_up, hc) -> y` | mHC 低秩 mix（`down → silu(/hc) → up → sigmoid → hc 流加权平均`，Qwen4 mHC） | [docs/hc_mix](docs/hc_mix/README.md) |
| `hc_combine` | `hc_combine(block_output, residual, normed_residual, inject_weight, hc) -> out` | mHC 门控残差写回（`out = residual + 2*sigmoid(normed @ inject^T / hc) * block_output`，Qwen4 mHC） | [docs/hc_combine](docs/hc_combine/README.md) |
| `hc_combine_norm` | `hc_combine_norm(block_output, residual, normed_residual, inject_weight, norm_weight, hc, eps=1e-6) -> (combined, normalized)` | mHC 写回与下一子层 per-branch GemmaRMSNorm 融合（Qwen4 mHC） | [docs/hc_combine](docs/hc_combine/README.md) |
| `fused_hc_head` | `fused_hc_head(x, hc_fn, hc_scale, hc_base, norm_eps=1e-6, hc_eps=0.0, eps_outside_sqrt=False) -> y` | mHC 末层头融合（RMSNorm + Linear + sigmoid 门控 + 流加权求和，DSV4 / Ernie5.5） | [docs/fused_hc_head](docs/fused_hc_head/README.md) |
| `qwen4_ngram_hash` | `qwen4_ngram_hash(contexts, multipliers, vocab_sizes, offsets, eos_token_id) -> ids` | Qwen4 PLE 3-token 上下文 n-gram 哈希（16 heads，int64 ids） | [docs/qwen4_ngram_hash](docs/qwen4_ngram_hash/README.md) |
| `qwen4_gate_value` | `qwen4_gate_value(gate, value) -> out` | Qwen4 PLE 标量门控缩放（`\|g\|^0.5 * sign(g) → sigmoid` 广播乘 value） | [docs/qwen4_gate](docs/qwen4_gate/README.md) |
| `qwen4_gate_reduce` | `qwen4_gate_reduce(key, query, value) -> out` | Qwen4 PLE 点积门控缩放（`(key·query)/sqrt(hidden) → \|g\|^0.5 * sign(g) → sigmoid`） | [docs/qwen4_gate](docs/qwen4_gate/README.md) |
| `ngram_embedding_gather` | `ngram_embedding_gather(weight, ids, vocab_start, vocab_end, weight_scale=1.0) -> out` | Qwen4 PLE n-gram 嵌入查表 + TP 分片越界置零 + scale + 16 head 展平（支持 fp8_e4m3fn 表 → bf16、pinned host / mmap offload 表） | [docs/ngram_embedding_gather](docs/ngram_embedding_gather/README.md) |
| `short_conv_state` | `short_conv_state(state, state_indices, x) -> conv_input` | Qwen4 PLE short conv 状态准备（`[state, x]` + 原地推进真实槽位） | [docs/short_conv](docs/short_conv/README.md) |
| `short_conv_varlen` | `short_conv_varlen(x, weight, state, state_indices, query_start_loc, req_indices, token_offsets, dilation, *, activation="silu", track_indices=None, track_offsets=None) -> out` | Qwen4 PLE packed varlen 扩张因果卷积 + 激活 + state pool 写回 | [docs/short_conv](docs/short_conv/README.md) |
| `short_conv_verify` | `short_conv_verify(x, residual, weight, state, state_indices, valid, width, dilation, *, activation="silu", intermediate=None, intermediate_state_indices=None) -> out` | Qwen4 PLE MTP verify 卷积 + 残差/valid 掩码 + intermediate state 窗口 | [docs/short_conv](docs/short_conv/README.md) |
| `add_gemma_rmsnorm` | `add_gemma_rmsnorm(x, residual, weight, eps=1e-6, inplace=False) -> (residual_out, y)` | 融合残差相加 + Gemma RMSNorm（可选残差原地更新） | [docs/add_gemma_rmsnorm](docs/add_gemma_rmsnorm/README.md) |
| `gemma_rmsnorm_quant` | `gemma_rmsnorm_quant(x, weight, eps=1e-6) -> (q, scale)` | 融合 Gemma RMSNorm + per-token int8 量化 | [docs/gemma_rmsnorm_quant](docs/gemma_rmsnorm_quant/README.md) |
| `add_gemma_rmsnorm_quant` | `add_gemma_rmsnorm_quant(x, residual, weight, eps=1e-6, inplace=False) -> (residual_out, q, scale)` | 融合残差相加 + Gemma RMSNorm + per-token int8 量化（可选残差原地更新） | [docs/gemma_rmsnorm_quant](docs/gemma_rmsnorm_quant/README.md) |
| `rmsnorm_silu_mul` | `rmsnorm_silu_mul(x, gate, weight, eps=1e-6) -> y` | GatedRMSNorm | [docs/rmsnorm_silu_mul](docs/rmsnorm_silu_mul/README.md) |
| `rmsnorm_silu_mul_quant` | `rmsnorm_silu_mul_quant(x, gate, weight, eps=1e-6) -> (q, scale)` | 融合 GatedRMSNorm + per-token int8 量化（3-D 输入按 token 合并 scale） | [docs/rmsnorm_silu_mul_quant](docs/rmsnorm_silu_mul_quant/README.md) |
| `l2_norm` | `l2_norm(x, eps=1e-6) -> y` | per-head L2 归一化 | [docs/l2_norm](docs/l2_norm/README.md) |
| `layernorm` | `layernorm(x, weight, bias, eps=1e-5) -> y` | LayerNorm | [docs/layernorm](docs/layernorm/README.md) |
| `adarmsnorm` | `adarmsnorm(x, modulation, eps=1e-6) -> (out, gate)` | AdaRMSNorm（`[scale\|shift\|gate]` 调制） | [docs/adarmsnorm](docs/adarmsnorm/README.md) |
| `causal_conv` | `causal_conv(x, weight, split_sizes, activation="silu", *, cu_seqlens=None, dilation=1) -> (q, k, v)` | depthwise 因果 Conv1d（支持 dilation）+ 激活 + 3 路切分（padded/ragged） | [docs/causal_conv](docs/causal_conv/README.md) |
| `causal_conv_decode` | `causal_conv_decode(x, conv_state, weight, split_sizes, activation="silu", *, state_indices=None, dilation=1) -> (q, k, v)` | 单 token 增量因果卷积（state pool，支持 dilation） | [docs/causal_conv_decode](docs/causal_conv_decode/README.md) |
| `attention_gdn` | `attention_gdn(q, k, v, a, b, a_log, dt_bias, ...) -> (out, state)` | Gated DeltaNet 核心（padded/ragged/state pool） | [docs/attention_gdn](docs/attention_gdn/README.md) |
| `apply_rope` | `apply_rope(q, k, cos, sin) -> (q_out, k_out)` | NeoX rotate-half RoPE（支持 partial rotary） | [docs/apply_rope](docs/apply_rope/README.md) |
| `embedding` | `embedding(weight, indices) -> y` | Embedding 查表 | [docs/embedding](docs/embedding/README.md) |
| `linear` | `linear(x, weight, bias=None) -> y` | GEMM（CUTLASS Tensor Core / SIMT） | [docs/linear](docs/linear/README.md) |
| `quantize_per_token` | `quantize_per_token(x) -> (q, scale)` | 对称 per-token int8 量化 | [docs/quantize](docs/quantize/README.md) |
| `quantize_per_channel` | `quantize_per_channel(w) -> (q, scale)` | 对称 per-channel int8 权重量化 | [docs/quantize](docs/quantize/README.md) |
| `dequantize` | `dequantize(q, scale, out_dtype=None) -> y` | int8 反量化（per-row / per-tensor scale） | [docs/quantize](docs/quantize/README.md) |
| `silu_and_mul_quant` | `silu_and_mul_quant(gate, up) -> (q, scale)` | 融合 SwiGLU + per-token int8 量化 | [docs/quantize](docs/quantize/README.md) |
| `linear_w8a8` | `linear_w8a8(x_q, x_scale, w_q, w_scale, bias=None, *, out_dtype=None, out=None) -> y` | W8A8 int8 GEMM（decode dp4a GEMV / CUTLASS int8 Tensor Core + 融合反量化 epilogue；支持预分配 `out`） | [docs/linear_w8a8](docs/linear_w8a8/README.md) |
| `pack_int4` | `pack_int4(x) -> packed` | AWQ int4 打包（8×4bit → int32） | [docs/awq](docs/awq/README.md) |
| `unpack_int4` | `unpack_int4(packed) -> x` | AWQ int4 解包 | [docs/awq](docs/awq/README.md) |
| `quantize_awq_weight` | `quantize_awq_weight(w, group_size=128, symmetric=False) -> (qweight, scales, qzeros)` | 权重 AWQ int4 量化（对称/非对称） | [docs/awq](docs/awq/README.md) |
| `awq_dequantize` | `awq_dequantize(qweight, scales, qzeros) -> w` | AWQ int4 反量化 | [docs/awq](docs/awq/README.md) |
| `awq_gemv_cpu` | `awq_gemv_cpu(x, qweight_t, scales) -> y` | 宿主机 CPU AWQ int4 GEMV（转置布局 `(N/8, K)` int32） | [docs/awq](docs/awq/README.md) |
| `awq_moe_cpu_assign` | `awq_moe_cpu_assign(x, gate_up_qweight_t, gate_up_scales, down_qweight_t, down_scales, token_ids, expert_ids) -> y` | CPU AWQ MoE per-assignment 专家输出（复刻 W4A8 语义） | [docs/awq](docs/awq/README.md) |
| `awq_moe_cpu` | `awq_moe_cpu(x, gate_up_qweight_t, gate_up_scales, down_qweight_t, down_scales, token_ids, expert_ids, weights) -> y` | CPU AWQ MoE 路由专家计算 + 加权归约 | [docs/awq](docs/awq/README.md) |
| `awq_moe_hybrid_cpu` | `awq_moe_hybrid_cpu(hot_assign, x, gate_up_qweight_t, gate_up_scales, down_qweight_t, down_scales, expert_ids, weights, slot_of_id, hit_counts) -> y` | CPU+GPU 混合 MoE：热点读 GPU 结果、冷专家 CPU 计算并按 slot 归约 | [docs/awq](docs/awq/README.md) |
| `moe_cache_remap` | `moe_cache_remap(ids, expert_slot, slot_expert, slot_stamp, ctl, job_expert, job_slot, stats=None) -> slot_ids` | GPU 专家缓存 LRU 映射：命中返回槽位，miss 分配 victim 并写填充任务队列 | [docs/awq](docs/awq/README.md) |
| `moe_cache_fill` | `moe_cache_fill(host_gu_qw, host_gu_sc, host_dn_qw, host_dn_sc, gu_qw, gu_sc, dn_qw, dn_sc, job_expert, job_slot, ctl) -> None` | 从 pinned host AWQ int4 权重流式填充 GPU 专家槽位（CUDA Graph 兼容） | [docs/awq](docs/awq/README.md) |
| `quantize_per_token_group_int8` | `quantize_per_token_group_int8(x, group_size=128) -> (q, scale)` | per-token per-group 对称 int8 量化（W4A8 激活） | [docs/awq](docs/awq/README.md) |
| `linear_w4a16` | `linear_w4a16(x, qweight, scales, qzeros, bias=None, out_dtype=None) -> y` | AWQ W4A16 GEMM（实时反量化 + Tensor Core） | [docs/linear_w4a16](docs/linear_w4a16/README.md) |
| `linear_w4a8` | `linear_w4a8(x_q, x_scale, qweight, w_scales, w_qzeros, bias=None, out_dtype=None) -> y` | AWQ W4A8 GEMM（int4→int8 解包 + int8 Tensor Core + 分组反量化） | [docs/linear_w4a8](docs/linear_w4a8/README.md) |
| `topk_softmax` | `topk_softmax(logits, k, normalize=True) -> (weights, ids)` | MoE router：softmax + top-k（可选重归一化） | [docs/topk_softmax](docs/topk_softmax/README.md) |
| `shared_expert_gate` | `shared_expert_gate(x, weight, out) -> y` | 共享专家 sigmoid 门控 `out * sigmoid(x @ weight)` | [docs/shared_expert_gate](docs/shared_expert_gate/README.md) |
| `moe_align_block_size` | `moe_align_block_size(topk_ids, num_experts, block_size=16) -> (sorted_token_ids, expert_ids, num_tokens_post_pad)` | MoE 按 expert 分块对齐（vLLM/flashinfer 布局） | [docs/moe_align_block_size](docs/moe_align_block_size/README.md) |
| `moe_permute` | `moe_permute(x, sorted_token_ids, topk) -> permuted` | 按 expert 重排 token 行（padding 置零，任意 dtype） | [docs/moe_permute](docs/moe_permute/README.md) |
| `grouped_gemm` | `grouped_gemm(x, weight, expert_ids, block_m, bias=None, num_rows=None) -> y` | 分组 expert GEMM（fp16/bf16 Tensor Core 路径 + fp32 SIMT，支持 padding block 跳过） | [docs/grouped_gemm](docs/grouped_gemm/README.md) |
| `grouped_gemm_w8a8` | `grouped_gemm_w8a8(x_q, x_scale, w_q, w_scale, expert_ids, block_m, bias=None, num_rows=None, out_dtype=None) -> y` | 量化 W8A8 分组 expert GEMM（int8 Tensor Core + 融合反量化/bias） | [docs/grouped_gemm_w8a8](docs/grouped_gemm_w8a8/README.md) |
| `grouped_gemm_w4a8` | `grouped_gemm_w4a8(x_q, x_scale, qweight, w_scales, w_qzeros, expert_ids, block_m, bias=None, num_rows=None, out_dtype=None) -> y` | 量化 AWQ W4A8 分组 expert GEMM（int4→int8 解包 + int8 Tensor Core + 分组反量化；`block_m=1` 走 decode GEMV） | [docs/grouped_gemm_w4a8](docs/grouped_gemm_w4a8/README.md) |
| `moe_fused_gate` | `moe_fused_gate(scores, topk, bias=None, scoring_func="softmax", normalize=True, routed_scaling_factor=1.0, num_expert_group=1, topk_group=1) -> (weights, ids)` | 融合 MoE router 门控（softmax/sigmoid/sqrtsoftplus + correction bias + 分组 top-k + 重归一化/缩放） | [docs/moe_fused_gate](docs/moe_fused_gate/README.md) |
| `router_gemv` | `router_gemv(x, weight) -> logits` | 小 M router logits GEMV（`y = x @ weight^T`，float32 输出，decode 路由） | [docs/router_gemv](docs/router_gemv/README.md) |
| `moe_permute_quant` | `moe_permute_quant(x, sorted_token_ids, topk, group_size=0) -> (q, scale)` | 融合 expert token 重排 + 对称 int8 量化（per-token / per-token-group） | [docs/moe_permute_quant](docs/moe_permute_quant/README.md) |
| `grouped_gemm_w4a16` | `grouped_gemm_w4a16(x, qweight, scales, qzeros, expert_ids, block_m, bias=None, num_rows=None, out_dtype=None) -> y` | 分组 AWQ W4A16 expert GEMM（int4 实时反量化 + fp16/bf16 Tensor Core） | [docs/grouped_gemm_w4a16](docs/grouped_gemm_w4a16/README.md) |
| `fused_experts` | `fused_experts(hidden, w13, w2, topk_weights, topk_ids, block_m=64) -> out` | 融合 MoE experts 前向（gather + gate_up GEMM + silu_and_mul + down GEMM + top-k 加权归约；fp16/bf16 Tensor Core 路径） | [docs/fused_experts](docs/fused_experts/README.md) |
| `qsa_index_q_norm_rope_store` | `qsa_index_q_norm_rope_store(qk, positions, cos_sin_cache, axis_map, weight, cache_loc, key_state_buffer, rope_position_buffer, num_q_heads, rotary_dim, eps=1e-6, is_neox_style=True, q_heads_padded=None, out_dtype=None) -> q_out` | QSA indexer Q：GemmaRMSNorm + M-RoPE + raw K/位置写入（可选 fp8 输出） | [docs/qsa](docs/qsa/README.md) |
| `qsa_index_k_compress_store` | `qsa_index_k_compress_store(key_state_buffer, group_locs, rope_position_buffer, cos_sin_cache, axis_map, weight, write_locs, compressed_k_buffer, compress_ratio, rotary_dim, eps=1e-6, is_neox_style=True) -> None` | QSA indexer K：组均值压缩 + GemmaRMSNorm + M-RoPE 写入 | [docs/qsa](docs/qsa/README.md) |
| `qsa_mqa_logits` | `qsa_mqa_logits(q, k, row_starts, row_ends, score_scale=-1.0) -> logits` | QSA MQA 打分（`sum_h relu(q·k) * scale`，varlen 行范围） | [docs/qsa](docs/qsa/README.md) |
| `qsa_mqa_logits_relative` | `qsa_mqa_logits_relative(q, k, row_starts, row_ends, width, score_scale=-1.0) -> logits` | 请求相对列 QSA MQA 打分 | [docs/qsa](docs/qsa/README.md) |
| `qsa_mqa_logits_decode` | `qsa_mqa_logits_decode(q, k_cache, page_table, context_lens, max_model_len, score_scale=-1.0) -> logits` | paged KV cache QSA MQA decode 打分 | [docs/qsa](docs/qsa/README.md) |
| `qsa_topk` | `qsa_topk(logits, row_starts, row_ends, topk) -> indices` | 行范围 block top-k（并列取小索引，`-1` 补齐） | [docs/qsa](docs/qsa/README.md) |
| `expand_qsa_block_indices` | `expand_qsa_block_indices(block_indices, query_positions, sequence_lengths, compress_ratio, token_topk) -> token_indices` | block 索引展开为逻辑 token 索引（含尾块） | [docs/qsa](docs/qsa/README.md) |
| `gather_qsa_compressed_keys` | `gather_qsa_compressed_keys(compressed, token_slot_table, cu_blocks, total_blocks, max_blocks, compress_ratio) -> packed` | 按序列聚合压缩 key 行 | [docs/qsa](docs/qsa/README.md) |
| `pack_qsa_prefill_kv` | `pack_qsa_prefill_kv(k, v, req_to_token, req_indices, cu_k, total_k, max_k, out_dtype=None) -> (packed_k, packed_v)` | prefill KV pool 行打包到连续 scratch | [docs/qsa](docs/qsa/README.md) |
| `sparse_gqa_prefill` | `sparse_gqa_prefill(q, k, v, indices, cu_seqlens, scale=-1.0) -> out` | 稀疏 GQA prefill（packed varlen + 因果 topk 索引） | [docs/qsa](docs/qsa/README.md) |
| `sparse_gqa_decode` | `sparse_gqa_decode(q, k_cache, v_cache, req_to_token, row_req_indices, indices, seq_lens, scale=-1.0, num_splits=0) -> out` | 稀疏 GQA decode / MTP verify（KV pool + split-K 合并） | [docs/qsa](docs/qsa/README.md) |
| `fake_quant_compressed_kv` | `fake_quant_compressed_kv(x) -> out` | KV FP4（E2M1 + block16 E4M3 scale）假量化 round-trip | [docs/fp4_kv](docs/fp4_kv/README.md) |
| `quantize_compressed_kv_fp4` | `quantize_compressed_kv_fp4(x) -> (codes, scales)` | KV FP4 量化（uint8 打包码 + uint8 E4M3 scale） | [docs/fp4_kv](docs/fp4_kv/README.md) |
| `dequant_compressed_kv_fp4` | `dequant_compressed_kv_fp4(codes, scales, out_dtype=None) -> out` | KV FP4 反量化（默认 bfloat16） | [docs/fp4_kv](docs/fp4_kv/README.md) |
| `per_token_group_quant_fp8` | `per_token_group_quant_fp8(x, group_size=128, eps=1e-10, scale_ue8m0=False) -> (q, scale)` | per-token-group FP8 E4M3FN 量化（可选 2 的幂 scale） | [docs/fp8_quant](docs/fp8_quant/README.md) |
| `fp8_scaled_mm` | `fp8_scaled_mm(x_q, x_scale, w_q, w_scale, bias=None, out_dtype=None) -> y` | 带 scale 的 FP8 GEMM（软件反量化回退，SM90+ 可走原生 Tensor Core） | [docs/fp8_quant](docs/fp8_quant/README.md) |
| `mxfp8_group_quant` | `mxfp8_group_quant(x) -> (q, scale)` | MXFP8（1×32 block，E8M0 scale）量化 | [docs/fp8_quant](docs/fp8_quant/README.md) |
| `mxfp8_dequantize` | `mxfp8_dequantize(q, scale, out_dtype=None) -> y` | MXFP8 反量化（scale=255 → NaN） | [docs/fp8_quant](docs/fp8_quant/README.md) |
| `fused_qk_gemma_rmsnorm_rope_gate` | `fused_qk_gemma_rmsnorm_rope_gate(q_gate, k, q_weight, k_weight, cos_sin_cache, positions, eps, num_q_heads, num_kv_heads, head_dim, rotary_dim, has_gate=True, mrope_axis_map=None) -> (q_out, k_out, gate_out)` | QK GemmaRMSNorm + partial M-RoPE + output gate 融合 | [docs/fused_qwen4](docs/fused_qwen4/README.md) |
| `fused_hc_mix` | `fused_hc_mix(x, norm_weight, w_down, w_up, hc, eps=1e-6) -> (normed, mixed)` | mHC 边界融合（grouped GemmaRMSNorm + `hc_mix`） | [docs/fused_qwen4](docs/fused_qwen4/README.md) |
| `rope_norm_store_kv` | `rope_norm_store_kv(q, k, v, cos, sin, k_cache, v_cache, block_ids, offsets, q_weight=None, k_weight=None, eps=1e-6, qk_norm_policy=0, k_scale=1.0, v_scale=1.0) -> (q_out, k_out)` | RoPE + 可选 QK RMSNorm + paged KV cache 写入（支持 fp8 cache） | [docs/fused_qwen4](docs/fused_qwen4/README.md) |
| `fused_qkvzba_split_reshape_cat` | `fused_qkvzba_split_reshape_cat(mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v) -> (mixed_qkv, z, b, a)` | GDN `in_proj` 交错布局切分/reshape/cat | [docs/fused_qwen4](docs/fused_qwen4/README.md) |
| `fused_sampler` | `fused_sampler(logits, penalty_mask=None, repetition_penalty=0.0, temperature=1.0, topk=0, topp=0.0, gumbel_noise=None, seed=0) -> ids` | 融合采样（repetition penalty → temperature → top-k → top-p → Gumbel-max / argmax） | [docs/fused_qwen4](docs/fused_qwen4/README.md) |
| `fused_add_rmsnorm` | `fused_add_rmsnorm(x, residual, weight, eps=1e-6) -> (normed, residual_out)` | 融合残差相加 + RMSNorm（fp32 未舍入和做 norm，residual 舍入回 dtype） | [docs/fused_norm](docs/fused_norm/README.md) |
| `fused_qk_norm_rope` | `fused_qk_norm_rope(q, k, q_weight, k_weight, cos_sin_cache, positions, eps=1e-6, is_neox_style=True, rotary_dim=None) -> (q_out, k_out)` | Q/K per-head RMSNorm + RoPE（NeoX / GPT-J，支持 partial rotary） | [docs/fused_norm](docs/fused_norm/README.md) |
| `fused_qk_norm_rope_append_paged_kv_cache` | `fused_qk_norm_rope_append_paged_kv_cache(q, k, v, q_weight, k_weight, cos_sin_cache, positions, batch_indices, k_cache, v_cache, kv_indices, kv_indptr, kv_last_page_len, eps=1e-6, is_neox_style=True, rotary_dim=None, kv_layout="NHD") -> q_out` | Q/K per-head RMSNorm + RoPE + paged KV cache 追加写入（单 kernel，NHD/HND） | [docs/fused_qk_rope_kv](docs/fused_qk_rope_kv/README.md) |
| `apply_rope_inplace_with_kvcache` | `apply_rope_inplace_with_kvcache(q, k, v, k_cache, v_cache, cos_sin_cache, positions, out_loc, is_neox=True, rope_dim=None) -> None` | 原地 RoPE（q/k）+ 旋转后 k 与原始 v 写入扁平 KV cache（单 kernel，sglang 语义） | [docs/rope_kvcache](docs/rope_kvcache/README.md) |
| `fused_qk_rope_reshape_and_cache` | `fused_qk_rope_reshape_and_cache(q, k, v, key_cache, value_cache, slot_mapping, positions, cos_sin, k_scale=1.0, v_scale=1.0, is_neox=True, flash_layout=True, rotary_dim=None, offs=None) -> (q_out, k_out)` | QK RoPE + paged KV cache 写入（slot_mapping、flash/非 flash shuffle 布局、fp8 cache、scale） | [docs/fused_qk_rope_cache](docs/fused_qk_rope_cache/README.md) |
| `fused_rmsnorm_silu` | `fused_rmsnorm_silu(x, weight, eps=1e-6) -> y` | RMSNorm + SiLU 融合（flashinfer 语义） | [docs/fused_norm](docs/fused_norm/README.md) |
| `rmsnorm_sigmoid_gate` | `rmsnorm_sigmoid_gate(x, gate, eps=1e-5) -> y` | 逐行 RMSNorm + sigmoid gate（flashinfer 语义） | [docs/fused_norm](docs/fused_norm/README.md) |
| `gated_residual_rmsnorm` | `gated_residual_rmsnorm(branch, residual, weight, alpha, beta, eps=1e-6, gain_center=0.0) -> out` | 门控残差 RMSNorm（混合精度，flashinfer 语义） | [docs/fused_norm](docs/fused_norm/README.md) |
| `softmax` | `softmax(x) -> probs` | 行 softmax（最后一维，fp32 输出） | [docs/sampling](docs/sampling/README.md) |
| `log_softmax` | `log_softmax(x) -> log_probs` | 行 log-softmax（fp32 输出） | [docs/sampling](docs/sampling/README.md) |
| `argmax` | `argmax(x) -> indices` | 行 argmax（int32，并列取小索引） | [docs/sampling](docs/sampling/README.md) |
| `top_k` | `top_k(x, k) -> (values, indices)` | 行 top-k（降序，fp32 值 + int32 索引） | [docs/sampling](docs/sampling/README.md) |
| `top_k_renorm_probs` | `top_k_renorm_probs(probs, topk) -> probs` | top-k 截断并重归一化概率 | [docs/sampling](docs/sampling/README.md) |
| `top_p_renorm_probs` | `top_p_renorm_probs(probs, topp) -> probs` | top-p（nucleus）截断并重归一化概率 | [docs/sampling](docs/sampling/README.md) |
| `min_p_renorm_prob` | `min_p_renorm_prob(probs, min_p) -> probs` | min-p 截断并重归一化概率 | [docs/sampling](docs/sampling/README.md) |
| `sampling_from_probs` | `sampling_from_probs(probs, uniform_samples) -> ids` | 确定性逆 CDF 概率采样（int32 `(rows, 1)`） | [docs/sampling](docs/sampling/README.md) |
| `sampling_from_logits` | `sampling_from_logits(logits, uniform_samples, temperature=1.0) -> ids` | temperature softmax + 逆 CDF 采样（`temperature <= 0` 为 argmax） | [docs/sampling](docs/sampling/README.md) |
| `row_logsumexp` | `row_logsumexp(x) -> (max, log_sum)` | 行 `(max, logsumexp - max)`（fp32，shape `x.shape[:-1]`） | [docs/sampling](docs/sampling/README.md) |
| `chain_speculative_sampling` | `chain_speculative_sampling(draft_probs, draft_token_ids, target_probs, uniform_samples) -> (ids, accepted, emitted)` | 链式投机采样（显式均匀样本，残差逆 CDF 采样，尾部 `-1`） | [docs/sampling](docs/sampling/README.md) |
| `moe_sum_reduce` | `moe_sum_reduce(x, topk_weights, sorted_token_ids, topk, num_tokens) -> out` | top-k 加权 unpermute 归约回 token 顺序 | [docs/moe_sum_reduce](docs/moe_sum_reduce/README.md) |
| `moe_topk_sum` | `moe_topk_sum(x, weights) -> out` | 沿 top-k 维加权求和 | [docs/moe_topk_sum](docs/moe_topk_sum/README.md) |
| `attention_prefill` | `attention_prefill(q, k, v, is_causal=True, sm_scale=None, cu_seqlens_q=None, cu_seqlens_k=None, sink=None) -> out` | GQA causal/non-causal attention prefill（padded/ragged，可选 attention sink） | [docs/attention_prefill](docs/attention_prefill/README.md) |
| `attention_decode` | `attention_decode(q, k_cache, v_cache, block_table, seq_lens, sm_scale=None, *, k_new=None, v_new=None, sink=None) -> out` | paged KV cache GQA decode attention（split-K；可选当前 token 直读与 attention sink） | [docs/attention_decode](docs/attention_decode/README.md) |
| `paged_kv_write` | `paged_kv_write(k_cache, v_cache, ks, vs, block_ids, offsets, *, layer_ids=None) -> None` | 多层 K/V 批量 scatter 写入 paged KV cache（单 kernel） | [docs/paged_kv_write](docs/paged_kv_write/README.md) |
| `append_paged_kv_cache` | `append_paged_kv_cache(append_key, append_value, batch_indices, positions, paged_kv_cache, kv_indices, kv_indptr, kv_last_page_len, kv_layout="NHD") -> None` | flashinfer 语义 ragged K/V 追加写入 paged KV cache（NHD/HND） | [docs/paged_kv_cache](docs/paged_kv_cache/README.md) |
| `reshape_and_cache_flash` | `reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping, swa_slot_mapping=None, k_scale=None, v_scale=None) -> None` | sglang/vLLM 语义 slot 映射写入（负 slot 跳过、可选 fp8 cache） | [docs/paged_kv_cache](docs/paged_kv_cache/README.md) |
| `merge_state` | `merge_state(v_a, s_a, v_b, s_b) -> (v_merged, s_merged)` | 合并两路注意力 `(V, S)` 状态（base-2 LSE，flashinfer 语义） | [docs/merge_state](docs/merge_state/README.md) |
| `merge_state_in_place` | `merge_state_in_place(v, s, v_other, s_other, mask=None) -> None` | 原地合并注意力状态（支持 bool/int32/int64 mask 跳过行） | [docs/merge_state](docs/merge_state/README.md) |
| `merge_states` | `merge_states(v, s) -> (v_merged, s_merged)` | 沿 K 维合并多路注意力状态（`(S,K,H,D)`） | [docs/merge_state](docs/merge_state/README.md) |
| `patch_embed` | `patch_embed(x, weight, bias=None) -> y` | 视觉 patch embedding（展平 patches / 2-D 图像） | [docs/patch_embed](docs/patch_embed/README.md) |
| `bilinear_pos_embed` | `bilinear_pos_embed(pos_weight, indices, weights) -> y` | 双线性位置编码 gather | [docs/bilinear_pos_embed](docs/bilinear_pos_embed/README.md) |
| `masked_scatter` | `masked_scatter(input, mask, source) -> y` | 按行掩码注入 source 行 | [docs/masked_scatter](docs/masked_scatter/README.md) |
| `deepstack_add` | `deepstack_add(hidden_states, mask, visual_embeds, inplace=False) -> y` | DeepStack 特征注入视觉 token | [docs/deepstack_add](docs/deepstack_add/README.md) |
| `mrope_cos_sin` | `mrope_cos_sin(position_ids, inv_freq, mrope_section, attention_scaling=1.0) -> (cos, sin)` | 3-D interleaved M-RoPE cos/sin | [docs/mrope_cos_sin](docs/mrope_cos_sin/README.md) |
| `vision_rope_cos_sin` | `vision_rope_cos_sin(position_ids, inv_freq, attention_scaling=1.0) -> (cos, sin)` | 视觉塔轴向 2-D RoPE cos/sin | [docs/vision_rope_cos_sin](docs/vision_rope_cos_sin/README.md) |
| `pack_rows` | `pack_rows(x, mask) -> (packed, index, cu_seqlens)` | 变长行打包 | [docs/pack_rows](docs/pack_rows/README.md) |
| `unpad` | `unpad(packed, index, padded_shape) -> padded` | 变长行还原（`pack_rows` 逆操作） | [docs/pack_rows](docs/pack_rows/README.md) |
| `cu_seqlens_from_grid` | `cu_seqlens_from_grid(grid_thw) -> cu_seqlens` | 视觉 patch 网格 `(t,h,w)` → 每帧 `cu_seqlens` | [docs/cu_seqlens_from_grid](docs/cu_seqlens_from_grid/README.md) |
| `masked_embedding_lookup` | `masked_embedding_lookup(weight, indices, mask, source) -> y` | 融合 embedding 查表 + 视觉 token 注入 | [docs/masked_embedding_lookup](docs/masked_embedding_lookup/README.md) |
| `sinusoidal_time_embed` | `sinusoidal_time_embed(time, dimension, *, min_period=4e-3, max_period=4.0) -> emb` | pi0.5 时间嵌入 | [docs/sinusoidal_time_embed](docs/sinusoidal_time_embed/README.md) |
| `flow_update` | `flow_update(x, v, dt) -> y` | flow-matching Euler 步 `x + dt * v` | [docs/flow_update](docs/flow_update/README.md) |

## 编译与运行

在仓库根目录运行 Python 即可导入 `tinyops`，首次调用算子（或运行测试）时会自动用 `torch.utils.cpp_extension.load` + ninja 编译扩展（产物在 `build/`，后续增量构建）；修改 C++/CUDA 源码后自动重编，切换编译器或 CUDA 版本后若报错删除 `build/` 即可。如需在任意工作目录导入：`pip install -e . --no-build-isolation --no-deps`。

- 要求：CUDA 版 PyTorch、版本匹配的 CUDA Toolkit（`nvcc`）、`ninja`、C++17 编译器（Windows 用 VS 2022 MSVC / Ubuntu 用 `g++`）
- 可选：`pytest`、`matplotlib`（benchmark 绘图）、CUTLASS（`linear` / `linear_w8a8` 后端，缺失时回退 naive kernel）
- 默认编译 `sm_80 / sm_86 / sm_120`，可用 `TORCH_CUDA_ARCH_LIST` 覆盖（如 `"8.6+PTX"`）
- Windows / Ubuntu 详细步骤见 [docs/details.md](docs/details.md#平台编译细节)

## 测试

```bash
python -m pytest -q
```

共 8505 个用例（各算子明细见 [docs/details.md](docs/details.md#测试用例分布)），覆盖 3 种 dtype × CPU/CUDA × 多 shape、极值与非法输入校验、CUDA Graph capture/replay、非默认 stream 与显式 `stream=` 参数。

## 目录结构

```
tinyops/
├── csrc/
│   ├── include/tinyops/   # 公共头文件（算子声明 / 激活 / 归约 traits / AWQ 辅助）
│   ├── ops/               # 各算子 C++/CUDA 实现（新增 *.cu 自动参与构建）
│   └── tinyops.cpp        # TORCH_LIBRARY 算子注册
├── tinyops/
│   ├── _ext.py            # 扩展编译加载（ninja 增量构建、平台/架构适配）
│   └── ops/               # Python 封装
├── tests/                 # pytest 测试
├── benchmark/             # 性能测试脚本、结果表与图表（每算子一个子目录）
├── 3rdparty/cutlass/      # 可选 CUTLASS 源码（linear 的 CUDA GEMM 后端）
└── docs/                  # 算子文档、详细说明与规划
    ├── details.md         # 实现说明 / 完整示例 / 编译细节 / 测试分布 / 完整目录结构
    └── roadmap.md         # pi0.5 算子优先级与 hpc-ops / phyai 规划算子清单
```

## 参考与致谢

部分算子的接口与数值语义对齐以下开源项目（仅用于语义对照，非运行时依赖）：

- [SGLang](https://github.com/sgl-project/sglang)：mHC（`hyperconnection` / `hc_combine_norm`）、`reshape_and_cache_flash` slot 写入、Qwen4 融合算子语义
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer)：paged KV cache 追加、`merge_state`（base-2 LSE）、RMSNorm / 门控激活融合算子语义
- [vLLM](https://github.com/vllm-project/vllm)：`moe_align_block_size` MoE 分块布局与 AWQ 打包顺序约定
- [AutoAWQ](https://github.com/casper-hansen/AutoAWQ)：AWQ int4 打包 / 量化格式
- [CUTLASS](https://github.com/NVIDIA/cutlass)：`linear` / `linear_w8a8` 的 int8 Tensor Core GEMM 后端（`3rdparty/cutlass/`）
- [seppia](https://github.com/sfumato-ai/seppia)：Qwen4 单卡专家缓存 / spill MoE / DFlash2 相关算子语义
- [kernel-skills](https://github.com/tensormux/kernel-skills)：CUDA / Triton / 量化 kernel 编写、优化、调试与移植的 agent skill 集合，本地副本位于 `.agents/skills/`（按 skill 名平铺）
- [PyTorch](https://github.com/pytorch/pytorch)：`TORCH_LIBRARY` 自定义算子扩展与 CUDA Graph 基础设施

## 新增算子

1. 在 `csrc/ops/` 下新增 `<op>.cu`，实现 kernel 与入口函数，并在 `csrc/include/tinyops/ops.h` 中声明；
2. 在 `csrc/tinyops.cpp` 中注册 schema 与 CPU/CUDA 实现；
3. 在 `tinyops/ops/<op>.py` 添加 Python 封装并在 `tinyops/ops/__init__.py`、`tinyops/__init__.py` 导出；
4. 在 `tests/` 添加测试，在 `docs/<op>/` 添加 README，在 `benchmark/<op>/` 添加 benchmark 脚本与结果。
