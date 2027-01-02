/*!
 * \file tinyops/tinyops.cpp
 * \brief Registers tinyops operators into the ``torch.ops.tinyops`` namespace.
 */
#include <torch/library.h>

#include "tinyops/ops.h"

namespace {
// Schema adapter: the registered schema takes a single tensor while the
// internal implementation also carries the log_softmax flag.
torch::Tensor SoftmaxOp(const torch::Tensor& x) { return tinyops::Softmax(x, false); }
}  // namespace

TORCH_LIBRARY(tinyops, m) {
  // SiLU (swish) activation: y = x * sigmoid(x) = x / (1 + exp(-x))
  m.def("silu(Tensor x) -> Tensor");
  // Exact GELU activation: y = 0.5 * x * (1 + erf(x / sqrt(2)))
  m.def("gelu(Tensor x) -> Tensor");
  // Tanh-approximate GELU activation: y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))
  m.def("gelu_tanh(Tensor x) -> Tensor");
  // Gated activation: y = act(x[..., :N]) * x[..., N:], act in {silu, gelu, gelu_tanh}
  m.def("gated_activation(Tensor x, str activation) -> Tensor");
  // Gated GELU (exact) and gated GELU (tanh approximation)
  m.def("gelu_and_mul(Tensor x) -> Tensor");
  m.def("gelu_tanh_and_mul(Tensor x) -> Tensor");
  // Separate-input SwiGLU: y = silu(gate) * up
  m.def("silu_and_mul(Tensor gate, Tensor up) -> Tensor");
  // Embedding lookup: out[..., :] = weight[indices[..., :], :]
  m.def("embedding(Tensor weight, Tensor indices) -> Tensor");
  // Gated RMSNorm: y = rmsnorm(x, weight, eps) * silu(gate)
  m.def("rmsnorm_silu_mul(Tensor x, Tensor gate, Tensor weight, float eps) -> Tensor");
  // Fused gated RMSNorm + per-token int8 quantization: returns (q int8, scale fp32)
  m.def("rmsnorm_silu_mul_quant(Tensor x, Tensor gate, Tensor weight, float eps) "
        "-> (Tensor, Tensor)");
  // L2 normalization over the last dim: y = x * rsqrt(sum(x^2) + eps)
  m.def("l2_norm(Tensor x, float eps) -> Tensor");
  // Depthwise causal Conv1d + activation + 3-way split: returns (q, k, v)
  m.def("causal_conv(Tensor x, Tensor weight, int[] split_sizes, str activation, "
        "Tensor? cu_seqlens=None, int dilation=1) -> Tensor[]");
  // Incremental single-token causal Conv1d decode with in-place conv state
  m.def("causal_conv_decode(Tensor x, Tensor conv_state, Tensor weight, int[] split_sizes, "
        "str activation, Tensor? state_indices=None, int dilation=1) -> Tensor[]");
  // Sigmoid output gate: y = x * sigmoid(gate)
  m.def("sigmoid_gate_mul(Tensor x, Tensor gate) -> Tensor");
  // Fused sigmoid output gating + per-token int8 quantization: returns (q int8, scale fp32)
  m.def("sigmoid_gate_mul_quant(Tensor x, Tensor gate) -> (Tensor, Tensor)");
  // Gated residual: y = residual + out * gate (broadcastable)
  m.def("gated_residual(Tensor residual, Tensor out, Tensor gate) -> Tensor");
  // RMSNorm over the last dim: y = x * rsqrt(mean(x^2) + eps) * weight
  m.def("rmsnorm(Tensor x, Tensor weight, float eps) -> Tensor");
  // Gemma RMSNorm: y = x * rsqrt(mean(x^2) + eps) * (1 + weight)
  m.def("gemma_rmsnorm(Tensor x, Tensor weight, float eps) -> Tensor");
  // Grouped Gemma RMSNorm: per-(token, group_size) variance, shared 1-D weight
  m.def("grouped_gemma_rmsnorm(Tensor x, Tensor weight, int group_size, float eps) -> Tensor");
  // Qwen4 mHC low-rank mix: down -> silu(/hc) -> up -> sigmoid -> hc-stream average
  m.def("hc_mix(Tensor x, Tensor w_down, Tensor w_up, int hc) -> Tensor");
  // mHC gated-residual combine: out = residual + 2*sigmoid(normed @ inject^T / hc) * block
  m.def("hc_combine(Tensor block_output, Tensor residual, Tensor normed_residual, "
        "Tensor inject_weight, int hc) -> Tensor");
  // Fused mHC combine + per-branch GemmaRMSNorm: returns (combined, normalized)
  m.def("hc_combine_norm(Tensor block_output, Tensor residual, Tensor normed_residual, "
        "Tensor inject_weight, Tensor norm_weight, int hc, float eps) -> (Tensor, Tensor)");
  // Fused mHC head: RMSNorm + Linear + sigmoid gate + weighted stream sum
  m.def("fused_hc_head(Tensor x, Tensor hc_fn, Tensor hc_scale, Tensor hc_base, "
        "float norm_eps, float hc_eps, bool eps_outside_sqrt=False) -> Tensor");
  // Qwen4 PLE n-gram hash: 3-token context x 16 heads -> int64 ids
  m.def("qwen4_ngram_hash(Tensor contexts, Tensor multipliers, Tensor vocab_sizes, "
        "Tensor offsets, int eos_token_id) -> Tensor");
  // Qwen4 PLE gated value: gate (T, hc, 1) * value (T, H) -> (T, hc, H)
  m.def("qwen4_gate_value(Tensor gate, Tensor value) -> Tensor");
  // Qwen4 PLE gate reduce: key/query (T, hc, H) dot gate * value (T, H) -> (T, hc, H)
  m.def("qwen4_gate_reduce(Tensor key, Tensor query, Tensor value) -> Tensor");
  // Qwen4 PLE n-gram embedding gather + scale + flatten (TP shard masking)
  m.def("ngram_embedding_gather(Tensor weight, Tensor ids, int vocab_start, int vocab_end, "
        "float weight_scale) -> Tensor");
  // Qwen4 PLE short-conv state preparation and slot advance
  m.def("short_conv_state(Tensor state, Tensor state_indices, Tensor x) -> Tensor");
  // Qwen4 PLE packed varlen dilated depthwise causal conv + state writeback
  m.def("short_conv_varlen(Tensor x, Tensor weight, Tensor state, Tensor state_indices, "
        "Tensor query_start_loc, Tensor req_indices, Tensor token_offsets, int dilation, "
        "str activation, Tensor? track_indices=None, Tensor? track_offsets=None) -> Tensor");
  // Qwen4 PLE MTP verify conv + residual + intermediate state windows
  m.def("short_conv_verify(Tensor x, Tensor residual, Tensor weight, Tensor state, "
        "Tensor state_indices, Tensor valid, int width, int dilation, str activation, "
        "Tensor? intermediate=None, Tensor? intermediate_state_indices=None) -> Tensor");
  // Fused residual add + Gemma RMSNorm: returns (residual_out, normed)
  m.def("add_gemma_rmsnorm(Tensor x, Tensor residual, Tensor weight, float eps, "
        "bool inplace=False) -> (Tensor, Tensor)");
  // Fused Gemma RMSNorm + per-token int8 quantization: returns (q int8, scale fp32)
  m.def("gemma_rmsnorm_quant(Tensor x, Tensor weight, float eps) -> (Tensor, Tensor)");
  // Fused residual add + Gemma RMSNorm + per-token int8 quantize:
  // returns (residual_out, q int8, scale fp32)
  m.def("add_gemma_rmsnorm_quant(Tensor x, Tensor residual, Tensor weight, float eps, "
        "bool inplace=False) -> (Tensor, Tensor, Tensor)");
  // LayerNorm over the last dim: y = (x - mean) * rsqrt(var + eps) * weight + bias
  m.def("layernorm(Tensor x, Tensor weight, Tensor bias, float eps) -> Tensor");
  // AdaRMSNorm: modulation -> (scale, shift, gate); returns (out, gate)
  m.def("adarmsnorm(Tensor x, Tensor modulation, float eps) -> (Tensor, Tensor)");
  // NeoX rotate-half RoPE on Q/K with precomputed cos/sin
  m.def("apply_rope(Tensor q, Tensor k, Tensor cos, Tensor sin) -> (Tensor, Tensor)");
  // Linear layer: y = x @ weight^T + bias
  m.def("linear(Tensor x, Tensor weight, Tensor? bias) -> Tensor");
  // GQA attention prefill (padded & ragged, optional paged-KV prefix / split-K)
  m.def("attention_prefill(Tensor q, Tensor k, Tensor v, bool is_causal, float sm_scale, "
        "Tensor? cu_seqlens_q, Tensor? cu_seqlens_k, Tensor? sink=None, "
        "Tensor? k_cache=None, Tensor? v_cache=None, Tensor? block_tables=None, "
        "Tensor? prefix_lens=None, int kv_splits=0) -> Tensor");
  // Gated DeltaNet core: returns [out] or [out, final_state]
  m.def("attention_gdn(Tensor q, Tensor k, Tensor v, Tensor a, Tensor b, Tensor a_log, "
        "Tensor dt_bias, float scale, bool use_qk_l2norm, float l2norm_eps, "
        "Tensor? initial_state, Tensor? output_state, Tensor? cu_seqlens, "
        "Tensor? state_indices, Tensor? output_state_indices) -> Tensor[]");
  // Vision patch embedding (non-overlapping Conv3d/Conv2d -> flatten + GEMM + bias)
  m.def("patch_embed(Tensor x, Tensor weight, Tensor? bias) -> Tensor");
  // Bilinear position-embedding gather: weighted sum of 4 corner rows
  m.def("bilinear_pos_embed(Tensor pos_weight, Tensor indices, Tensor weights) -> Tensor");
  // Row-masked scatter (vision token injection)
  m.def("masked_scatter(Tensor input, Tensor mask, Tensor source) -> Tensor");
  // DeepStack masked add onto visual-token positions
  m.def("deepstack_add(Tensor hidden_states, Tensor mask, Tensor visual_embeds, "
        "bool inplace=False) -> Tensor");
  // Interleaved 3-D M-RoPE cos/sin generation
  m.def("mrope_cos_sin(Tensor position_ids, Tensor inv_freq, int[] mrope_section, "
        "float attention_scaling) -> (Tensor, Tensor)");
  // Axial 2-D vision RoPE cos/sin generation
  m.def("vision_rope_cos_sin(Tensor position_ids, Tensor inv_freq, float attention_scaling) "
        "-> (Tensor, Tensor)");
  // Varlen row packing / restoring
  m.def("pack_rows(Tensor x, Tensor mask) -> (Tensor, Tensor, Tensor)");
  m.def("unpad(Tensor packed, Tensor index, int[] padded_shape) -> Tensor");
  // Per-frame cu_seqlens from a (t, h, w) patch grid
  m.def("cu_seqlens_from_grid(Tensor grid_thw) -> Tensor");
  // Paged-KV GQA decode attention (split-K, CUDA Graph compatible)
  m.def("attention_decode(Tensor q, Tensor k_cache, Tensor v_cache, Tensor block_table, "
        "Tensor seq_lens, float sm_scale, Tensor? k_new=None, Tensor? v_new=None, "
        "Tensor? sink=None) -> Tensor");
  // Batched scatter write of per-layer K/V tokens into paged KV caches (one kernel)
  m.def("paged_kv_write(Tensor k_cache, Tensor v_cache, Tensor[] ks, Tensor[] vs, "
        "int[] layer_ids, Tensor block_ids, Tensor offsets) -> ()");
  // Fused embedding lookup + masked visual-token injection
  m.def("masked_embedding_lookup(Tensor weight, Tensor indices, Tensor mask, Tensor source) "
        "-> Tensor");
  // Sinusoidal timestep embedding for flow matching (pi0.5)
  m.def("sinusoidal_time_embed(Tensor time, int dimension, float min_period, "
        "float max_period) -> Tensor");
  // Flow-matching Euler update: y = x + dt * v
  m.def("flow_update(Tensor x, Tensor v, float dt) -> Tensor");
  // Symmetric per-token int8 quantization: returns (q int8, scale fp32)
  m.def("quantize_per_token(Tensor x) -> (Tensor, Tensor)");
  // Symmetric per-channel (per-output-row) int8 weight quantization
  m.def("quantize_per_channel(Tensor w) -> (Tensor, Tensor)");
  // Dequantize int8: y = q * scale (per-row or scalar scale)
  m.def("dequantize(Tensor q, Tensor scale, ScalarType? out_dtype=None) -> Tensor");
  // Fused SwiGLU + per-token int8 quantization: returns (q int8, scale fp32)
  m.def("silu_and_mul_quant(Tensor gate, Tensor up) -> (Tensor, Tensor)");
  m.def("silu_and_mul_quant_split(Tensor gate_up, int inter) -> (Tensor, Tensor)");
  m.def("linear_w8a8_swiglu_quant(Tensor x, Tensor wq, Tensor ws, Tensor sw, Tensor max_buf, Tensor counter, int inter) -> (Tensor, Tensor)");
  // Fused MoE epilogue: routed sum (assignment order) + shared expert gate + add
  m.def("moe_finalize_shared(Tensor down, Tensor topk_weights, Tensor shared, Tensor x, "
        "Tensor gate_w, int topk, int num_tokens) -> Tensor");
  // Paged KV scatter write from token positions (optional seq_lens fill)
  m.def("kv_cache_write_pos(Tensor k, Tensor v, Tensor k_cache, Tensor v_cache, "
        "Tensor positions, int block_size, Tensor? seq_lens=None, int seq_len=-1) -> ()");
  // DFlash2 draft fused helpers
  m.def("dflash2_grouped_conv(Tensor x, Tensor delta, Tensor base, int num_groups, "
        "int group_size, int taps, int delta_offset=0) -> Tensor");
  m.def("dflash2_conv_add_norm(Tensor x, Tensor delta, Tensor base, Tensor residual, "
        "Tensor norm_weight, int num_groups, int group_size, int taps, float eps, "
        "int delta_offset=0) -> (Tensor, Tensor)");
  m.def("dflash2_selector_walk(Tensor unary, Tensor cand_ids, Tensor h_sel, Tensor pred_q, "
        "Tensor pred_scale, Tensor succ_q, Tensor succ_scale, Tensor anchor) -> Tensor");
  m.def("dflash2_block_write_kv(Tensor k_cache, Tensor v_cache, Tensor k_blk, Tensor v_blk, "
        "Tensor prefix_t) -> ()");
  // Batched contiguous tensor copy in one kernel
  m.def("batch_copy(Tensor[] dst, Tensor[] src) -> ()");
  // W8A8 int8 linear: y = (x_q @ w_q^T) dequantized per token / per channel
  m.def("linear_w8a8(Tensor x_q, Tensor x_scale, Tensor w_q, Tensor w_scale, "
        "Tensor? bias, ScalarType? out_dtype=None, Tensor? out=None) -> Tensor");
  // AWQ int4 pack / unpack (AWQ nibble order)
  m.def("pack_int4(Tensor x) -> Tensor");
  m.def("unpack_int4(Tensor packed) -> Tensor");
  // Quantize (N, K) weight into AWQ format: returns (qweight, scales, qzeros)
  m.def("quantize_awq_weight(Tensor w, int group_size=128, bool symmetric=False) "
        "-> (Tensor, Tensor, Tensor)");
  // Dequantize AWQ int4 weights: out[k, n] = (q - zp) * scale
  m.def("awq_dequantize(Tensor qweight, Tensor scales, Tensor qzeros) -> Tensor");
  // CPU W4A8 AWQ GEMV over transposed host weights: y[m, n] = scale[n] * sum_k x[m, k] * (q[n, k] - 8)
  m.def("awq_gemv_cpu(Tensor x, Tensor qweight_t, Tensor scales) -> Tensor");
  // Fused CPU MoE expert: gate_up -> silu*mul -> down -> weighted scatter-add
  m.def("awq_moe_cpu(Tensor x, Tensor gate_up_qweight_t, Tensor gate_up_scales, "
        "Tensor down_qweight_t, Tensor down_scales, Tensor token_ids, Tensor expert_ids, "
        "Tensor weights) -> Tensor");
  // Per-assignment CPU MoE expert outputs: (A, hidden) float32
  m.def("awq_moe_cpu_assign(Tensor x, Tensor gate_up_qweight_t, Tensor gate_up_scales, "
        "Tensor down_qweight_t, Tensor down_scales, Tensor token_ids, Tensor expert_ids) -> Tensor");
  // Fused hybrid CPU+GPU MoE reduction (hot GPU outputs + cold CPU experts)
  m.def("awq_moe_hybrid_cpu(Tensor hot_assign, Tensor x, Tensor gate_up_qweight_t, "
        "Tensor gate_up_scales, Tensor down_qweight_t, Tensor down_scales, Tensor expert_ids, "
        "Tensor weights, Tensor slot_of_id, Tensor hit_counts) -> Tensor");
  // GPU LRU slot cache for host-resident MoE experts
  m.def("moe_cache_remap(Tensor ids, Tensor expert_slot, Tensor slot_expert, Tensor slot_stamp, "
        "Tensor ctl, Tensor job_expert, Tensor job_slot, Tensor? stats=None) -> Tensor");
  m.def("moe_cache_fill(Tensor host_gate_up_qweight, Tensor host_gate_up_scales, "
        "Tensor host_down_qweight, Tensor host_down_scales, Tensor gate_up_qweight, "
        "Tensor gate_up_scales, Tensor down_qweight, Tensor down_scales, Tensor job_expert, "
        "Tensor job_slot, Tensor ctl, int plane_mask=3) -> ()");
  // Spill MoE: async CPU off-card experts over a pinned-host ring
  m.def("spill_moe_register(Tensor host_gate_up_qweight, Tensor host_gate_up_scales, "
        "Tensor host_down_qweight, Tensor host_down_scales, Tensor ids_host, Tensor x_host, "
        "Tensor w_host, Tensor assign_host, int hidden, int inter, int topk, int max_rows) -> int");
  m.def("spill_moe_ring(int token, Tensor ids, Tensor x, Tensor weights, Tensor slot_table, "
        "Tensor mapped_out, Tensor weights_out, Tensor stats) -> ()");
  m.def("spill_moe_finalize(Tensor down, Tensor weights, Tensor orig_weights, Tensor shared, "
        "Tensor x, Tensor gate_w, int token, int topk, int num_tokens) -> Tensor");
  // Symmetric per-token per-group int8 quantization: returns (q int8, scale fp32)
  m.def("quantize_per_token_group_int8(Tensor x, int group_size=128) -> (Tensor, Tensor)");
  // W4A16 AWQ linear: y = x @ dequant(qweight, scales, qzeros)^T + bias
  m.def("linear_w4a16(Tensor x, Tensor qweight, Tensor scales, Tensor qzeros, "
        "Tensor? bias, ScalarType? out_dtype=None) -> Tensor");
  // W4A8 AWQ linear: int4 weight unpacked to int8, int8 Tensor Core + group scaling
  m.def("linear_w4a8(Tensor x_q, Tensor x_scale, Tensor qweight, Tensor w_scales, "
        "Tensor w_qzeros, Tensor? bias, ScalarType? out_dtype=None) -> Tensor");
  // MoE router top-k: softmax over experts then top-k (renormalized when normalize)
  m.def("topk_softmax(Tensor logits, int k, bool normalize=True) -> (Tensor, Tensor)");
  // Shared-expert sigmoid gate: y = out * sigmoid(x @ weight)
  m.def("shared_expert_gate(Tensor x, Tensor weight, Tensor out) -> Tensor");
  // MoE expert block alignment: returns (sorted_token_ids, expert_ids, num_tokens_post_pad)
  m.def("moe_align_block_size(Tensor topk_ids, int num_experts, int block_size=16) "
        "-> (Tensor, Tensor, Tensor)");
  // Gather token rows into the padded expert order (padding rows zero-filled)
  m.def("moe_permute(Tensor x, Tensor sorted_token_ids, int topk) -> Tensor");
  // Grouped expert GEMM: per-block expert GEMM y = x @ weight[expert]^T + bias[expert]
  m.def("grouped_gemm(Tensor x, Tensor weight, Tensor expert_ids, int block_m, "
        "Tensor? bias=None, Tensor? num_rows=None) -> Tensor");
  // Weighted unpermute-sum of expert outputs back to token order
  m.def("moe_sum_reduce(Tensor x, Tensor topk_weights, Tensor sorted_token_ids, int topk, "
        "int num_tokens) -> Tensor");
  // Weighted sum over the top-k dimension: out[..., h] = sum_j weights[..., j] * x[..., j, h]
  m.def("moe_topk_sum(Tensor x, Tensor weights) -> Tensor");
  // Quantized W8A8 grouped expert GEMM (int8 Tensor Core + per-token/per-channel dequant)
  m.def("grouped_gemm_w8a8(Tensor x_q, Tensor x_scale, Tensor w_q, Tensor w_scale, "
        "Tensor expert_ids, int block_m, Tensor? bias=None, Tensor? num_rows=None, "
        "ScalarType? out_dtype=None) -> Tensor");
  // Quantized AWQ W4A8 grouped expert GEMM (int4 unpacked to int8, group scaling)
  m.def("grouped_gemm_w4a8(Tensor x_q, Tensor x_scale, Tensor qweight, Tensor w_scales, "
        "Tensor w_qzeros, Tensor expert_ids, int block_m, Tensor? bias=None, "
        "Tensor? num_rows=None, ScalarType? out_dtype=None) -> Tensor");
  // Fused MoE router gate: scoring + bias + grouped top-k + renorm / scaling
  m.def("moe_fused_gate(Tensor scores, int topk, Tensor? bias=None, str scoring_func=\"softmax\", "
        "bool normalize=True, float routed_scaling_factor=1.0, int num_expert_group=1, "
        "int topk_group=1) -> (Tensor, Tensor)");
  // Small-M router logits GEMV: y = x @ weight^T (fp32 output)
  m.def("router_gemv(Tensor x, Tensor weight) -> Tensor");
  // Fused expert token permutation + symmetric int8 quantization
  m.def("moe_permute_quant(Tensor x, Tensor sorted_token_ids, int topk, int group_size=0) "
        "-> (Tensor, Tensor)");
  // Grouped AWQ W4A16 expert GEMM (int4 dequantized to fp16/bf16, Tensor Core)
  m.def("grouped_gemm_w4a16(Tensor x, Tensor qweight, Tensor scales, Tensor qzeros, "
        "Tensor expert_ids, int block_m, Tensor? bias=None, Tensor? num_rows=None, "
        "ScalarType? out_dtype=None) -> Tensor");
  // Fused MoE experts forward: permute + gate_up + silu_and_mul + down + weighted sum
  m.def("fused_experts(Tensor hidden, Tensor w13, Tensor w2, Tensor topk_weights, "
        "Tensor topk_ids, int block_m=64) -> Tensor");
  // Fused residual add + RMSNorm / QK RMSNorm + RoPE
  m.def("fused_add_rmsnorm(Tensor x, Tensor residual, Tensor weight, float eps=1e-6) "
        "-> (Tensor, Tensor)");
  m.def("fused_qk_norm_rope(Tensor q, Tensor k, Tensor q_weight, Tensor k_weight, "
        "Tensor cos_sin_cache, Tensor positions, float eps=1e-6, bool is_neox_style=True, "
        "int rotary_dim=0) -> (Tensor, Tensor)");
  m.def("fused_qk_norm_rope_append_paged_kv_cache(Tensor q, Tensor k, Tensor v, "
        "Tensor q_weight, Tensor k_weight, Tensor cos_sin_cache, Tensor positions, "
        "Tensor batch_indices, Tensor k_cache, Tensor v_cache, Tensor kv_indices, "
        "Tensor kv_indptr, Tensor kv_last_page_len, float eps=1e-6, "
        "bool is_neox_style=True, int rotary_dim=0, int kv_layout=0) -> Tensor");
  m.def("apply_rope_inplace_with_kvcache(Tensor q, Tensor k, Tensor v, "
        "Tensor k_cache, Tensor v_cache, Tensor cos_sin_cache, Tensor positions, "
        "Tensor out_loc, bool is_neox=True, int rope_dim=0) -> ()");
  m.def("fused_qk_rope_reshape_and_cache(Tensor q, Tensor k, Tensor v, "
        "Tensor key_cache, Tensor value_cache, Tensor slot_mapping, Tensor positions, "
        "Tensor cos_sin, float k_scale=1.0, float v_scale=1.0, bool is_neox=True, "
        "bool flash_layout=True, int rotary_dim=0, Tensor? offs=None) -> (Tensor, Tensor)");
  m.def("fused_rmsnorm_silu(Tensor x, Tensor weight, float eps=1e-6) -> Tensor");
  m.def("rmsnorm_sigmoid_gate(Tensor x, Tensor gate, float eps=1e-5) -> Tensor");
  m.def("gated_residual_rmsnorm(Tensor branch, Tensor residual, Tensor? weight, Tensor alpha, "
        "Tensor beta, float eps=1e-6, float gain_center=0.0) -> Tensor");
  // Logits post-processing and sampling pipeline
  m.def("softmax(Tensor x) -> Tensor");
  m.def("log_softmax(Tensor x) -> Tensor");
  m.def("argmax(Tensor x) -> Tensor");
  m.def("top_k(Tensor x, int k) -> (Tensor, Tensor)");
  m.def("top_k_renorm_probs(Tensor probs, int topk) -> Tensor");
  m.def("top_p_renorm_probs(Tensor probs, float topp) -> Tensor");
  m.def("min_p_renorm_prob(Tensor probs, float min_p) -> Tensor");
  m.def("sampling_from_probs(Tensor probs, Tensor uniform_samples) -> Tensor");
  m.def("sampling_from_logits(Tensor logits, Tensor uniform_samples, float temperature=1.0) "
        "-> Tensor");
  m.def("row_logsumexp(Tensor x) -> (Tensor, Tensor)");
  m.def("chain_speculative_sampling(Tensor draft_probs, Tensor draft_token_ids, "
        "Tensor target_probs, Tensor uniform_samples) -> (Tensor, Tensor, Tensor)");
  // Merge partial attention (V, S) states (flashinfer base-2 LSE semantics)
  m.def("merge_state(Tensor v_a, Tensor s_a, Tensor v_b, Tensor s_b) -> (Tensor, Tensor)");
  m.def("merge_state_in_place(Tensor v, Tensor s, Tensor v_other, Tensor s_other, "
        "Tensor? mask=None) -> ()");
  m.def("merge_states(Tensor v, Tensor s) -> (Tensor, Tensor)");
  // Paged KV cache writes (flashinfer / sglang compatible)
  m.def("append_paged_kv_cache(Tensor append_key, Tensor append_value, "
        "Tensor batch_indices, Tensor positions, Tensor k_cache, Tensor v_cache, "
        "Tensor kv_indices, Tensor kv_indptr, Tensor kv_last_page_len, "
        "int kv_layout=0) -> ()");
  m.def("reshape_and_cache_flash(Tensor key, Tensor value, Tensor key_cache, "
        "Tensor value_cache, Tensor slot_mapping, Tensor? swa_slot_mapping=None, "
        "float k_scale=1.0, float v_scale=1.0) -> ()");
  // QSA indexer Q prep: GemmaRMSNorm + M-RoPE + raw-K / position store
  m.def("qsa_index_q_norm_rope_store(Tensor qk, Tensor positions, Tensor cos_sin_cache, "
        "Tensor axis_map, Tensor weight, Tensor cache_loc, Tensor key_state_buffer, "
        "Tensor rope_position_buffer, int num_q_heads, int rotary_dim, float eps, "
        "bool is_neox_style, int? q_heads_padded=None, ScalarType? out_dtype=None) -> Tensor");
  // QSA indexer K compression: group mean + GemmaRMSNorm + M-RoPE + cache store
  m.def("qsa_index_k_compress_store(Tensor key_state_buffer, Tensor group_locs, "
        "Tensor rope_position_buffer, Tensor cos_sin_cache, Tensor axis_map, Tensor weight, "
        "Tensor write_locs, Tensor compressed_k_buffer, int compress_ratio, int rotary_dim, "
        "float eps, bool is_neox_style) -> ()");
  // QSA MQA indexer logits (packed varlen / request-relative / paged decode)
  m.def("qsa_mqa_logits(Tensor q, Tensor k, Tensor row_starts, Tensor row_ends, "
        "float score_scale=-1.0) -> Tensor");
  m.def("qsa_mqa_logits_relative(Tensor q, Tensor k, Tensor row_starts, Tensor row_ends, "
        "int width, float score_scale=-1.0) -> Tensor");
  m.def("qsa_mqa_logits_decode(Tensor q, Tensor k_cache, Tensor page_table, "
        "Tensor context_lens, int max_model_len, float score_scale=-1.0) -> Tensor");
  // QSA block top-k over row logits
  m.def("qsa_topk(Tensor logits, Tensor row_starts, Tensor row_ends, int topk) -> Tensor");
  // Expand compressed block indices to logical token indices
  m.def("expand_qsa_block_indices(Tensor block_indices, Tensor query_positions, "
        "Tensor sequence_lengths, int compress_ratio, int token_topk) -> Tensor");
  // Gather compressed key rows per sequence
  m.def("gather_qsa_compressed_keys(Tensor compressed, Tensor token_slot_table, "
        "Tensor cu_blocks, int total_blocks, int max_blocks, int compress_ratio) -> Tensor");
  // Pack selected prefill KV rows into contiguous scratch
  m.def("pack_qsa_prefill_kv(Tensor k, Tensor v, Tensor req_to_token, Tensor req_indices, "
        "Tensor cu_k, int total_k, int max_k, ScalarType? out_dtype=None) -> (Tensor, Tensor)");
  // Sparse GQA prefill / decode (decode also covers MTP verify rows)
  m.def("sparse_gqa_prefill(Tensor q, Tensor k, Tensor v, Tensor indices, Tensor cu_seqlens, "
        "float scale=-1.0) -> Tensor");
  m.def("sparse_gqa_decode(Tensor q, Tensor k_cache, Tensor v_cache, Tensor req_to_token, "
        "Tensor row_req_indices, Tensor indices, Tensor seq_lens, float scale=-1.0, "
        "int num_splits=0) -> Tensor");
  // Compressed-KV FP4 (E2M1 + block-16 E4M3 scale) fake quant / pack / dequant
  m.def("fake_quant_compressed_kv(Tensor x) -> Tensor");
  m.def("quantize_compressed_kv_fp4(Tensor x) -> (Tensor, Tensor)");
  m.def("dequant_compressed_kv_fp4(Tensor codes, Tensor scales, "
        "ScalarType? out_dtype=None) -> Tensor");
  // FP8 / MXFP8 quantization and scaled GEMM
  m.def("per_token_group_quant_fp8(Tensor x, int group_size, float eps=1e-10, "
        "bool scale_ue8m0=False) -> (Tensor, Tensor)");
  m.def("fp8_scaled_mm(Tensor x_q, Tensor x_scale, Tensor w_q, Tensor w_scale, "
        "Tensor? bias=None, ScalarType? out_dtype=None) -> Tensor");
  m.def("fp8_scaled_mm_quant(Tensor x, Tensor w_q, Tensor w_scale, "
        "Tensor? bias=None, ScalarType? out_dtype=None) -> Tensor");
  m.def("fp8_scaled_mm_quant_silu_mul(Tensor x, Tensor w_q, Tensor w_scale, "
        "Tensor? bias=None, ScalarType? out_dtype=None) -> Tensor");
  m.def("mxfp8_group_quant(Tensor x) -> (Tensor, Tensor)");
  m.def("mxfp8_dequantize(Tensor q, Tensor scale, ScalarType? out_dtype=None) -> Tensor");
  // Qwen4 fused operators
  m.def("fused_qk_gemma_rmsnorm_rope_gate(Tensor q_gate, Tensor k, Tensor q_weight, "
        "Tensor k_weight, Tensor cos_sin_cache, Tensor positions, float eps, int num_q_heads, "
        "int num_kv_heads, int head_dim, int rotary_dim, bool has_gate=True, "
        "Tensor? mrope_axis_map=None) -> Tensor[]");
  m.def("fused_hc_mix(Tensor x, Tensor norm_weight, Tensor w_down, Tensor w_up, int hc, "
        "float eps) -> (Tensor, Tensor)");
  m.def("hc_mix_int8(Tensor x, Tensor w_down_q, Tensor w_down_s, Tensor w_up_q, "
        "Tensor w_up_s, int hc) -> Tensor");
  m.def("fused_hc_mix_int8(Tensor x, Tensor norm_weight, Tensor w_down_q, Tensor w_down_s, "
        "Tensor w_up_q, Tensor w_up_s, int hc, float eps) -> (Tensor, Tensor)");
  m.def("rope_norm_store_kv(Tensor q, Tensor k, Tensor v, Tensor cos, Tensor sin, "
        "Tensor k_cache, Tensor v_cache, Tensor block_ids, Tensor offsets, "
        "Tensor? q_weight=None, Tensor? k_weight=None, float eps=1e-6, int qk_norm_policy=0, "
        "float k_scale=1.0, float v_scale=1.0) -> Tensor[]");
  m.def("fused_qkvzba_split_reshape_cat(Tensor mixed_qkvz, Tensor mixed_ba, "
        "int num_heads_qk, int num_heads_v, int head_qk, int head_v) -> Tensor[]");
  m.def("fused_sampler(Tensor logits, Tensor? penalty_mask=None, float repetition_penalty=0.0, "
        "float temperature=1.0, int topk=0, float topp=0.0, Tensor? gumbel_noise=None, "
        "int seed=0) -> Tensor");
}

TORCH_LIBRARY_IMPL(tinyops, CPU, m) {
  m.impl("silu", &tinyops::Silu);
  m.impl("gelu", &tinyops::Gelu);
  m.impl("gelu_tanh", &tinyops::GeluTanh);
  m.impl("gated_activation", &tinyops::GatedActivation);
  m.impl("gelu_and_mul", &tinyops::GeluAndMul);
  m.impl("gelu_tanh_and_mul", &tinyops::GeluTanhAndMul);
  m.impl("silu_and_mul", &tinyops::SiluAndMul);
  m.impl("embedding", &tinyops::Embedding);
  m.impl("rmsnorm_silu_mul", &tinyops::RmsNormSiluMul);
  m.impl("rmsnorm_silu_mul_quant", &tinyops::RmsNormSiluMulQuant);
  m.impl("l2_norm", &tinyops::L2Norm);
  m.impl("causal_conv", &tinyops::CausalConv);
  m.impl("causal_conv_decode", &tinyops::CausalConvDecode);
  m.impl("sigmoid_gate_mul", &tinyops::SigmoidGateMul);
  m.impl("sigmoid_gate_mul_quant", &tinyops::SigmoidGateMulQuant);
  m.impl("gated_residual", &tinyops::GatedResidual);
  m.impl("rmsnorm", &tinyops::RmsNorm);
  m.impl("gemma_rmsnorm", &tinyops::GemmaRmsNorm);
  m.impl("grouped_gemma_rmsnorm", &tinyops::GroupedGemmaRmsNorm);
  m.impl("hc_mix", &tinyops::HcMix);
  m.impl("hc_combine", &tinyops::HcCombine);
  m.impl("hc_combine_norm", &tinyops::HcCombineNorm);
  m.impl("fused_hc_head", &tinyops::FusedHcHead);
  m.impl("qwen4_ngram_hash", &tinyops::Qwen4NgramHash);
  m.impl("qwen4_gate_value", &tinyops::Qwen4GateValue);
  m.impl("qwen4_gate_reduce", &tinyops::Qwen4GateReduce);
  m.impl("ngram_embedding_gather", &tinyops::NgramEmbeddingGather);
  m.impl("short_conv_state", &tinyops::ShortConvState);
  m.impl("short_conv_varlen", &tinyops::ShortConvVarlen);
  m.impl("short_conv_verify", &tinyops::ShortConvVerify);
  m.impl("add_gemma_rmsnorm", &tinyops::AddGemmaRmsNorm);
  m.impl("gemma_rmsnorm_quant", &tinyops::GemmaRmsNormQuant);
  m.impl("add_gemma_rmsnorm_quant", &tinyops::AddGemmaRmsNormQuant);
  m.impl("layernorm", &tinyops::LayerNorm);
  m.impl("adarmsnorm", &tinyops::AdaRmsNorm);
  m.impl("apply_rope", &tinyops::ApplyRope);
  m.impl("attention_gdn", &tinyops::AttentionGdn);
  m.impl("linear", &tinyops::Linear);
  m.impl("attention_prefill", &tinyops::AttentionPrefill);
  m.impl("patch_embed", &tinyops::PatchEmbed);
  m.impl("bilinear_pos_embed", &tinyops::BilinearPosEmbed);
  m.impl("masked_scatter", &tinyops::MaskedScatter);
  m.impl("deepstack_add", &tinyops::DeepstackAdd);
  m.impl("mrope_cos_sin", &tinyops::MropeCosSin);
  m.impl("vision_rope_cos_sin", &tinyops::VisionRopeCosSin);
  m.impl("pack_rows", &tinyops::PackRows);
  m.impl("unpad", &tinyops::Unpad);
  m.impl("cu_seqlens_from_grid", &tinyops::CuSeqlensFromGrid);
  m.impl("attention_decode", &tinyops::AttentionDecode);
  m.impl("paged_kv_write", &tinyops::PagedKvWrite);
  m.impl("masked_embedding_lookup", &tinyops::MaskedEmbeddingLookup);
  m.impl("sinusoidal_time_embed", &tinyops::SinusoidalTimeEmbed);
  m.impl("flow_update", &tinyops::FlowUpdate);
  m.impl("quantize_per_token", &tinyops::QuantizePerToken);
  m.impl("quantize_per_channel", &tinyops::QuantizePerChannel);
  m.impl("dequantize", &tinyops::Dequantize);
  m.impl("silu_and_mul_quant", &tinyops::SiluAndMulQuant);
  m.impl("silu_and_mul_quant_split", &tinyops::SiluAndMulQuantSplit);
  m.impl("linear_w8a8_swiglu_quant", &tinyops::LinearW8A8SwigluQuant);
  m.impl("moe_finalize_shared", &tinyops::MoeFinalizeShared);
  m.impl("kv_cache_write_pos", &tinyops::KvCacheWritePos);
  m.impl("dflash2_grouped_conv", &tinyops::Dflash2GroupedConv);
  m.impl("dflash2_conv_add_norm", &tinyops::Dflash2ConvAddNorm);
  m.impl("dflash2_selector_walk", &tinyops::Dflash2SelectorWalk);
  m.impl("dflash2_block_write_kv", &tinyops::Dflash2BlockWriteKv);
  m.impl("batch_copy", &tinyops::BatchCopy);
  m.impl("linear_w8a8", &tinyops::LinearW8A8);
  m.impl("pack_int4", &tinyops::PackInt4);
  m.impl("unpack_int4", &tinyops::UnpackInt4);
  m.impl("quantize_awq_weight", &tinyops::QuantizeAwqWeight);
  m.impl("awq_dequantize", &tinyops::AwqDequantize);
  m.impl("awq_gemv_cpu", &tinyops::AwqGemvCpu);
  m.impl("awq_moe_cpu", &tinyops::AwqMoeCpu);
  m.impl("awq_moe_cpu_assign", &tinyops::AwqMoeCpuAssign);
  m.impl("awq_moe_hybrid_cpu", &tinyops::AwqMoeHybridCpu);
  m.impl("moe_cache_remap", &tinyops::MoeCacheRemap);
  m.impl("moe_cache_fill", &tinyops::MoeCacheFill);
  m.impl("spill_moe_register", &tinyops::SpillMoeRegister);
  m.impl("spill_moe_ring", &tinyops::SpillMoeRing);
  m.impl("spill_moe_finalize", &tinyops::SpillMoeFinalize);
  m.impl("quantize_per_token_group_int8", &tinyops::QuantizePerTokenGroupInt8);
  m.impl("linear_w4a16", &tinyops::LinearW4A16);
  m.impl("linear_w4a8", &tinyops::LinearW4A8);
  m.impl("topk_softmax", &tinyops::TopkSoftmax);
  m.impl("shared_expert_gate", &tinyops::SharedExpertGate);
  m.impl("moe_align_block_size", &tinyops::MoeAlignBlockSize);
  m.impl("moe_permute", &tinyops::MoePermute);
  m.impl("grouped_gemm", &tinyops::GroupedGemm);
  m.impl("moe_sum_reduce", &tinyops::MoeSumReduce);
  m.impl("moe_topk_sum", &tinyops::MoeTopkSum);
  m.impl("grouped_gemm_w8a8", &tinyops::GroupedGemmW8A8);
  m.impl("grouped_gemm_w4a8", &tinyops::GroupedGemmW4A8);
  m.impl("moe_fused_gate", &tinyops::MoeFusedGate);
  m.impl("router_gemv", &tinyops::RouterGemv);
  m.impl("moe_permute_quant", &tinyops::MoePermuteQuant);
  m.impl("grouped_gemm_w4a16", &tinyops::GroupedGemmW4A16);
  m.impl("fused_experts", &tinyops::FusedExperts);
  m.impl("fused_add_rmsnorm", &tinyops::FusedAddRmsnorm);
  m.impl("fused_qk_norm_rope", &tinyops::FusedQkNormRope);
  m.impl("fused_qk_norm_rope_append_paged_kv_cache",
         &tinyops::FusedQkNormRopeAppendPagedKvCache);
  m.impl("apply_rope_inplace_with_kvcache", &tinyops::ApplyRopeInplaceWithKvcache);
  m.impl("fused_qk_rope_reshape_and_cache", &tinyops::FusedQkRopeReshapeAndCache);
  m.impl("fused_rmsnorm_silu", &tinyops::FusedRmsnormSilu);
  m.impl("rmsnorm_sigmoid_gate", &tinyops::RmsnormSigmoidGate);
  m.impl("gated_residual_rmsnorm", &tinyops::GatedResidualRmsnorm);
  m.impl("softmax", &SoftmaxOp);
  m.impl("log_softmax", &tinyops::LogSoftmax);
  m.impl("argmax", &tinyops::Argmax);
  m.impl("top_k", &tinyops::TopK);
  m.impl("top_k_renorm_probs", &tinyops::TopKRenormProbs);
  m.impl("top_p_renorm_probs", &tinyops::TopPRenormProbs);
  m.impl("min_p_renorm_prob", &tinyops::MinPRenormProb);
  m.impl("sampling_from_probs", &tinyops::SamplingFromProbs);
  m.impl("sampling_from_logits", &tinyops::SamplingFromLogits);
  m.impl("row_logsumexp", &tinyops::RowLogsumexp);
  m.impl("chain_speculative_sampling", &tinyops::ChainSpeculativeSampling);
  m.impl("merge_state", &tinyops::MergeState);
  m.impl("merge_state_in_place", &tinyops::MergeStateInPlace);
  m.impl("merge_states", &tinyops::MergeStates);
  m.impl("append_paged_kv_cache", &tinyops::AppendPagedKvCache);
  m.impl("reshape_and_cache_flash", &tinyops::ReshapeAndCacheFlash);
  m.impl("qsa_index_q_norm_rope_store", &tinyops::QsaIndexQNormRopeStore);
  m.impl("qsa_index_k_compress_store", &tinyops::QsaIndexKCompressStore);
  m.impl("qsa_mqa_logits", &tinyops::QsaMqaLogits);
  m.impl("qsa_mqa_logits_relative", &tinyops::QsaMqaLogitsRelative);
  m.impl("qsa_mqa_logits_decode", &tinyops::QsaMqaLogitsDecode);
  m.impl("qsa_topk", &tinyops::QsaTopk);
  m.impl("expand_qsa_block_indices", &tinyops::ExpandQsaBlockIndices);
  m.impl("gather_qsa_compressed_keys", &tinyops::GatherQsaCompressedKeys);
  m.impl("pack_qsa_prefill_kv", &tinyops::PackQsaPrefillKv);
  m.impl("sparse_gqa_prefill", &tinyops::SparseGqaPrefill);
  m.impl("sparse_gqa_decode", &tinyops::SparseGqaDecode);
  m.impl("fake_quant_compressed_kv", &tinyops::FakeQuantCompressedKv);
  m.impl("quantize_compressed_kv_fp4", &tinyops::QuantizeCompressedKvFp4);
  m.impl("dequant_compressed_kv_fp4", &tinyops::DequantCompressedKvFp4);
  m.impl("per_token_group_quant_fp8", &tinyops::PerTokenGroupQuantFp8);
  m.impl("fp8_scaled_mm", &tinyops::Fp8ScaledMm);
  m.impl("fp8_scaled_mm_quant", &tinyops::Fp8ScaledMmQuant);
  m.impl("fp8_scaled_mm_quant_silu_mul", &tinyops::Fp8ScaledMmQuantSiluMul);
  m.impl("mxfp8_group_quant", &tinyops::Mxfp8GroupQuant);
  m.impl("mxfp8_dequantize", &tinyops::Mxfp8Dequantize);
  m.impl("fused_qk_gemma_rmsnorm_rope_gate", &tinyops::FusedQkGemmaRmsnormRopeGate);
  m.impl("fused_hc_mix", &tinyops::FusedHcMix);
  m.impl("hc_mix_int8", &tinyops::HcMixInt8);
  m.impl("fused_hc_mix_int8", &tinyops::FusedHcMixInt8);
  m.impl("rope_norm_store_kv", &tinyops::RopeNormStoreKv);
  m.impl("fused_qkvzba_split_reshape_cat", &tinyops::FusedQkvzbaSplitReshapeCat);
  m.impl("fused_sampler", &tinyops::FusedSampler);
}

TORCH_LIBRARY_IMPL(tinyops, CUDA, m) {
  m.impl("silu", &tinyops::Silu);
  m.impl("gelu", &tinyops::Gelu);
  m.impl("gelu_tanh", &tinyops::GeluTanh);
  m.impl("gated_activation", &tinyops::GatedActivation);
  m.impl("gelu_and_mul", &tinyops::GeluAndMul);
  m.impl("gelu_tanh_and_mul", &tinyops::GeluTanhAndMul);
  m.impl("silu_and_mul", &tinyops::SiluAndMul);
  m.impl("embedding", &tinyops::Embedding);
  m.impl("rmsnorm_silu_mul", &tinyops::RmsNormSiluMul);
  m.impl("rmsnorm_silu_mul_quant", &tinyops::RmsNormSiluMulQuant);
  m.impl("l2_norm", &tinyops::L2Norm);
  m.impl("causal_conv", &tinyops::CausalConv);
  m.impl("causal_conv_decode", &tinyops::CausalConvDecode);
  m.impl("sigmoid_gate_mul", &tinyops::SigmoidGateMul);
  m.impl("sigmoid_gate_mul_quant", &tinyops::SigmoidGateMulQuant);
  m.impl("gated_residual", &tinyops::GatedResidual);
  m.impl("rmsnorm", &tinyops::RmsNorm);
  m.impl("gemma_rmsnorm", &tinyops::GemmaRmsNorm);
  m.impl("grouped_gemma_rmsnorm", &tinyops::GroupedGemmaRmsNorm);
  m.impl("hc_mix", &tinyops::HcMix);
  m.impl("hc_combine", &tinyops::HcCombine);
  m.impl("hc_combine_norm", &tinyops::HcCombineNorm);
  m.impl("fused_hc_head", &tinyops::FusedHcHead);
  m.impl("qwen4_ngram_hash", &tinyops::Qwen4NgramHash);
  m.impl("qwen4_gate_value", &tinyops::Qwen4GateValue);
  m.impl("qwen4_gate_reduce", &tinyops::Qwen4GateReduce);
  m.impl("ngram_embedding_gather", &tinyops::NgramEmbeddingGather);
  m.impl("short_conv_state", &tinyops::ShortConvState);
  m.impl("short_conv_varlen", &tinyops::ShortConvVarlen);
  m.impl("short_conv_verify", &tinyops::ShortConvVerify);
  m.impl("add_gemma_rmsnorm", &tinyops::AddGemmaRmsNorm);
  m.impl("gemma_rmsnorm_quant", &tinyops::GemmaRmsNormQuant);
  m.impl("add_gemma_rmsnorm_quant", &tinyops::AddGemmaRmsNormQuant);
  m.impl("layernorm", &tinyops::LayerNorm);
  m.impl("adarmsnorm", &tinyops::AdaRmsNorm);
  m.impl("apply_rope", &tinyops::ApplyRope);
  m.impl("attention_gdn", &tinyops::AttentionGdn);
  m.impl("linear", &tinyops::Linear);
  m.impl("attention_prefill", &tinyops::AttentionPrefill);
  m.impl("patch_embed", &tinyops::PatchEmbed);
  m.impl("bilinear_pos_embed", &tinyops::BilinearPosEmbed);
  m.impl("masked_scatter", &tinyops::MaskedScatter);
  m.impl("deepstack_add", &tinyops::DeepstackAdd);
  m.impl("mrope_cos_sin", &tinyops::MropeCosSin);
  m.impl("vision_rope_cos_sin", &tinyops::VisionRopeCosSin);
  m.impl("pack_rows", &tinyops::PackRows);
  m.impl("unpad", &tinyops::Unpad);
  m.impl("cu_seqlens_from_grid", &tinyops::CuSeqlensFromGrid);
  m.impl("attention_decode", &tinyops::AttentionDecode);
  m.impl("paged_kv_write", &tinyops::PagedKvWrite);
  m.impl("masked_embedding_lookup", &tinyops::MaskedEmbeddingLookup);
  m.impl("sinusoidal_time_embed", &tinyops::SinusoidalTimeEmbed);
  m.impl("flow_update", &tinyops::FlowUpdate);
  m.impl("quantize_per_token", &tinyops::QuantizePerToken);
  m.impl("quantize_per_channel", &tinyops::QuantizePerChannel);
  m.impl("dequantize", &tinyops::Dequantize);
  m.impl("silu_and_mul_quant", &tinyops::SiluAndMulQuant);
  m.impl("silu_and_mul_quant_split", &tinyops::SiluAndMulQuantSplit);
  m.impl("linear_w8a8_swiglu_quant", &tinyops::LinearW8A8SwigluQuant);
  m.impl("moe_finalize_shared", &tinyops::MoeFinalizeShared);
  m.impl("kv_cache_write_pos", &tinyops::KvCacheWritePos);
  m.impl("dflash2_grouped_conv", &tinyops::Dflash2GroupedConv);
  m.impl("dflash2_conv_add_norm", &tinyops::Dflash2ConvAddNorm);
  m.impl("dflash2_selector_walk", &tinyops::Dflash2SelectorWalk);
  m.impl("dflash2_block_write_kv", &tinyops::Dflash2BlockWriteKv);
  m.impl("batch_copy", &tinyops::BatchCopy);
  m.impl("linear_w8a8", &tinyops::LinearW8A8);
  m.impl("pack_int4", &tinyops::PackInt4);
  m.impl("unpack_int4", &tinyops::UnpackInt4);
  m.impl("quantize_awq_weight", &tinyops::QuantizeAwqWeight);
  m.impl("awq_dequantize", &tinyops::AwqDequantize);
  m.impl("awq_gemv_cpu", &tinyops::AwqGemvCpu);
  m.impl("awq_moe_cpu", &tinyops::AwqMoeCpu);
  m.impl("awq_moe_cpu_assign", &tinyops::AwqMoeCpuAssign);
  m.impl("awq_moe_hybrid_cpu", &tinyops::AwqMoeHybridCpu);
  m.impl("moe_cache_remap", &tinyops::MoeCacheRemap);
  m.impl("moe_cache_fill", &tinyops::MoeCacheFill);
  m.impl("spill_moe_register", &tinyops::SpillMoeRegister);
  m.impl("spill_moe_ring", &tinyops::SpillMoeRing);
  m.impl("spill_moe_finalize", &tinyops::SpillMoeFinalize);
  m.impl("quantize_per_token_group_int8", &tinyops::QuantizePerTokenGroupInt8);
  m.impl("linear_w4a16", &tinyops::LinearW4A16);
  m.impl("linear_w4a8", &tinyops::LinearW4A8);
  m.impl("topk_softmax", &tinyops::TopkSoftmax);
  m.impl("shared_expert_gate", &tinyops::SharedExpertGate);
  m.impl("moe_align_block_size", &tinyops::MoeAlignBlockSize);
  m.impl("moe_permute", &tinyops::MoePermute);
  m.impl("grouped_gemm", &tinyops::GroupedGemm);
  m.impl("moe_sum_reduce", &tinyops::MoeSumReduce);
  m.impl("moe_topk_sum", &tinyops::MoeTopkSum);
  m.impl("grouped_gemm_w8a8", &tinyops::GroupedGemmW8A8);
  m.impl("grouped_gemm_w4a8", &tinyops::GroupedGemmW4A8);
  m.impl("moe_fused_gate", &tinyops::MoeFusedGate);
  m.impl("router_gemv", &tinyops::RouterGemv);
  m.impl("moe_permute_quant", &tinyops::MoePermuteQuant);
  m.impl("grouped_gemm_w4a16", &tinyops::GroupedGemmW4A16);
  m.impl("fused_experts", &tinyops::FusedExperts);
  m.impl("fused_add_rmsnorm", &tinyops::FusedAddRmsnorm);
  m.impl("fused_qk_norm_rope", &tinyops::FusedQkNormRope);
  m.impl("fused_qk_norm_rope_append_paged_kv_cache",
         &tinyops::FusedQkNormRopeAppendPagedKvCache);
  m.impl("apply_rope_inplace_with_kvcache", &tinyops::ApplyRopeInplaceWithKvcache);
  m.impl("fused_qk_rope_reshape_and_cache", &tinyops::FusedQkRopeReshapeAndCache);
  m.impl("fused_rmsnorm_silu", &tinyops::FusedRmsnormSilu);
  m.impl("rmsnorm_sigmoid_gate", &tinyops::RmsnormSigmoidGate);
  m.impl("gated_residual_rmsnorm", &tinyops::GatedResidualRmsnorm);
  m.impl("softmax", &SoftmaxOp);
  m.impl("log_softmax", &tinyops::LogSoftmax);
  m.impl("argmax", &tinyops::Argmax);
  m.impl("top_k", &tinyops::TopK);
  m.impl("top_k_renorm_probs", &tinyops::TopKRenormProbs);
  m.impl("top_p_renorm_probs", &tinyops::TopPRenormProbs);
  m.impl("min_p_renorm_prob", &tinyops::MinPRenormProb);
  m.impl("sampling_from_probs", &tinyops::SamplingFromProbs);
  m.impl("sampling_from_logits", &tinyops::SamplingFromLogits);
  m.impl("row_logsumexp", &tinyops::RowLogsumexp);
  m.impl("chain_speculative_sampling", &tinyops::ChainSpeculativeSampling);
  m.impl("merge_state", &tinyops::MergeState);
  m.impl("merge_state_in_place", &tinyops::MergeStateInPlace);
  m.impl("merge_states", &tinyops::MergeStates);
  m.impl("append_paged_kv_cache", &tinyops::AppendPagedKvCache);
  m.impl("reshape_and_cache_flash", &tinyops::ReshapeAndCacheFlash);
  m.impl("qsa_index_q_norm_rope_store", &tinyops::QsaIndexQNormRopeStore);
  m.impl("qsa_index_k_compress_store", &tinyops::QsaIndexKCompressStore);
  m.impl("qsa_mqa_logits", &tinyops::QsaMqaLogits);
  m.impl("qsa_mqa_logits_relative", &tinyops::QsaMqaLogitsRelative);
  m.impl("qsa_mqa_logits_decode", &tinyops::QsaMqaLogitsDecode);
  m.impl("qsa_topk", &tinyops::QsaTopk);
  m.impl("expand_qsa_block_indices", &tinyops::ExpandQsaBlockIndices);
  m.impl("gather_qsa_compressed_keys", &tinyops::GatherQsaCompressedKeys);
  m.impl("pack_qsa_prefill_kv", &tinyops::PackQsaPrefillKv);
  m.impl("sparse_gqa_prefill", &tinyops::SparseGqaPrefill);
  m.impl("sparse_gqa_decode", &tinyops::SparseGqaDecode);
  m.impl("fake_quant_compressed_kv", &tinyops::FakeQuantCompressedKv);
  m.impl("quantize_compressed_kv_fp4", &tinyops::QuantizeCompressedKvFp4);
  m.impl("dequant_compressed_kv_fp4", &tinyops::DequantCompressedKvFp4);
  m.impl("per_token_group_quant_fp8", &tinyops::PerTokenGroupQuantFp8);
  m.impl("fp8_scaled_mm", &tinyops::Fp8ScaledMm);
  m.impl("fp8_scaled_mm_quant", &tinyops::Fp8ScaledMmQuant);
  m.impl("fp8_scaled_mm_quant_silu_mul", &tinyops::Fp8ScaledMmQuantSiluMul);
  m.impl("mxfp8_group_quant", &tinyops::Mxfp8GroupQuant);
  m.impl("mxfp8_dequantize", &tinyops::Mxfp8Dequantize);
  m.impl("fused_qk_gemma_rmsnorm_rope_gate", &tinyops::FusedQkGemmaRmsnormRopeGate);
  m.impl("fused_hc_mix", &tinyops::FusedHcMix);
  m.impl("hc_mix_int8", &tinyops::HcMixInt8);
  m.impl("fused_hc_mix_int8", &tinyops::FusedHcMixInt8);
  m.impl("rope_norm_store_kv", &tinyops::RopeNormStoreKv);
  m.impl("fused_qkvzba_split_reshape_cat", &tinyops::FusedQkvzbaSplitReshapeCat);
  m.impl("fused_sampler", &tinyops::FusedSampler);
}
