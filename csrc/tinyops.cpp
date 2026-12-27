/*!
 * \file tinyops/tinyops.cpp
 * \brief Registers tinyops operators into the ``torch.ops.tinyops`` namespace.
 */
#include <torch/library.h>

#include "tinyops/ops.h"

TORCH_LIBRARY(tinyops, m) {
  // SiLU (swish) activation: y = x * sigmoid(x) = x / (1 + exp(-x))
  m.def("silu(Tensor x) -> Tensor");
  // Exact GELU activation: y = 0.5 * x * (1 + erf(x / sqrt(2)))
  m.def("gelu(Tensor x) -> Tensor");
  // Tanh-approximate GELU activation: y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))
  m.def("gelu_tanh(Tensor x) -> Tensor");
  // Gated activation: y = act(x[..., :N]) * x[..., N:], act in {silu, gelu, gelu_tanh}
  m.def("gated_activation(Tensor x, str activation) -> Tensor");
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
        "Tensor? cu_seqlens=None) -> Tensor[]");
  // Incremental single-token causal Conv1d decode with in-place conv state
  m.def("causal_conv_decode(Tensor x, Tensor conv_state, Tensor weight, int[] split_sizes, "
        "str activation, Tensor? state_indices=None) -> Tensor[]");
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
  // GQA attention prefill (padded & ragged)
  m.def("attention_prefill(Tensor q, Tensor k, Tensor v, bool is_causal, float sm_scale, "
        "Tensor? cu_seqlens_q, Tensor? cu_seqlens_k) -> Tensor");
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
        "Tensor seq_lens, float sm_scale, Tensor? k_new=None, Tensor? v_new=None) -> Tensor");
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
}

TORCH_LIBRARY_IMPL(tinyops, CPU, m) {
  m.impl("silu", &tinyops::Silu);
  m.impl("gelu", &tinyops::Gelu);
  m.impl("gelu_tanh", &tinyops::GeluTanh);
  m.impl("gated_activation", &tinyops::GatedActivation);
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
  m.impl("linear_w8a8", &tinyops::LinearW8A8);
  m.impl("pack_int4", &tinyops::PackInt4);
  m.impl("unpack_int4", &tinyops::UnpackInt4);
  m.impl("quantize_awq_weight", &tinyops::QuantizeAwqWeight);
  m.impl("awq_dequantize", &tinyops::AwqDequantize);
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
}

TORCH_LIBRARY_IMPL(tinyops, CUDA, m) {
  m.impl("silu", &tinyops::Silu);
  m.impl("gelu", &tinyops::Gelu);
  m.impl("gelu_tanh", &tinyops::GeluTanh);
  m.impl("gated_activation", &tinyops::GatedActivation);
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
  m.impl("linear_w8a8", &tinyops::LinearW8A8);
  m.impl("pack_int4", &tinyops::PackInt4);
  m.impl("unpack_int4", &tinyops::UnpackInt4);
  m.impl("quantize_awq_weight", &tinyops::QuantizeAwqWeight);
  m.impl("awq_dequantize", &tinyops::AwqDequantize);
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
}
