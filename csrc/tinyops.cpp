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
  // L2 normalization over the last dim: y = x * rsqrt(sum(x^2) + eps)
  m.def("l2_norm(Tensor x, float eps) -> Tensor");
  // Depthwise causal Conv1d + activation + 3-way split: returns (q, k, v)
  m.def("causal_conv(Tensor x, Tensor weight, int[] split_sizes, str activation) -> Tensor[]");
  // Sigmoid output gate: y = x * sigmoid(gate)
  m.def("sigmoid_gate_mul(Tensor x, Tensor gate) -> Tensor");
  // Gated residual: y = residual + out * gate (broadcastable)
  m.def("gated_residual(Tensor residual, Tensor out, Tensor gate) -> Tensor");
  // RMSNorm over the last dim: y = x * rsqrt(mean(x^2) + eps) * weight
  m.def("rmsnorm(Tensor x, Tensor weight, float eps) -> Tensor");
  // Gemma RMSNorm: y = x * rsqrt(mean(x^2) + eps) * (1 + weight)
  m.def("gemma_rmsnorm(Tensor x, Tensor weight, float eps) -> Tensor");
  // LayerNorm over the last dim: y = (x - mean) * rsqrt(var + eps) * weight + bias
  m.def("layernorm(Tensor x, Tensor weight, Tensor bias, float eps) -> Tensor");
  // AdaRMSNorm: modulation -> (scale, shift, gate); returns (out, gate)
  m.def("adarmsnorm(Tensor x, Tensor modulation, float eps) -> (Tensor, Tensor)");
  // NeoX rotate-half RoPE on Q/K with precomputed cos/sin
  m.def("apply_rope(Tensor q, Tensor k, Tensor cos, Tensor sin) -> (Tensor, Tensor)");
  // Linear layer: y = x @ weight^T + bias
  m.def("linear(Tensor x, Tensor weight, Tensor? bias) -> Tensor");
  // Gated DeltaNet core: returns [out] or [out, final_state]
  m.def("attention_gdn(Tensor q, Tensor k, Tensor v, Tensor a, Tensor b, Tensor a_log, "
        "Tensor dt_bias, float scale, bool use_qk_l2norm, float l2norm_eps, "
        "Tensor? initial_state, Tensor? output_state, Tensor? cu_seqlens, "
        "Tensor? state_indices, Tensor? output_state_indices) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(tinyops, CPU, m) {
  m.impl("silu", &tinyops::Silu);
  m.impl("gelu", &tinyops::Gelu);
  m.impl("gelu_tanh", &tinyops::GeluTanh);
  m.impl("gated_activation", &tinyops::GatedActivation);
  m.impl("silu_and_mul", &tinyops::SiluAndMul);
  m.impl("embedding", &tinyops::Embedding);
  m.impl("rmsnorm_silu_mul", &tinyops::RmsNormSiluMul);
  m.impl("l2_norm", &tinyops::L2Norm);
  m.impl("causal_conv", &tinyops::CausalConv);
  m.impl("sigmoid_gate_mul", &tinyops::SigmoidGateMul);
  m.impl("gated_residual", &tinyops::GatedResidual);
  m.impl("rmsnorm", &tinyops::RmsNorm);
  m.impl("gemma_rmsnorm", &tinyops::GemmaRmsNorm);
  m.impl("layernorm", &tinyops::LayerNorm);
  m.impl("adarmsnorm", &tinyops::AdaRmsNorm);
  m.impl("apply_rope", &tinyops::ApplyRope);
  m.impl("attention_gdn", &tinyops::AttentionGdn);
  m.impl("linear", &tinyops::Linear);
}

TORCH_LIBRARY_IMPL(tinyops, CUDA, m) {
  m.impl("silu", &tinyops::Silu);
  m.impl("gelu", &tinyops::Gelu);
  m.impl("gelu_tanh", &tinyops::GeluTanh);
  m.impl("gated_activation", &tinyops::GatedActivation);
  m.impl("silu_and_mul", &tinyops::SiluAndMul);
  m.impl("embedding", &tinyops::Embedding);
  m.impl("rmsnorm_silu_mul", &tinyops::RmsNormSiluMul);
  m.impl("l2_norm", &tinyops::L2Norm);
  m.impl("causal_conv", &tinyops::CausalConv);
  m.impl("sigmoid_gate_mul", &tinyops::SigmoidGateMul);
  m.impl("gated_residual", &tinyops::GatedResidual);
  m.impl("rmsnorm", &tinyops::RmsNorm);
  m.impl("gemma_rmsnorm", &tinyops::GemmaRmsNorm);
  m.impl("layernorm", &tinyops::LayerNorm);
  m.impl("adarmsnorm", &tinyops::AdaRmsNorm);
  m.impl("apply_rope", &tinyops::ApplyRope);
  m.impl("attention_gdn", &tinyops::AttentionGdn);
  m.impl("linear", &tinyops::Linear);
}
