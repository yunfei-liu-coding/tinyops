/*!
 * \file tinyops/ops.h
 * \brief Operator declarations exposed through the ``torch.ops.tinyops`` namespace.
 */
#ifndef TINYOPS_OPS_H_
#define TINYOPS_OPS_H_

#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <torch/types.h>

namespace tinyops {

/*!
 * \brief SiLU (swish) activation: y = x * sigmoid(x) = x / (1 + exp(-x)).
 * \param x Contiguous floating point tensor (float32/float16/bfloat16) on CPU or CUDA.
 * \return A newly allocated tensor with the same shape, dtype and device as x.
 */
torch::Tensor Silu(const torch::Tensor& x);

/*!
 * \brief Exact GELU activation: y = 0.5 * x * (1 + erf(x / sqrt(2))).
 * \param x Contiguous floating point tensor (float32/float16/bfloat16) on CPU or CUDA.
 * \return A newly allocated tensor with the same shape, dtype and device as x.
 */
torch::Tensor Gelu(const torch::Tensor& x);

/*!
 * \brief Tanh-approximate GELU activation:
 * y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
 * \param x Contiguous floating point tensor (float32/float16/bfloat16) on CPU or CUDA.
 * \return A newly allocated tensor with the same shape, dtype and device as x.
 */
torch::Tensor GeluTanh(const torch::Tensor& x);

/*!
 * \brief Gated activation: split the last dim of x into (gate, up) halves and compute
 * y = act(gate) * up, where act is one of "silu", "gelu", "gelu_tanh".
 * \param x Contiguous floating point tensor (..., 2 * N) on CPU or CUDA.
 * \param activation Activation name ("silu", "gelu" or "gelu_tanh").
 * \return A newly allocated tensor of shape (..., N), same dtype and device as x.
 */
torch::Tensor GatedActivation(const torch::Tensor& x, const std::string& activation);

/*!
 * \brief Separate-input SwiGLU: y = silu(gate) * up.
 * \param gate Contiguous floating point tensor (float32/float16/bfloat16) on CPU or CUDA.
 * \param up Contiguous tensor with the same shape, dtype and device as gate.
 * \return A newly allocated tensor with the same shape, dtype and device as gate.
 */
torch::Tensor SiluAndMul(const torch::Tensor& gate, const torch::Tensor& up);

/*!
 * \brief Embedding lookup: out[i, :] = weight[indices[i], :].
 * \param weight Contiguous 2-D tensor (vocab, hidden) on CPU or CUDA
 *        (float32/float16/bfloat16).
 * \param indices Contiguous int32/int64 tensor of any shape on the same device; every
 *        value must be in [0, vocab).
 * \return A newly allocated tensor of shape indices.shape + (hidden,) with weight's
 *         dtype and device.
 */
torch::Tensor Embedding(const torch::Tensor& weight, const torch::Tensor& indices);

/*!
 * \brief Gated RMSNorm over the last dimension:
 *   y = rmsnorm(x, weight, eps) * silu(gate)
 * \param x Contiguous tensor (..., H) on CPU or CUDA (float32/float16/bfloat16).
 * \param gate Contiguous tensor with the same shape, dtype and device as x.
 * \param weight Contiguous 1-D tensor (H,), same dtype and device as x.
 * \param eps Small constant added to the mean of squares before rsqrt.
 * \return A newly allocated tensor with the same shape, dtype and device as x.
 */
torch::Tensor RmsNormSiluMul(const torch::Tensor& x, const torch::Tensor& gate,
                             const torch::Tensor& weight, double eps);

/*!
 * \brief L2 normalization over the last dimension (per-head, e.g. Qwen3.5 GDN q/k):
 *   y = x * rsqrt(sum(x^2, dim=-1) + eps)
 * \param x Contiguous tensor (..., D) on CPU or CUDA (float32/float16/bfloat16).
 * \param eps Small constant added to the sum of squares before rsqrt.
 * \return A newly allocated tensor with the same shape, dtype and device as x.
 */
torch::Tensor L2Norm(const torch::Tensor& x, double eps);

/*!
 * \brief Depthwise causal Conv1d on token-major (B, S, C) inputs, fused with an
 * activation and split into 3 contiguous outputs (q / k / v):
 *   out[b, t, c] = act(sum_{l=0}^{K-1} weight[c, 0, K-1-l] * x[b, t-l, c])
 * \param x Contiguous tensor (B, S, C) on CPU or CUDA (float32/float16/bfloat16).
 * \param weight Contiguous depthwise weight (C, 1, K), same dtype and device as x.
 * \param split_sizes Three non-negative widths (key_dim, key_dim, value_dim) summing to C.
 * \param activation Activation name ("silu", "gelu" or "gelu_tanh").
 * \return Three newly allocated contiguous tensors of shapes (B, S, s_i).
 */
std::vector<torch::Tensor> CausalConv(const torch::Tensor& x, const torch::Tensor& weight,
                                      const std::vector<int64_t>& split_sizes,
                                      const std::string& activation);

/*!
 * \brief Sigmoid output gating: y = x * sigmoid(gate).
 * \param x Contiguous floating point tensor (float32/float16/bfloat16) on CPU or CUDA.
 * \param gate Contiguous tensor with the same shape, dtype and device as x.
 * \return A newly allocated tensor with the same shape, dtype and device as x.
 */
torch::Tensor SigmoidGateMul(const torch::Tensor& x, const torch::Tensor& gate);

/*!
 * \brief Gated residual: y = residual + out * gate (like torch.addcmul).
 * \param residual Contiguous floating point tensor (float32/float16/bfloat16) on CPU or CUDA.
 * \param out Contiguous tensor, same dtype/device as residual, broadcastable with it.
 * \param gate Contiguous tensor, same dtype/device as residual, broadcastable with it.
 * \return A newly allocated tensor with the broadcast shape, residual's dtype and device.
 */
torch::Tensor GatedResidual(const torch::Tensor& residual, const torch::Tensor& out,
                            const torch::Tensor& gate);

/*!
 * \brief RMSNorm over the last dimension: y = x * rsqrt(mean(x^2) + eps) * weight.
 * \param x Contiguous floating point tensor (float32/float16/bfloat16) on CPU or CUDA, shape (..., H).
 * \param weight Contiguous 1-D tensor of shape (H,), same dtype and device as x.
 * \param eps Small constant added to the mean of squares before rsqrt.
 * \return A newly allocated tensor with the same shape, dtype and device as x.
 */
torch::Tensor RmsNorm(const torch::Tensor& x, const torch::Tensor& weight, double eps);

/*!
 * \brief Gemma RMSNorm over the last dimension:
 * y = x * rsqrt(mean(x^2) + eps) * (1 + weight).
 * \param x Contiguous floating point tensor (float32/float16/bfloat16) on CPU or CUDA, shape (..., H).
 * \param weight Contiguous 1-D tensor of shape (H,), same dtype and device as x.
 * \param eps Small constant added to the mean of squares before rsqrt.
 * \return A newly allocated tensor with the same shape, dtype and device as x.
 */
torch::Tensor GemmaRmsNorm(const torch::Tensor& x, const torch::Tensor& weight, double eps);

/*!
 * \brief LayerNorm over the last dimension:
 * y = (x - mean(x)) * rsqrt(var(x) + eps) * weight + bias.
 * \param x Contiguous floating point tensor (float32/float16/bfloat16) on CPU or CUDA, shape (..., H).
 * \param weight Contiguous 1-D tensor of shape (H,), same dtype and device as x.
 * \param bias Contiguous 1-D tensor of shape (H,), same dtype and device as x.
 * \param eps Small constant added to the variance before rsqrt.
 * \return A newly allocated tensor with the same shape, dtype and device as x.
 */
torch::Tensor LayerNorm(const torch::Tensor& x, const torch::Tensor& weight,
                        const torch::Tensor& bias, double eps);

/*!
 * \brief Adaptive RMSNorm with (scale, shift, gate) modulation:
 *   normed = x * rsqrt(mean(x^2) + eps)
 *   scale, shift, gate = chunk(modulation, 3, dim=-1)
 *   out  = (normed * (1 + scale) + shift).to(x.dtype)
 *   gate = gate.to(x.dtype)
 * \param x Contiguous floating point tensor (..., H) on CPU or CUDA.
 * \param modulation Contiguous tensor (..., 3 * H), same dtype and device as x; its leading rows
 *        broadcast across consecutive groups of x rows (``x_rows / modulation_rows``).
 * \param eps Small constant added to the mean of squares before rsqrt.
 * \return A tuple (out, gate): out has the same shape/dtype/device as x, gate has shape
 *         ``modulation.shape[:-1] + (H,)`` with the same dtype/device as x.
 */
std::tuple<torch::Tensor, torch::Tensor> AdaRmsNorm(const torch::Tensor& x,
                                                    const torch::Tensor& modulation, double eps);

/*!
 * \brief NeoX rotate-half RoPE applied to Q/K with precomputed cos/sin:
 *   out = x * cos + rotate_half(x) * sin,  rotate_half([a, b]) = [-b, a]
 * Supports partial rotary: only the leading ``rotary_dim = cos.size(-1)``
 * channels are rotated, and the trailing ``head_dim - rotary_dim`` channels are
 * passed through unchanged.
 * \param q Contiguous tensor (..., Hq, D) on CPU or CUDA (float32/float16/bfloat16).
 * \param k Contiguous tensor (..., Hk, D), same leading dims and dtype as q.
 * \param cos Contiguous tensor (..., rotary_dim) with q's leading dims and even
 *        rotary_dim <= D (any floating dtype).
 * \param sin Contiguous tensor (..., rotary_dim), same shape and dtype as cos.
 * \return A tuple (q_out, k_out) with the same shapes/dtypes/devices as q and k.
 */
std::tuple<torch::Tensor, torch::Tensor> ApplyRope(const torch::Tensor& q, const torch::Tensor& k,
                                                   const torch::Tensor& cos,
                                                   const torch::Tensor& sin);

/*!
 * \brief Gated DeltaNet (GDN) attention core (Qwen3.5 linear attention).
 *
 * Recurrence per value head hv with fp32 state S (D_v, D_k):
 *   g = -exp(a_log[hv]) * softplus(a_t + dt_bias[hv]); alpha = exp(g); beta = sigmoid(b_t)
 *   S <- alpha * S; delta = beta * (v_t - S @ k_t); S <- S + delta @ k_t^T
 *   o_t = scale * (S @ q_t)
 * q_t / k_t are optionally L2-normalized per head in fp32.
 *
 * Supports padded 4-D inputs (B, S, H, D), ragged 3-D inputs (T, H, D) with
 * cu_seqlens, and decode with a per-batch or pooled fp32 state (D_v, D_k).
 *
 * \param q,k Contiguous (B, S, H, D) or (T, H, D) tensors (float32/float16/bfloat16).
 * \param v Contiguous (..., HV, D), HV a multiple of H (GVA).
 * \param a,b Contiguous gate logits of shape (..., HV).
 * \param a_log Contiguous float32 (HV,).
 * \param dt_bias Contiguous (HV,) float32/float16/bfloat16.
 * \param scale Output scale (typically 1 / sqrt(D)).
 * \param use_qk_l2norm Whether to L2-normalize q/k per head in fp32.
 * \param l2norm_eps Epsilon added to the squared norm before rsqrt.
 * \param initial_state Optional fp32 state (B, HV, D, D) or pool (rows, HV, D, D).
 * \param output_state Optional fp32 state written with the final state; when
 *        omitted and initial_state is given, initial_state is updated in place.
 * \param cu_seqlens Optional int32/int64 (B + 1,) offsets for 3-D ragged inputs.
 * \param state_indices Optional int32/int64 (B,) decode-only pool indices.
 * \param output_state_indices Optional int32/int64 (B,) output pool indices.
 * \return A vector {out} or {out, final_state}.
 */
/*!
 * \brief Linear layer: y = x @ weight^T + bias.
 * \param x Contiguous (..., K) tensor on CPU or CUDA (float32/float16/bfloat16);
 *        leading dimensions are flattened to M = prod(x.shape[:-1]).
 * \param weight Contiguous (N, K) tensor with the same dtype and device as x.
 * \param bias Optional contiguous (N,) tensor with the same dtype and device as x.
 * \return A newly allocated tensor of shape x.shape[:-1] + (N,).
 */
torch::Tensor Linear(const torch::Tensor& x, const torch::Tensor& weight,
                     const std::optional<torch::Tensor>& bias);

std::vector<torch::Tensor> AttentionGdn(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& a_log,
    const torch::Tensor& dt_bias, double scale, bool use_qk_l2norm, double l2norm_eps,
    const std::optional<torch::Tensor>& initial_state,
    const std::optional<torch::Tensor>& output_state,
    const std::optional<torch::Tensor>& cu_seqlens,
    const std::optional<torch::Tensor>& state_indices,
    const std::optional<torch::Tensor>& output_state_indices);

}  // namespace tinyops

#endif  // TINYOPS_OPS_H_
