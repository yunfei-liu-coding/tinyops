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
 * \brief Fused gated RMSNorm + symmetric per-token int8 quantization:
 *   (q, scale) = quantize_per_token(rmsnorm_silu_mul(x, gate, weight, eps))
 * \param x Contiguous tensor (..., H) on CPU or CUDA (float32/float16/bfloat16).
 * \param gate Contiguous tensor with the same shape, dtype and device as x.
 * \param weight Contiguous 1-D tensor (H,), same dtype and device as x.
 * \param eps Small constant added to the mean of squares before rsqrt.
 * \return A tuple (q, scale): q int8 with x's shape, scale float32 x.shape[:-1].
 */
std::tuple<torch::Tensor, torch::Tensor> RmsNormSiluMulQuant(const torch::Tensor& x,
                                                             const torch::Tensor& gate,
                                                             const torch::Tensor& weight,
                                                             double eps);

/*!
 * \brief L2 normalization over the last dimension (per-head, e.g. Qwen3.5 GDN q/k):
 *   y = x * rsqrt(sum(x^2, dim=-1) + eps)
 * \param x Contiguous tensor (..., D) on CPU or CUDA (float32/float16/bfloat16).
 * \param eps Small constant added to the sum of squares before rsqrt.
 * \return A newly allocated tensor with the same shape, dtype and device as x.
 */
torch::Tensor L2Norm(const torch::Tensor& x, double eps);

/*!
 * \brief Depthwise causal Conv1d on token-major inputs, fused with an
 * activation and split into 3 contiguous outputs (q / k / v):
 *   out[b, t, c] = act(sum_{l=0}^{K-1} weight[c, 0, K-1-l] * x[b, t-l, c])
 *
 * Padded prefill: x (B, S, C) -> three (B, S, s_i) tensors.
 * Ragged prefill (cu_seqlens given): x (T, C) with int32/int64 cu_seqlens (B + 1,);
 * the convolution history resets at every sequence boundary; returns three (T, s_i)
 * tensors. cu_seqlens[0] must be 0, non-decreasing, and cu_seqlens[-1] must equal T.
 * \param x Contiguous tensor (B, S, C) or ragged (T, C) on CPU or CUDA
 *        (float32/float16/bfloat16).
 * \param weight Contiguous depthwise weight (C, 1, K), same dtype and device as x.
 * \param split_sizes Three non-negative widths (key_dim, key_dim, value_dim) summing to C.
 * \param activation Activation name ("silu", "gelu" or "gelu_tanh").
 * \param cu_seqlens Optional int32/int64 (B + 1,) ragged token offsets.
 * \return Three newly allocated contiguous tensors of shapes (B, S, s_i) or (T, s_i).
 */
std::vector<torch::Tensor> CausalConv(const torch::Tensor& x, const torch::Tensor& weight,
                                      const std::vector<int64_t>& split_sizes,
                                      const std::string& activation,
                                      const std::optional<torch::Tensor>& cu_seqlens);

/*!
 * \brief Incremental single-token causal Conv1d decode with an in-place conv state.
 *
 * For each batch row b (state slot s = state_indices[b] or b):
 *   out[b, c] = act(sum_{j=0}^{K-2} weight[c, 0, j] * conv_state[s, c, j]
 *                   + weight[c, 0, K-1] * x[b, c])
 *   conv_state[s, c, 0..K-3] = conv_state[s, c, 1..K-2]
 *   conv_state[s, c, K-2] = x[b, c]
 * The state holds the last K - 1 inputs per channel in chronological order
 * (oldest first), so feeding a sequence token by token from a zero state matches
 * the full causal_conv prefill output. state_indices maps batch rows to state
 * pool slots (CUDA Graph compatible; values must be in [0, num_slots)).
 * \param x Contiguous (B, C) or (B, 1, C) tensor on CPU or CUDA
 *        (float32/float16/bfloat16).
 * \param conv_state Contiguous (num_slots, C, K - 1) tensor, same dtype/device as x,
 *        updated in place.
 * \param weight Contiguous depthwise weight (C, 1, K), same dtype and device as x.
 * \param split_sizes Three non-negative widths summing to C.
 * \param activation Activation name ("silu", "gelu" or "gelu_tanh").
 * \param state_indices Optional int32/int64 (B,) state pool indices.
 * \return Three newly allocated contiguous tensors of shapes (B, s_i) or (B, 1, s_i).
 */
std::vector<torch::Tensor> CausalConvDecode(const torch::Tensor& x,
                                            const torch::Tensor& conv_state,
                                            const torch::Tensor& weight,
                                            const std::vector<int64_t>& split_sizes,
                                            const std::string& activation,
                                            const std::optional<torch::Tensor>& state_indices);

/*!
 * \brief Sigmoid output gating: y = x * sigmoid(gate).
 * \param x Contiguous floating point tensor (float32/float16/bfloat16) on CPU or CUDA.
 * \param gate Contiguous tensor with the same shape, dtype and device as x.
 * \return A newly allocated tensor with the same shape, dtype and device as x.
 */
torch::Tensor SigmoidGateMul(const torch::Tensor& x, const torch::Tensor& gate);

/*!
 * \brief Fused sigmoid output gating + symmetric per-token int8 quantization:
 *   (q, scale) = quantize_per_token(sigmoid_gate_mul(x, gate))
 * \param x Contiguous floating point tensor (float32/float16/bfloat16) on CPU or CUDA.
 * \param gate Contiguous tensor with the same shape, dtype and device as x.
 * \return A tuple (q, scale): q int8 with x's shape, scale float32 x.shape[:-1].
 */
std::tuple<torch::Tensor, torch::Tensor> SigmoidGateMulQuant(const torch::Tensor& x,
                                                             const torch::Tensor& gate);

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
 * \brief Fused residual add + Gemma RMSNorm:
 *   residual_out = (x + residual).to(x.dtype)
 *   normed       = gemma_rmsnorm(residual_out, weight, eps)
 * \param x Contiguous floating point tensor (float32/float16/bfloat16) on CPU or CUDA, shape (..., H).
 * \param residual Contiguous tensor with the same shape/dtype/device as x.
 * \param weight Contiguous 1-D tensor of shape (H,), same dtype and device as x.
 * \param eps Small constant added to the mean of squares before rsqrt.
 * \param inplace When true, ``residual`` is updated in place and returned as
 *        ``residual_out`` (no residual allocation).
 * \return A tuple (residual_out, normed), each with x's shape, dtype and device.
 */
std::tuple<torch::Tensor, torch::Tensor> AddGemmaRmsNorm(const torch::Tensor& x,
                                                         const torch::Tensor& residual,
                                                         const torch::Tensor& weight, double eps,
                                                         bool inplace);

/*!
 * \brief Fused Gemma RMSNorm + symmetric per-token int8 quantization:
 *   (q, scale) = quantize_per_token(gemma_rmsnorm(x, weight, eps))
 * \param x Contiguous floating point tensor (float32/float16/bfloat16) on CPU or CUDA, shape (..., H).
 * \param weight Contiguous 1-D tensor of shape (H,), same dtype and device as x.
 * \param eps Small constant added to the mean of squares before rsqrt.
 * \return A tuple (q, scale): q int8 with x's shape, scale float32 x.shape[:-1].
 */
std::tuple<torch::Tensor, torch::Tensor> GemmaRmsNormQuant(const torch::Tensor& x,
                                                           const torch::Tensor& weight,
                                                           double eps);

/*!
 * \brief Fused residual add + Gemma RMSNorm + per-token int8 quantization:
 *   residual_out = (x + residual).to(x.dtype)
 *   (q, scale)   = quantize_per_token(gemma_rmsnorm(residual_out, weight, eps))
 * \param x Contiguous floating point tensor (float32/float16/bfloat16) on CPU or CUDA, shape (..., H).
 * \param residual Contiguous tensor with the same shape/dtype/device as x.
 * \param weight Contiguous 1-D tensor of shape (H,), same dtype and device as x.
 * \param eps Small constant added to the mean of squares before rsqrt.
 * \param inplace When true, ``residual`` is updated in place and returned as
 *        ``residual_out`` (no residual allocation).
 * \return A tuple (residual_out, q, scale): residual_out has x's shape/dtype,
 *         q is int8 with x's shape, scale is float32 x.shape[:-1].
 */
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> AddGemmaRmsNormQuant(
    const torch::Tensor& x, const torch::Tensor& residual, const torch::Tensor& weight, double eps,
    bool inplace);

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

/*!
 * \brief GQA attention prefill with online softmax (padded & ragged).
 *
 * Computes out = softmax(sm_scale * q @ k^T (+ causal mask)) @ v with fp32
 * accumulation; kv_head = q_head / (Hq / Hk). Supports head_dim in
 * {32, 64, 128, 256} and float32 / float16 / bfloat16.
 *
 * \param q Contiguous (B, Hq, Sq, D) or ragged (Tq, Hq, D) tensor.
 * \param k,v Contiguous (B, Hk, Sk, D) or ragged (Tk, Hk, D) tensors.
 * \param is_causal Apply a causal mask (bottom-right aligned when Sq != Sk).
 * \param sm_scale Scale applied to q @ k^T before softmax.
 * \param cu_seqlens_q Optional int32/int64 (B + 1,) ragged query offsets.
 * \param cu_seqlens_k Optional int32/int64 (B + 1,) ragged key/value offsets.
 * \return A newly allocated tensor with q's shape, dtype and device.
 */
torch::Tensor AttentionPrefill(const torch::Tensor& q, const torch::Tensor& k,
                               const torch::Tensor& v, bool is_causal, double sm_scale,
                               const std::optional<torch::Tensor>& cu_seqlens_q,
                               const std::optional<torch::Tensor>& cu_seqlens_k);

/*!
 * \brief Vision patch embedding with non-overlapping kernels (kernel == stride).
 *
 * Supports flattened patches: x (N, K) or (N, C, kT, kH, kW) with weight
 * (out, K) or (out, C, kT, kH, kW) -> output (N, out); and 2-D images:
 * x (B, C, H, W) with weight (out, C, kh, kw), H % kh == 0, W % kw == 0 ->
 * output (B, (H/kh)*(W/kw), out) (im2col + GEMM). The projection itself is
 * delegated to Linear.
 * \param x Contiguous floating tensor (float32/float16/bfloat16) on CPU or CUDA.
 * \param weight Contiguous tensor with the same dtype/device as x.
 * \param bias Optional contiguous (out,) bias with the same dtype/device as x.
 * \return A newly allocated tensor with the flattened patch features.
 */
torch::Tensor PatchEmbed(const torch::Tensor& x, const torch::Tensor& weight,
                         const std::optional<torch::Tensor>& bias);

/*!
 * \brief Bilinear position-embedding gather:
 *   out[n, :] = sum_{c=0..3} weights[c, n] * pos_weight[indices[c, n], :]
 * \param pos_weight Contiguous 2-D tensor (num_pos, hidden) on CPU or CUDA
 *        (float32/float16/bfloat16).
 * \param indices Contiguous int32/int64 tensor (4, N) on the same device.
 * \param weights Contiguous floating tensor (4, N) on the same device
 *        (cast to float32 internally).
 * \return A newly allocated tensor (N, hidden) with pos_weight's dtype/device.
 */
torch::Tensor BilinearPosEmbed(const torch::Tensor& pos_weight, const torch::Tensor& indices,
                               const torch::Tensor& weights);

/*!
 * \brief Row-masked scatter (vision token injection, like Tensor.masked_scatter):
 * positions where mask is true receive consecutive rows of source in row-major
 * order; other rows are copied from input.
 * \param input Contiguous (..., H) tensor (float32/float16/bfloat16) on CPU or CUDA.
 * \param mask Contiguous bool tensor with shape input.shape[:-1] (row mask) or
 *        input.shape (row-constant mask, first element of each row is used).
 * \param source Contiguous 2-D (num_selected, H) tensor, same dtype/device as input.
 * \return A newly allocated tensor with input's shape/dtype/device.
 */
torch::Tensor MaskedScatter(const torch::Tensor& input, const torch::Tensor& mask,
                            const torch::Tensor& source);

/*!
 * \brief DeepStack masked add: rows where mask is true get
 * hidden_states[row] += visual_embeds[k] in row-major order.
 * \param hidden_states Contiguous (..., H) tensor (float32/float16/bfloat16).
 * \param mask Contiguous bool tensor (row mask or full mask, as in MaskedScatter).
 * \param visual_embeds Contiguous 2-D (num_selected, H) tensor.
 * \param inplace When true update hidden_states in place, otherwise return a clone.
 * \return The updated tensor (hidden_states itself when inplace is true).
 */
torch::Tensor DeepstackAdd(const torch::Tensor& hidden_states, const torch::Tensor& mask,
                           const torch::Tensor& visual_embeds, bool inplace);

/*!
 * \brief Interleaved 3-D M-RoPE cos/sin generation (Qwen3-VL / Qwen3.5).
 *
 * freqs[axis] = position_ids[axis] * inv_freq, woven into rotary_dim/2 slots
 * at stride 3 (temporal fills all slots, height/width overwrite their slots up
 * to mrope_section[1] / mrope_section[2]); cos/sin are half-duplicated to
 * (B, S, rotary_dim) in float32.
 * \param position_ids Contiguous int32/int64 tensor (3, B, S) or (B, S).
 * \param inv_freq Contiguous 1-D floating tensor (rotary_dim/2,), same device.
 * \param mrope_section Three non-negative per-axis slot counts summing to
 *        inv_freq.numel().
 * \param attention_scaling Scalar multiplied into cos and sin.
 * \return A tuple (cos, sin), each (B, S, rotary_dim) float32 on position_ids' device.
 */
std::tuple<torch::Tensor, torch::Tensor> MropeCosSin(
    const torch::Tensor& position_ids, const torch::Tensor& inv_freq,
    const std::vector<int64_t>& mrope_section, double attention_scaling);

/*!
 * \brief Axial 2-D vision RoPE cos/sin generation (Qwen3-VL vision tower).
 *
 * Each patch has a (row, col) position pair; inv_freq is shared by both axes.
 * freqs = [row_pos * inv_freq, col_pos * inv_freq] (length 2 * len(inv_freq))
 * is half-duplicated (rotate-half layout) to rotary_dim = 4 * len(inv_freq) =
 * head_dim, and cos/sin are scaled by attention_scaling in float32.
 * \param position_ids Contiguous int32/int64 tensor (N, 2) (row, col).
 * \param inv_freq Contiguous 1-D floating tensor (head_dim/4,), same device.
 * \param attention_scaling Scalar multiplied into cos and sin.
 * \return A tuple (cos, sin), each (N, head_dim) float32 on position_ids' device.
 */
std::tuple<torch::Tensor, torch::Tensor> VisionRopeCosSin(
    const torch::Tensor& position_ids, const torch::Tensor& inv_freq, double attention_scaling);

/*!
 * \brief Pack the valid rows of a padded token batch down to ragged rows.
 *
 * \param x Contiguous (B, S, ...) tensor of any dtype on CPU or CUDA.
 * \param mask Contiguous bool (B, S) tensor, same device as x.
 * \return A tuple (packed, index, cu_seqlens): packed is (N_kept, ...) with
 *         x's trailing shape/dtype/device, index is int64 (N_kept,) holding the
 *         flat row ids (b * S + s) in row-major order, cu_seqlens is int32
 *         (B + 1,) with the cumulative valid counts per batch row. N_kept is
 *         data-dependent, so CUDA input performs one host sync (like nonzero).
 */
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> PackRows(const torch::Tensor& x,
                                                                 const torch::Tensor& mask);

/*!
 * \brief Restore packed rows into a zero-filled padded tensor (inverse of pack_rows).
 *
 * \param packed Contiguous (N, ...) tensor of any dtype on CPU or CUDA.
 * \param index Contiguous int64 (N,) flat row ids in [0, prod(padded_shape)).
 * \param padded_shape Leading dimensions of the output, e.g. (B, S).
 * \return A newly allocated zero tensor of shape padded_shape + packed.shape[1:].
 *         CUDA does not bounds-check index (no host sync); CPU raises on bad ids.
 */
torch::Tensor Unpad(const torch::Tensor& packed, const torch::Tensor& index,
                    const std::vector<int64_t>& padded_shape);

/*!
 * \brief Per-frame cu_seqlens (int32) for packed vision patches from grid_thw.
 *
 * For each image i with (t, h, w), t frames of h * w patches each are
 * appended: cu = [0, len_0, len_0 + len_1, ...] with sum(t) frames. The output
 * length is data-dependent, so the tiny grid is read on the host (one sync for
 * CUDA input).
 * \param grid_thw Contiguous int32/int64 tensor (num_images, 3) (t, h, w).
 * \return A newly allocated int32 tensor (sum(t) + 1,) on grid_thw's device.
 */
torch::Tensor CuSeqlensFromGrid(const torch::Tensor& grid_thw);

/*!
 * \brief Paged-KV GQA decode attention with split-K (FlashDecoding style).
 *
 * out[b, hq, :] = softmax(sm_scale * q[b, hq] @ K^T) @ V over the first
 * seq_lens[b] tokens of sequence b; kv_head = hq / (Hq / Hk). Token j of
 * sequence b lives in physical block block_table[b, j / block_size] at slot
 * j % block_size. The split ranges are derived from the device seq_lens, so
 * the kernel replays under CUDA Graph with varying lengths.
 *
 * When k_new / v_new (B, Hk, D) are given, token seq_lens[b] - 1 is read from
 * k_new / v_new and the cache is expected to hold only tokens [0, seq_lens[b] - 1);
 * this lets the current token be written into the cache by a later kernel.
 * \param q Contiguous (B, Hq, D) tensor on CPU or CUDA (float32/float16/bfloat16).
 * \param k_cache,v_cache Contiguous (num_blocks, Hk, block_size, D) tensors,
 *        same dtype/device as q; head_dim in {32, 64, 128, 256}.
 * \param block_table Contiguous int32/int64 (B, max_blocks) physical block ids.
 * \param seq_lens Contiguous int32/int64 (B,) valid KV length per sequence.
 * \param sm_scale Scale applied to q @ k^T before softmax.
 * \param k_new,v_new Optional contiguous (B, Hk, D) tensors with q's dtype/device.
 * \return A newly allocated tensor with q's shape/dtype/device.
 */
torch::Tensor AttentionDecode(const torch::Tensor& q, const torch::Tensor& k_cache,
                              const torch::Tensor& v_cache, const torch::Tensor& block_table,
                              const torch::Tensor& seq_lens, double sm_scale,
                              const std::optional<torch::Tensor>& k_new,
                              const std::optional<torch::Tensor>& v_new);

/*!
 * \brief Scatter-write several layers' K/V tokens into paged KV caches at once.
 *
 * For every i and token t::
 *   phys = block_ids[t]; off = offsets[t]
 *   k_cache[layer_ids[i], phys, :, off, :] = ks[i][t]
 *   v_cache[layer_ids[i], phys, :, off, :] = vs[i][t]
 * All layers are copied by a single kernel launch (K and V together), so a
 * forward step can defer every full-attention layer's write and flush once.
 * \param k_cache,v_cache Contiguous (num_layers, num_blocks, Hk, block_size, D)
 *        tensors on CPU or CUDA (float32/float16/bfloat16), updated in place.
 * \param ks,vs Lists of contiguous (T, Hk, D) tensors with the cache's dtype/device.
 * \param layer_ids Cache layer index per ks/vs entry (values in [0, num_layers)).
 * \param block_ids,offsets Contiguous int32/int64 (T,) per-token write indices.
 */
void PagedKvWrite(const torch::Tensor& k_cache, const torch::Tensor& v_cache,
                  const std::vector<torch::Tensor>& ks, const std::vector<torch::Tensor>& vs,
                  const std::vector<int64_t>& layer_ids, const torch::Tensor& block_ids,
                  const torch::Tensor& offsets);

/*!
 * \brief Fused embedding lookup + masked visual-token injection (vision towers).
 *
 * Over the row-major flattened token rows r of ``indices``:
 *   out[r, :] = source[k, :]          if mask[r] (k = number of true masks before r)
 *             = weight[indices[r], :]  otherwise
 * Equivalent to ``masked_scatter(embedding(weight, indices), mask, source)`` in a
 * single pass (no intermediate embedding tensor).
 * \param weight Contiguous 2-D (vocab, hidden) tensor (float32/float16/bfloat16).
 * \param indices Contiguous int32/int64 tensor of any shape on the same device.
 * \param mask Contiguous bool tensor with the same shape as ``indices``.
 * \param source Contiguous 2-D (num_selected, hidden) tensor, same dtype/device as weight.
 * \return A newly allocated tensor of shape indices.shape + (hidden,).
 */
torch::Tensor MaskedEmbeddingLookup(const torch::Tensor& weight, const torch::Tensor& indices,
                                    const torch::Tensor& mask, const torch::Tensor& source);

/*!
 * \brief Sinusoidal timestep embedding for flow matching (pi0.5):
 *   fraction[k] = k / (dim/2 - 1)  (0 when dim/2 == 1)
 *   period[k]   = min_period * (max_period / min_period) ** fraction[k]
 *   out[b, k]          = sin(2*pi/period[k] * time[b])
 *   out[b, dim/2 + k]  = cos(2*pi/period[k] * time[b])
 * computed in fp32 and cast to time.dtype.
 * \param time Contiguous 1-D tensor (B,) on CPU or CUDA (float32/float16/bfloat16).
 * \param dimension Positive even output width.
 * \param min_period Smallest period (pi0.5 default 4e-3).
 * \param max_period Largest period (pi0.5 default 4.0).
 * \return A newly allocated (B, dimension) tensor with time's dtype and device.
 */
torch::Tensor SinusoidalTimeEmbed(const torch::Tensor& time, int64_t dimension, double min_period,
                                  double max_period);

/*!
 * \brief Flow-matching Euler update: y = x + dt * v (pi0.5 action expert),
 * computed in fp32 with a single output rounding.
 * \param x Contiguous floating tensor (float32/float16/bfloat16) on CPU or CUDA.
 * \param v Contiguous tensor with the same shape, dtype and device as x.
 * \param dt Scalar step size (signed).
 * \return A newly allocated tensor with x's shape, dtype and device.
 */
torch::Tensor FlowUpdate(const torch::Tensor& x, const torch::Tensor& v, double dt);

std::vector<torch::Tensor> AttentionGdn(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& a_log,
    const torch::Tensor& dt_bias, double scale, bool use_qk_l2norm, double l2norm_eps,
    const std::optional<torch::Tensor>& initial_state,
    const std::optional<torch::Tensor>& output_state,
    const std::optional<torch::Tensor>& cu_seqlens,
    const std::optional<torch::Tensor>& state_indices,
    const std::optional<torch::Tensor>& output_state_indices);

/*!
 * \brief Symmetric per-token int8 quantization:
 *   scale[r] = max_c |x[r, c]| / 127
 *   q[r, c]  = clamp(round_half_to_even(x[r, c] / scale[r]), -127, 127)
 * with q = 0 and scale = 0 for all-zero rows. Leading dims of x are flattened
 * to rows (r = prod(x.shape[:-1])), so scale has shape x.shape[:-1].
 * \param x Contiguous (..., K) tensor on CPU or CUDA (float32/float16/bfloat16).
 * \return A tuple (q, scale): q int8 with x's shape, scale float32 x.shape[:-1].
 */
std::tuple<torch::Tensor, torch::Tensor> QuantizePerToken(const torch::Tensor& x);

/*!
 * \brief Symmetric per-channel (per-output-row) int8 quantization of a weight:
 * same formula as quantize_per_token with rows = N of a 2-D (N, K) tensor.
 * \param w Contiguous 2-D (N, K) tensor on CPU or CUDA (float32/float16/bfloat16).
 * \return A tuple (q, scale): q int8 (N, K), scale float32 (N,).
 */
std::tuple<torch::Tensor, torch::Tensor> QuantizePerChannel(const torch::Tensor& w);

/*!
 * \brief Dequantize int8: out = q * scale, computed in fp32 and rounded once.
 * \param q Contiguous int8 tensor (..., K) on CPU or CUDA.
 * \param scale Contiguous float32 tensor with shape q.shape[:-1] (per-row) or a
 *        scalar (numel == 1, per-tensor), same device as q.
 * \param out_dtype Optional output dtype (float32 default; float16/bfloat16 allowed).
 * \return A newly allocated tensor with q's shape and the requested dtype.
 */
torch::Tensor Dequantize(const torch::Tensor& q, const torch::Tensor& scale,
                         const std::optional<at::ScalarType>& out_dtype);

/*!
 * \brief Fused SwiGLU + per-token int8 quantization:
 *   y = silu(gate) * up (with silu_and_mul's rounding boundary)
 *   then symmetric per-token quantization of y as in quantize_per_token.
 * \param gate Contiguous floating tensor (float32/float16/bfloat16) on CPU or CUDA.
 * \param up Contiguous tensor with the same shape, dtype and device as gate.
 * \return A tuple (q, scale): q int8 with gate's shape, scale float32 gate.shape[:-1].
 */
std::tuple<torch::Tensor, torch::Tensor> SiluAndMulQuant(const torch::Tensor& gate,
                                                         const torch::Tensor& up);

/*!
 * \brief W8A8 int8 linear: y = (x_q @ w_q^T) dequantized per token / per channel.
 *
 * The dot products accumulate exactly in int32 (Tensor Core mma.sync.m16n8k32
 * via CUTLASS for 16-byte aligned shapes, otherwise a naive int32 kernel), then
 *   y[m, n] = fp32(acc[m, n]) * (x_scale[m] * w_scale[n]) + bias[n]
 * with a single rounding to out_dtype.
 * \param x_q Contiguous int8 (..., K) tensor on CPU or CUDA; leading dims flattened to M.
 * \param x_scale Contiguous float32 x_q.shape[:-1] (per-token) on the same device.
 * \param w_q Contiguous int8 (N, K) tensor on the same device.
 * \param w_scale Contiguous float32 (N,) (per-output-channel) on the same device.
 * \param bias Optional contiguous (N,) float32/float16/bfloat16 tensor.
 * \param out_dtype Optional output dtype (float32 default; float16/bfloat16 allowed).
 * \param out Optional preallocated contiguous output tensor with shape
 *        x_q.shape[:-1] + (N,) and out_dtype's dtype; written in place and returned.
 * \return The output tensor (newly allocated unless ``out`` is given).
 */
torch::Tensor LinearW8A8(const torch::Tensor& x_q, const torch::Tensor& x_scale,
                         const torch::Tensor& w_q, const torch::Tensor& w_scale,
                         const std::optional<torch::Tensor>& bias,
                         const std::optional<at::ScalarType>& out_dtype,
                         const std::optional<torch::Tensor>& out);

/*!
 * \brief Pack int8 / uint8 values in [0, 15] into AWQ int4 order.
 *
 * The last dimension K must be a multiple of 8; each group of 8 consecutive
 * values is packed into one int32 using AWQ's nibble order (output column c
 * lives in nibble (c & 1) * 4 + (c >> 1)). Only the low 4 bits of each input
 * value are used.
 * \param x Contiguous int8 / uint8 tensor (..., K) on CPU or CUDA.
 * \return A newly allocated int32 tensor (..., K / 8).
 */
torch::Tensor PackInt4(const torch::Tensor& x);

/*!
 * \brief Unpack AWQ int4 nibbles back to int8 values in [0, 15].
 *
 * \param packed Contiguous int32 tensor (..., P) on CPU or CUDA.
 * \return A newly allocated int8 tensor (..., P * 8) in the original order.
 */
torch::Tensor UnpackInt4(const torch::Tensor& packed);

/*!
 * \brief Quantize a 2-D weight (N, K) into the AWQ int4 format.
 *
 * Per group g (G input channels) and output channel n, computed in fp32 with
 * the scale rounded to w's dtype before use:
 *   asymmetric: scale = max(max - min, 1e-5) / 15, zp = clamp(rint(-min / scale), 0, 15)
 *   symmetric : scale = max(max(|min|, |max|), 1e-8) / 7, zp = 8
 *   q = clamp(rint(w / scale) + zp, 0, 15)
 * \param w Contiguous 2-D (N, K) tensor on CPU or CUDA (float32/float16/bfloat16);
 *        N % 8 == 0, K % group_size == 0.
 * \param group_size Number of input channels sharing one scale / zero point.
 * \param symmetric Use symmetric quantization (zero point fixed at 8).
 * \return (qweight int32 (K, N/8), scales (K/G, N) with w's dtype, qzeros int32 (K/G, N/8)).
 */
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> QuantizeAwqWeight(const torch::Tensor& w,
                                                                          int64_t group_size,
                                                                          bool symmetric);

/*!
 * \brief Dequantize AWQ int4 weights: out[k, n] = (q - zp) * scale.
 *
 * \param qweight Contiguous int32 (K, N/8) on CPU or CUDA.
 * \param scales Contiguous (K/G, N) float32/float16/bfloat16, same device; G is
 *        inferred as K / scales.size(0).
 * \param qzeros Contiguous int32 (K/G, N/8), same device.
 * \return A newly allocated (K, N) tensor with scales' dtype.
 */
torch::Tensor AwqDequantize(const torch::Tensor& qweight, const torch::Tensor& scales,
                            const torch::Tensor& qzeros);

/*!
 * \brief Symmetric per-token per-group int8 activation quantization (W4A8).
 *
 * For every row m and group g of G contiguous channels:
 *   scale[m, g] = max_k |x[m, k]| / 127
 *   q[m, k]     = clamp(round_half_to_even(x[m, k] / scale[m, g]), -127, 127)
 * All-zero groups yield scale = 0 and q = 0.
 * \param x Contiguous 2-D (M, K) tensor on CPU or CUDA (float32/float16/bfloat16);
 *        K % group_size == 0.
 * \param group_size Group width (must match the weight's AWQ group size).
 * \return (q int8 (M, K), scale float32 (M, K / G)).
 */
std::tuple<torch::Tensor, torch::Tensor> QuantizePerTokenGroupInt8(const torch::Tensor& x,
                                                                   int64_t group_size);

/*!
 * \brief W4A16 AWQ linear: y = x @ dequant(qweight, scales, qzeros)^T + bias.
 *
 * \param x Contiguous activation (..., K) on CPU or CUDA; float16 / bfloat16
 *        use the Tensor Core path, float32 uses a naive reference path.
 * \param qweight AWQ int4 weights int32 (K, N/8), same device.
 * \param scales Per-group scales (K/G, N) with x's dtype, same device; G is
 *        inferred as K / scales.size(0).
 * \param qzeros AWQ zero points int32 (K/G, N/8), same device.
 * \param bias Optional 1-D (N,) bias (float32/float16/bfloat16), same device.
 * \param out_dtype Optional output dtype (float32 default, float16, bfloat16).
 * \return Output tensor (..., N) with out_dtype.
 */
torch::Tensor LinearW4A16(const torch::Tensor& x, const torch::Tensor& qweight,
                          const torch::Tensor& scales, const torch::Tensor& qzeros,
                          const std::optional<torch::Tensor>& bias,
                          const std::optional<at::ScalarType>& out_dtype);

/*!
 * \brief W4A8 AWQ linear: y = (x_q @ dequant(qweight, w_scales, w_qzeros)^T) scaled + bias.
 *
 * The AWQ int4 weight is unpacked to int8 (q - zp) and multiplied with int8
 * activations through int8 Tensor Cores (exact int32 accumulation per k-tile).
 * At each group boundary the int32 accumulator is converted to fp32 and scaled
 * by w_scale[g, n] * x_scale[m, g or token]; bias is added in fp32 and the
 * result is rounded once to out_dtype. group_size must be a multiple of 32 for
 * the Tensor Core path; other group sizes use a naive scalar kernel.
 *
 * \param x_q Contiguous int8 (..., K) on CPU or CUDA.
 * \param x_scale Contiguous float32 (...,) per-token or (..., K/G) per-token
 *        per-group, same device.
 * \param qweight AWQ int4 weights int32 (K, N/8), same device.
 * \param w_scales Contiguous float32 per-group scales (K/G, N), same device.
 * \param w_qzeros AWQ zero points int32 (K/G, N/8), same device.
 * \param bias Optional 1-D (N,) bias (float32/float16/bfloat16), same device.
 * \param out_dtype Optional output dtype (float32 default, float16, bfloat16).
 * \return Output tensor (..., N) with out_dtype.
 */
torch::Tensor LinearW4A8(const torch::Tensor& x_q, const torch::Tensor& x_scale,
                         const torch::Tensor& qweight, const torch::Tensor& w_scales,
                         const torch::Tensor& w_qzeros,
                         const std::optional<torch::Tensor>& bias,
                         const std::optional<at::ScalarType>& out_dtype);

/*!
 * \brief MoE router top-k: softmax over all experts, then top-k selection.
 *
 * For every row (leading dims of logits flattened):
 *   w = softmax(fp32(logits)) over the expert dimension
 *   (topk_weights, topk_ids) = k largest entries of w, ties broken by the lower
 *   expert index; when normalize is true the selected weights are divided by
 *   their sum (sum <= 0 leaves them at 0).
 * \param logits Contiguous (..., E) tensor on CPU or CUDA (float32/float16/bfloat16).
 * \param k Number of selected experts, 1 <= k <= E.
 * \param normalize Renormalize the top-k weights to sum to 1 (norm_topk_prob).
 * \return (weights float32, ids int32), each logits.shape[:-1] + (k,).
 */
std::tuple<torch::Tensor, torch::Tensor> TopkSoftmax(const torch::Tensor& logits, int64_t k,
                                                     bool normalize);

/*!
 * \brief Shared-expert sigmoid gate (Qwen2Moe / Qwen4):
 *   y = out * sigmoid(x @ weight)
 * with the dot product and sigmoid computed in fp32 and a single rounding to
 * out's dtype.
 * \param x Contiguous (..., H) tensor on CPU or CUDA (float32/float16/bfloat16).
 * \param weight Contiguous (H,) tensor, same dtype/device as x.
 * \param out Contiguous tensor with the same shape, dtype and device as x.
 * \return A newly allocated tensor with out's shape, dtype and device.
 */
torch::Tensor SharedExpertGate(const torch::Tensor& x, const torch::Tensor& weight,
                               const torch::Tensor& out);

/*!
 * \brief MoE expert block alignment (vLLM / flashinfer layout).
 *
 * Counts the flat assignments of topk_ids (assignment i = token * k + slot) per
 * expert and pads every expert's count up to a multiple of block_size so each
 * grouped-GEMM block belongs to a single expert.
 * \param topk_ids Contiguous int32/int64 tensor of any shape on CPU or CUDA
 *        (values in [0, num_experts); checked on CPU, unchecked on CUDA).
 * \param num_experts Number of experts (>= 1; CUDA shared memory allows <= 4095).
 * \param block_size Rows per grouped-GEMM block (>= 1).
 * \return (sorted_token_ids, expert_ids, num_tokens_post_pad):
 *   - sorted_token_ids int32 (max_blocks * block_size,): flat assignment ids
 *     grouped by expert; padding slots hold the sentinel numel(topk_ids);
 *   - expert_ids int32 (max_blocks,): expert index of each block, -1 for blocks
 *     past num_tokens_post_pad;
 *   - num_tokens_post_pad int32 (1,): number of padded rows actually used.
 *   Order within an expert is unspecified (CUDA uses atomics).
 */
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> MoeAlignBlockSize(
    const torch::Tensor& topk_ids, int64_t num_experts, int64_t block_size);

/*!
 * \brief Gather token rows into the padded expert order produced by
 * moe_align_block_size.
 *
 * out[p] = x[sorted_token_ids[p] // topk] for valid ids (< num_tokens * topk),
 * and zeros for padding sentinels (ids >= num_tokens * topk or < 0). Rows are
 * copied as raw bytes, so any dtype is supported.
 * \param x Contiguous (T, ...) tensor on CPU or CUDA.
 * \param sorted_token_ids Contiguous int32/int64 (P,) tensor on the same device.
 * \param topk Top-k per token (assignment id = token * topk + slot).
 * \return A newly allocated (P, ...) tensor with x's trailing shape and dtype.
 */
torch::Tensor MoePermute(const torch::Tensor& x, const torch::Tensor& sorted_token_ids,
                         int64_t topk);

/*!
 * \brief Grouped expert GEMM over block-aligned rows.
 *
 * Block b (rows [b * block_m, (b + 1) * block_m)) uses expert expert_ids[b]:
 *   y[r, n] = sum_k x[r, k] * weight[e, n, k] + bias[e, n]
 * accumulated in fp32 with a single rounding. Blocks with expert id < 0 or
 * >= E are zero-filled (no bias). block_m in {8, 16, 32, 64} uses a shared
 * memory tiled kernel; other block sizes fall back to a per-row kernel.
 * \param x Contiguous (M, K) tensor on CPU or CUDA (float32/float16/bfloat16).
 * \param weight Contiguous (E, N, K) tensor, same dtype/device as x.
 * \param expert_ids Contiguous int32/int64 (ceil(M / block_m),) on the same device.
 * \param block_m Rows per block (must match moe_align_block_size's block_size).
 * \param bias Optional contiguous (E, N) tensor, same dtype/device as x.
 * \param num_rows Optional scalar int32/int64 tensor on the same device (e.g.
 *        moe_align_block_size's num_tokens_post_pad): blocks starting at or
 *        after this row count are skipped and rows at/after it are zero-filled.
 *        Read on device so decode avoids padding-block work without a host sync.
 * \return A newly allocated (M, N) tensor with x's dtype and device.
 */
torch::Tensor GroupedGemm(const torch::Tensor& x, const torch::Tensor& weight,
                          const torch::Tensor& expert_ids, int64_t block_m,
                          const std::optional<torch::Tensor>& bias,
                          const std::optional<torch::Tensor>& num_rows);

/*!
 * \brief Weighted unpermute-sum of expert outputs back to token order.
 *
 * out[t] = sum over padded rows p whose assignment id (sorted_token_ids[p])
 * maps to token t (token = id / topk, slot = id % topk) of
 *   topk_weights[t, slot] * x[p]
 * accumulated in fp32 with a single rounding; padding sentinels (id < 0 or
 * id >= num_tokens * topk) are skipped. CUDA accumulates with fp32 atomics into
 * a temporary buffer, so summation order is unspecified.
 * \param x Contiguous (P, H) tensor on CPU or CUDA (float32/float16/bfloat16).
 * \param topk_weights Contiguous float32 (num_tokens, topk) on the same device.
 * \param sorted_token_ids Contiguous int32/int64 (P,) on the same device.
 * \param topk Top-k per token.
 * \param num_tokens Number of output tokens T.
 * \return A newly allocated (num_tokens, H) tensor with x's dtype and device.
 */
torch::Tensor MoeSumReduce(const torch::Tensor& x, const torch::Tensor& topk_weights,
                           const torch::Tensor& sorted_token_ids, int64_t topk,
                           int64_t num_tokens);

/*!
 * \brief Weighted sum over the top-k dimension:
 *   out[..., h] = sum_j weights[..., j] * x[..., j, h]
 * accumulated in fp32 with a single rounding.
 * \param x Contiguous (..., topk, H) tensor on CPU or CUDA (float32/float16/bfloat16).
 * \param weights Contiguous float32 tensor with shape x.shape[:-1], same device.
 * \return A newly allocated (..., H) tensor with x's dtype and device.
 */
torch::Tensor MoeTopkSum(const torch::Tensor& x, const torch::Tensor& weights);

/*!
 * \brief Quantized W8A8 grouped expert GEMM over block-aligned rows.
 *
 * Block b (rows [b * block_m, (b + 1) * block_m)) uses expert expert_ids[b]:
 *   y[r, n] = fp32(sum_k x_q[r, k] * w_q[e, n, k]) * (x_scale[r] * w_scale[e, n])
 *             + bias[e, n]
 * The int8 dot products accumulate exactly in int32 (Tensor Core
 * mma.sync.m16n8k32 for block_m in {16, 32, 64} with K % 32 == 0 and 16-byte
 * aligned tensors, otherwise a naive int32 kernel), then the result is rounded
 * once to out_dtype. Blocks with expert id < 0 or >= E, blocks starting at or
 * after num_rows and rows at/after num_rows are zero-filled (without bias).
 * \param x_q Contiguous int8 (M, K) tensor on CPU or CUDA.
 * \param x_scale Contiguous float32 (M,) per-token scale, same device.
 * \param w_q Contiguous int8 (E, N, K) tensor, same device.
 * \param w_scale Contiguous float32 (E, N) per-expert per-channel scale, same device.
 * \param expert_ids Contiguous int32/int64 (ceil(M / block_m),) on the same device.
 * \param block_m Rows per block (must match moe_align_block_size's block_size).
 * \param bias Optional contiguous (E, N) float32/float16/bfloat16 tensor.
 * \param num_rows Optional scalar int32/int64 tensor on the same device (e.g.
 *        moe_align_block_size's num_tokens_post_pad), read on device.
 * \param out_dtype Optional output dtype (float32 default; float16/bfloat16 allowed).
 * \return A newly allocated (M, N) tensor with out_dtype.
 */
torch::Tensor GroupedGemmW8A8(const torch::Tensor& x_q, const torch::Tensor& x_scale,
                              const torch::Tensor& w_q, const torch::Tensor& w_scale,
                              const torch::Tensor& expert_ids, int64_t block_m,
                              const std::optional<torch::Tensor>& bias,
                              const std::optional<torch::Tensor>& num_rows,
                              const std::optional<at::ScalarType>& out_dtype);

/*!
 * \brief Quantized AWQ W4A8 grouped expert GEMM over block-aligned rows.
 *
 * Block b (rows [b * block_m, (b + 1) * block_m)) uses expert expert_ids[b]:
 *   y[r, n] = sum_g (sum_{k in g} x_q[r, k] * (q[e, k, n] - zp[e, g, n]))
 *             * w_scales[e, g, n] * x_scale[r or (r, g)] + bias[e, n]
 * The AWQ int4 weight is unpacked to int8 (q - zp) and multiplied with int8
 * activations through int8 Tensor Cores with exact int32 accumulation per
 * k-tile; at each group boundary the int32 accumulator is converted to fp32
 * and scaled. The Tensor Core path requires block_m in {16, 32, 64} and
 * group_size % 32 == 0; other shapes use a naive scalar kernel. Blocks with
 * expert id < 0 or >= E, blocks starting at or after num_rows and rows
 * at/after num_rows are zero-filled (without bias).
 * \param x_q Contiguous int8 (M, K) tensor on CPU or CUDA.
 * \param x_scale Contiguous float32 (M,) per-token or (M, K/G) per-token
 *        per-group scale, same device.
 * \param qweight Contiguous int32 AWQ weights (E, K, N/8), same device.
 * \param w_scales Contiguous float32 per-group scales (E, K/G, N), same device.
 * \param w_qzeros Contiguous int32 AWQ zero points (E, K/G, N/8), same device.
 * \param expert_ids Contiguous int32/int64 (ceil(M / block_m),) on the same device.
 * \param block_m Rows per block (must match moe_align_block_size's block_size).
 * \param bias Optional contiguous (E, N) float32/float16/bfloat16 tensor.
 * \param num_rows Optional scalar int32/int64 tensor on the same device, read on device.
 * \param out_dtype Optional output dtype (float32 default; float16/bfloat16 allowed).
 * \return A newly allocated (M, N) tensor with out_dtype.
 */
torch::Tensor GroupedGemmW4A8(const torch::Tensor& x_q, const torch::Tensor& x_scale,
                              const torch::Tensor& qweight, const torch::Tensor& w_scales,
                              const torch::Tensor& w_qzeros, const torch::Tensor& expert_ids,
                              int64_t block_m, const std::optional<torch::Tensor>& bias,
                              const std::optional<torch::Tensor>& num_rows,
                              const std::optional<at::ScalarType>& out_dtype);

}  // namespace tinyops

#endif  // TINYOPS_OPS_H_
