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
 * \brief Gated GELU: y = gelu(x[..., :N]) * x[..., N:] (exact erf GELU).
 */
torch::Tensor GeluAndMul(const torch::Tensor& x);

/*!
 * \brief Gated GELU (tanh approximation): y = gelu_tanh(x[..., :N]) * x[..., N:].
 */
torch::Tensor GeluTanhAndMul(const torch::Tensor& x);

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
 *   out[b, t, c] = act(sum_{l=0}^{K-1} weight[c, 0, K-1-l] * x[b, t-l*d, c])
 * where d = dilation (dilation = 1 is the standard causal conv).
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
 * \param dilation Positive dilation factor (default 1).
 * \return Three newly allocated contiguous tensors of shapes (B, S, s_i) or (T, s_i).
 */
std::vector<torch::Tensor> CausalConv(const torch::Tensor& x, const torch::Tensor& weight,
                                      const std::vector<int64_t>& split_sizes,
                                      const std::string& activation,
                                      const std::optional<torch::Tensor>& cu_seqlens,
                                      int64_t dilation = 1);

/*!
 * \brief Incremental single-token causal Conv1d decode with an in-place conv state.
 *
 * For each batch row b (state slot s = state_indices[b] or b), with
 * state_len = (K - 1) * dilation and d = dilation:
 *   out[b, c] = act(sum_{j=0}^{K-2} weight[c, 0, j] * conv_state[s, c, j * d]
 *                   + weight[c, 0, K-1] * x[b, c])
 *   conv_state[s, c, 0..state_len-2] = conv_state[s, c, 1..state_len-1]
 *   conv_state[s, c, state_len-1] = x[b, c]
 * The state holds the last (K - 1) * d inputs per channel in chronological order
 * (oldest first), so feeding a sequence token by token from a zero state matches
 * the full dilated causal_conv prefill output. state_indices maps batch rows to
 * state pool slots (CUDA Graph compatible; values must be in [0, num_slots)).
 * \param x Contiguous (B, C) or (B, 1, C) tensor on CPU or CUDA
 *        (float32/float16/bfloat16).
 * \param conv_state Contiguous (num_slots, C, (K - 1) * dilation) tensor, same
 *        dtype/device as x, updated in place.
 * \param weight Contiguous depthwise weight (C, 1, K), same dtype and device as x.
 * \param split_sizes Three non-negative widths summing to C.
 * \param activation Activation name ("silu", "gelu" or "gelu_tanh").
 * \param state_indices Optional int32/int64 (B,) state pool indices.
 * \param dilation Positive dilation factor (default 1).
 * \return Three newly allocated contiguous tensors of shapes (B, s_i) or (B, 1, s_i).
 */
std::vector<torch::Tensor> CausalConvDecode(const torch::Tensor& x,
                                            const torch::Tensor& conv_state,
                                            const torch::Tensor& weight,
                                            const std::vector<int64_t>& split_sizes,
                                            const std::string& activation,
                                            const std::optional<torch::Tensor>& state_indices,
                                            int64_t dilation = 1);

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
 * \brief Grouped Gemma RMSNorm: the last dimension H is split into groups of
 * ``group_size`` elements and variance is computed per (token, group) chunk:
 *   y[..., i] = x[..., i] * rsqrt(mean_{j in group(i)}(x[..., j]^2) + eps)
 *               * (1 + weight[i])
 * With ``group_size == H`` this reduces to ``gemma_rmsnorm``. Used by Qwen4 mHC
 * (``hc * hidden`` split into ``hc`` groups of ``hidden``) and PLE.
 * \param x Contiguous floating point tensor (float32/float16/bfloat16) on CPU or CUDA, shape (..., H).
 * \param weight Contiguous 1-D tensor of shape (H,), same dtype and device as x.
 * \param group_size Elements per variance group; must be > 0 and divide H.
 * \param eps Small constant added to the mean of squares before rsqrt.
 * \return A newly allocated tensor with the same shape, dtype and device as x.
 */
torch::Tensor GroupedGemmaRmsNorm(const torch::Tensor& x, const torch::Tensor& weight,
                                  int64_t group_size, double eps);

/*!
 * \brief Qwen4 mHC low-rank mix:
 *   a = (x @ w_down^T) / hc; t = cast(silu(a)); g = sigmoid(t @ w_up^T);
 *   y = mean_hc(g * x.reshape(..., hc, hs))
 * with K = hc * hs (e.g. hc=4 streams of hidden=2560), w_down (L, K), w_up (K, L).
 * The intermediate ``t`` is rounded to x's dtype before the up GEMM (matching
 * sglang's fused_hc_mix); the final result is rounded once to x's dtype.
 * \param x Contiguous tensor (..., K) on CPU or CUDA (float32/float16/bfloat16).
 * \param w_down Contiguous (L, K) tensor, same dtype and device as x.
 * \param w_up Contiguous (K, L) tensor, same dtype and device as x.
 * \param hc Number of hyper-connection streams (>= 1, must divide K).
 * \return A newly allocated (..., K / hc) tensor with x's dtype and device.
 */
torch::Tensor HcMix(const torch::Tensor& x, const torch::Tensor& w_down,
                    const torch::Tensor& w_up, int64_t hc);

/*!
 * \brief mHC gated-residual combine (Qwen4):
 *   g[..., c] = 2 * sigmoid(normed_residual @ inject_weight[c]^T / hc)
 *   out[..., c*hs + i] = residual[..., c*hs + i] + g[..., c] * block_output[..., i]
 * with fp32 accumulation and a single rounding to residual's dtype (matches
 * sglang's ``GatedResidual._combine_compute`` / ``hc_combine``).
 * \param block_output Contiguous tensor (..., hs) on CPU or CUDA (float32/float16/bfloat16).
 * \param residual Contiguous tensor (..., hc * hs), same dtype and device as block_output.
 * \param normed_residual Contiguous tensor with the same shape/dtype/device as residual.
 * \param inject_weight Contiguous (hc, hc * hs) tensor, same dtype and device as residual.
 * \param hc Number of hyper-connection streams (>= 1, must divide residual's last dim).
 * \return A newly allocated tensor with the same shape, dtype and device as residual.
 */
torch::Tensor HcCombine(const torch::Tensor& block_output, const torch::Tensor& residual,
                        const torch::Tensor& normed_residual, const torch::Tensor& inject_weight,
                        int64_t hc);

/*!
 * \brief Fused mHC combine + per-branch GemmaRMSNorm (group_size = hs):
 *   combined   = hc_combine(block_output, residual, normed_residual, inject_weight, hc)
 *   normalized = grouped_gemma_rmsnorm(combined, norm_weight, hs, eps)
 * The RMSNorm reads the combined residual rounded to residual's dtype (matching
 * sglang's ``hc_combine_norm`` / ``hc_combine_apply_norm``).
 * \param block_output Contiguous tensor (..., hs) on CPU or CUDA (float32/float16/bfloat16).
 * \param residual Contiguous tensor (..., hc * hs), same dtype and device as block_output.
 * \param normed_residual Contiguous tensor with the same shape/dtype/device as residual.
 * \param inject_weight Contiguous (hc, hc * hs) tensor, same dtype and device as residual.
 * \param norm_weight Contiguous 1-D tensor (hc * hs,), same dtype and device as residual.
 * \param hc Number of hyper-connection streams (>= 1, must divide residual's last dim).
 * \param eps Small constant added to the per-branch mean of squares before rsqrt.
 * \return A tuple (combined, normalized), each with residual's shape, dtype and device.
 */
std::tuple<torch::Tensor, torch::Tensor> HcCombineNorm(
    const torch::Tensor& block_output, const torch::Tensor& residual,
    const torch::Tensor& normed_residual, const torch::Tensor& inject_weight,
    const torch::Tensor& norm_weight, int64_t hc, double eps);

/*!
 * \brief Fused mHC head: RMSNorm + Linear + sigmoid gate + weighted stream sum
 * (DeepSeek V4 / Ernie 5.5 ``hc_head``, matches sglang's ``fused_hc_head``):
 *   mean_sq   = mean(x^2) over hc * hs
 *   rsqrt     = rsqrt(mean_sq + norm_eps)   (eps_outside_sqrt: 1 / (sqrt(mean_sq) + norm_eps))
 *   pre[c]    = sigmoid((x . hc_fn[c]) * rsqrt * hc_scale + hc_base[c]) + hc_eps
 *   y[..., d] = sum_c pre[c] * x[..., c, d]
 * All math is fp32; y is rounded once to x's dtype.
 * \param x Contiguous tensor (..., hc, hs) on CPU or CUDA (float32/float16/bfloat16).
 * \param hc_fn Contiguous float32 (hc, hc * hs) tensor on the same device as x.
 * \param hc_scale Contiguous float32 tensor holding exactly 1 value, same device as x.
 * \param hc_base Contiguous float32 (hc,) tensor, same device as x.
 * \param norm_eps Small constant added to the mean of squares before rsqrt (>= 0).
 * \param hc_eps Constant added after the sigmoid gate.
 * \param eps_outside_sqrt When true, normalize by 1 / (sqrt(mean_sq) + norm_eps).
 * \return A newly allocated tensor of shape (..., hs) with x's dtype and device.
 */
torch::Tensor FusedHcHead(const torch::Tensor& x, const torch::Tensor& hc_fn,
                          const torch::Tensor& hc_scale, const torch::Tensor& hc_base,
                          double norm_eps, double hc_eps, bool eps_outside_sqrt);

/*!
 * \brief Qwen4 PLE n-gram hash: 3-token context window -> 16 int64 embedding ids.
 *
 * For each context row (t0, t1, t2) (oldest -> newest):
 *   p1 = (t1 == eos_token_id) ? eos_token_id : t1
 *   p2 = (t0 == eos_token_id || t1 == eos_token_id) ? eos_token_id : t0
 *   mixed2 = (t2 * multipliers[0]) ^ (p1 * multipliers[1])   # 2-gram, heads 0..7
 *   mixed3 = mixed2 ^ (p2 * multipliers[2])                  # 3-gram, heads 8..15
 *   id[h]  = torch.remainder(mixed, vocab_sizes[h]) + offsets[h]
 * with 64-bit two's-complement wrapping for the products and xor (matching
 * sglang's fused_qwen4_ngram_hash / Qwen4ExpNGramEmbedding._hash_contexts).
 * \param contexts Contiguous int64 (tokens, 3) tensor on CPU or CUDA.
 * \param multipliers Contiguous int64 (3,) tensor on the same device.
 * \param vocab_sizes Contiguous int64 (16,) tensor on the same device; every value
 *        must be > 0 (validated on CPU; CUDA does not sync to check).
 * \param offsets Contiguous int64 (16,) tensor on the same device.
 * \param eos_token_id End-of-sequence token id used to mask history positions.
 * \return A newly allocated int64 (tokens, 16) tensor on contexts' device.
 */
torch::Tensor Qwen4NgramHash(const torch::Tensor& contexts, const torch::Tensor& multipliers,
                             const torch::Tensor& vocab_sizes, const torch::Tensor& offsets,
                             int64_t eos_token_id);

/*!
 * \brief Qwen4 PLE gated value: out[t, c, h] = gate_activation(gate[t, c, 0]) * value[t, h].
 *
 * gate: (tokens, hc, 1), value: (tokens, hidden), out: (tokens, hc, hidden);
 * intermediate rounding boundaries match sglang's qwen4_gate.py (bf16 there,
 * input dtype here; magnitude is not rounded in gate_value).
 */
torch::Tensor Qwen4GateValue(const torch::Tensor& gate, const torch::Tensor& value);

/*!
 * \brief Qwen4 PLE gated value with a hidden-dim dot-product gate:
 *   product = round(key * query), gate = round(sum_h product) * hidden^-0.5,
 *   out[t, c, h] = gate_activation(gate) * value[t, h].
 *
 * key/query: (tokens, hc, hidden), value: (tokens, hidden), out: (tokens, hc, hidden).
 * Every intermediate result (including max(|gate|, 1e-6)) is rounded to the
 * input dtype, matching sglang's qwen4_gate_reduce kernel.
 */
torch::Tensor Qwen4GateReduce(const torch::Tensor& key, const torch::Tensor& query,
                              const torch::Tensor& value);

/*!
 * \brief Qwen4 PLE n-gram embedding gather + scale + flatten.
 *
 * weight: contiguous (num_rows, head_dim), ids: contiguous int32/int64 with
 * last dim = heads, out shape = ids.shape[:-1] + (heads * head_dim,).
 * Ids outside [vocab_start, vocab_end) (this rank's TP shard) produce zero
 * rows; in-range ids read weight[id - vocab_start] * weight_scale.
 */
torch::Tensor NgramEmbeddingGather(const torch::Tensor& weight, const torch::Tensor& ids,
                                   int64_t vocab_start, int64_t vocab_end, double weight_scale);

/*!
 * \brief Qwen4 PLE short-conv state preparation:
 *   conv_input (B, C, state_len + 1) = [state[state_indices[b]], x[b]]
 * and advance real slots (slot != 0) in place: state[slot] = conv_input[..., 1:].
 */
torch::Tensor ShortConvState(const torch::Tensor& state, const torch::Tensor& state_indices,
                             const torch::Tensor& x);

/*!
 * \brief Qwen4 PLE packed varlen dilated depthwise causal conv with state pool.
 *
 * x: (T, C), weight: (C, 1, K), state: (num_slots, C, state_len) with
 * state_len = (K - 1) * dilation in [1, 16]. Reads state[state_indices[req]]
 * as history, applies activation (after rounding the conv result to x dtype)
 * and writes back the last state_len inputs of every non-empty request into
 * state[state_indices[req]] (slot 0 is never written). Optional track_indices
 * / track_offsets write the same windows (at track_offsets) into radix slots.
 */
torch::Tensor ShortConvVarlen(const torch::Tensor& x, const torch::Tensor& weight,
                              const torch::Tensor& state, const torch::Tensor& state_indices,
                              const torch::Tensor& query_start_loc, const torch::Tensor& req_indices,
                              const torch::Tensor& token_offsets, int64_t dilation,
                              const std::string& activation,
                              const std::optional<torch::Tensor>& track_indices,
                              const std::optional<torch::Tensor>& track_offsets);

/*!
 * \brief Qwen4 PLE MTP draft verification conv.
 *
 * x/residual: (B * width, C), weight: (C, 1, K), state: (num_slots, C, state_len)
 * with state_len = (K - 1) * dilation in [0, 16], valid: (B * width,) bool.
 * Computes conv over [state, x] per request and step, rounds the conv result to
 * x dtype, applies activation, rounds again, adds residual and zeroes invalid
 * tokens. Optionally writes per-step state windows (cache_row, step, C,
 * state_len) into intermediate (rows, width, C, state_len), zeroed for invalid
 * steps; intermediate_state_indices selects the cache row per request.
 * The main state is not modified.
 */
torch::Tensor ShortConvVerify(const torch::Tensor& x, const torch::Tensor& residual,
                              const torch::Tensor& weight, const torch::Tensor& state,
                              const torch::Tensor& state_indices, const torch::Tensor& valid,
                              int64_t width, int64_t dilation, const std::string& activation,
                              const std::optional<torch::Tensor>& intermediate,
                              const std::optional<torch::Tensor>& intermediate_state_indices);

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
 * \param sink Optional contiguous float32 (Hq,) attention-sink logits: a virtual
 *        key added to the softmax denominator (no value contribution).
 * \param k_cache,v_cache Optional paged KV cache (num_blocks, Hk, block_size, D)
 *        holding each sequence's cached prefix tokens.
 * \param block_tables Optional int32/int64 (B, max_blocks) physical block ids per
 *        sequence (row b maps to sequence b of the ragged query batch).
 * \param prefix_lens Optional int32/int64 (B,) cached prefix token count per
 *        sequence; with paged KV the suffix ``k`` / ``v`` rows align 1:1 with the
 *        query rows (``cu_seqlens_q``), so key ``j`` comes from the paged cache
 *        for ``j < prefix_len`` and from the suffix rows afterwards.
 * \param kv_splits Optional number of KV-tile splits (>1 enables the split-K
 *        path, paged ragged inputs only): KV tiles are partitioned across CTAs
 *        and combined by a reduction kernel, for short suffix queries over long
 *        cached prefixes.
 * \return A newly allocated tensor with q's shape, dtype and device.
 */
torch::Tensor AttentionPrefill(const torch::Tensor& q, const torch::Tensor& k,
                               const torch::Tensor& v, bool is_causal, double sm_scale,
                               const std::optional<torch::Tensor>& cu_seqlens_q,
                               const std::optional<torch::Tensor>& cu_seqlens_k,
                               const std::optional<torch::Tensor>& sink,
                               const std::optional<torch::Tensor>& k_cache,
                               const std::optional<torch::Tensor>& v_cache,
                               const std::optional<torch::Tensor>& block_tables,
                               const std::optional<torch::Tensor>& prefix_lens,
                               int64_t kv_splits);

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
 * \param sink Optional contiguous float32 (Hq,) attention-sink logits: a virtual
 *        key added to the softmax denominator (no value contribution), applied
 *        once after all keys of a row are merged.
 * \return A newly allocated tensor with q's shape/dtype/device.
 */
torch::Tensor AttentionDecode(const torch::Tensor& q, const torch::Tensor& k_cache,
                              const torch::Tensor& v_cache, const torch::Tensor& block_table,
                              const torch::Tensor& seq_lens, double sm_scale,
                              const std::optional<torch::Tensor>& k_new,
                              const std::optional<torch::Tensor>& v_new,
                              const std::optional<torch::Tensor>& sink);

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
 * \brief CPU W4A8 AWQ GEMV over a transposed host-resident weight.
 *
 * Weight layout: qweight_t is int32 (N/8, K) contiguous, the transpose of the
 * GPU AWQ layout (K, N/8), with AWQ nibble order and fixed zero point 8. For
 * every output channel n and token m:
 *   y[m, n] = scales[n] * sum_k x[m, k] * (q[n, k] - 8)
 * \param x Contiguous 2-D (M, K) tensor on CPU (float32 / float16 / bfloat16).
 * \param qweight_t Contiguous int32 (N/8, K) tensor on CPU.
 * \param scales Contiguous float32 (N,) tensor on CPU.
 * \return A newly allocated (M, N) tensor with x's dtype.
 */
torch::Tensor AwqGemvCpu(const torch::Tensor& x, const torch::Tensor& qweight_t,
                         const torch::Tensor& scales);

/*!
 * \brief Fused CPU MoE expert over host-resident transposed AWQ weights.
 *
 * For each assignment ``a`` (``token_ids[a]``, ``expert_ids[a]``,
 * ``weights[a]``) computes the SwiGLU expert
 * ``down(silu(gate(x)) * up(x))`` in fp32 and accumulates
 * ``weights[a] * expert_out`` into ``out[token_ids[a]]``.
 * \param x Contiguous CPU (T, hidden) activation (float32 / float16 / bfloat16).
 * \param gate_up_qweight_t Contiguous int32 (E, 2*I/8, hidden) transposed AWQ weights.
 * \param gate_up_scales Contiguous float32 (E, 2*I) per-channel scales.
 * \param down_qweight_t Contiguous int32 (E, hidden/8, I) transposed AWQ weights.
 * \param down_scales Contiguous float32 (E, hidden) per-channel scales.
 * \param token_ids Contiguous 1-D int32/int64 assignment token indices.
 * \param expert_ids Contiguous 1-D int32/int64 assignment expert indices.
 * \param weights Contiguous float32 (A,) routing weights.
 * \return A newly allocated float32 (T, hidden) tensor.
 */
torch::Tensor AwqMoeCpu(const torch::Tensor& x, const torch::Tensor& gate_up_qweight_t,
                        const torch::Tensor& gate_up_scales, const torch::Tensor& down_qweight_t,
                        const torch::Tensor& down_scales, const torch::Tensor& token_ids,
                        const torch::Tensor& expert_ids, const torch::Tensor& weights);

/*!
 * \brief Per-assignment CPU MoE expert outputs over host-resident AWQ weights.
 *
 * Like :func:`AwqMoeCpu` but returns the routed expert output of every
 * assignment separately instead of scattering the weighted sum into tokens:
 *   out[a, :] = round_to_x_dtype(down(silu(gate(x[token_ids[a]])) * up(...)))
 * \return A newly allocated float32 (A, hidden) tensor holding x-dtype-rounded
 *         expert outputs.
 */
torch::Tensor AwqMoeCpuAssign(const torch::Tensor& x, const torch::Tensor& gate_up_qweight_t,
                              const torch::Tensor& gate_up_scales,
                              const torch::Tensor& down_qweight_t,
                              const torch::Tensor& down_scales, const torch::Tensor& token_ids,
                              const torch::Tensor& expert_ids);

/*!
 * \brief Fused CPU reduction for hybrid CPU+GPU MoE.
 *
 * Combines precomputed GPU hot-expert outputs with CPU cold-expert outputs and
 * reduces the weighted top-k terms in slot order, returning a tensor in the
 * same dtype as ``x``.
 *
 * \param hot_assign float32 (T, top_k, hidden) rounded GPU outputs per assignment
 * \param x input activations (T, hidden)
 * \param gate_up_qweight_t / gate_up_scales host AWQ gate_up weights
 * \param down_qweight_t / down_scales host AWQ down weights
 * \param expert_ids (T, top_k) expert ids (hot or cold)
 * \param weights (T, top_k) float32 routing weights
 * \param slot_of_id (E,) int32 expert -> GPU slot (>=0 hot, <0 cold)
 * \param hit_counts (E,) int64 routing histogram, updated in place
 */
torch::Tensor AwqMoeHybridCpu(const torch::Tensor& hot_assign, const torch::Tensor& x,
                              const torch::Tensor& gate_up_qweight_t,
                              const torch::Tensor& gate_up_scales,
                              const torch::Tensor& down_qweight_t,
                              const torch::Tensor& down_scales, const torch::Tensor& expert_ids,
                              const torch::Tensor& weights, const torch::Tensor& slot_of_id,
                              const torch::Tensor& hit_counts);

/*!
 * \brief Map expert ids to GPU cache slots and update the per-layer LRU cache.
 *
 * All state is read and written on the device so the op can run inside a CUDA
 * graph. ``ids`` length must not exceed the number of slots, which guarantees
 * every distinct requested expert is either a hit or accepted into a slot.
 *
 * \param ids (A,) int32/int64 CUDA expert ids (A <= slots).
 * \param expert_slot (E,) int32 expert -> slot (-1 when not cached), updated.
 * \param slot_expert (S,) int32 slot -> expert (-1 when free), updated.
 * \param slot_stamp (S,) int32 last-use clock per slot, updated.
 * \param ctl (4,) int32 [clock, live_slots, job_count, reserved], updated.
 * \param job_expert (S,) int32 missing experts to fetch, updated.
 * \param job_slot (S,) int32 destination slots, updated.
 * \param stats (2,) int64 optional [hits, misses] counters, updated in place.
 * \return Newly allocated int32 (A,) slot ids.
 */
torch::Tensor MoeCacheRemap(const torch::Tensor& ids, const torch::Tensor& expert_slot,
                            const torch::Tensor& slot_expert, const torch::Tensor& slot_stamp,
                            const torch::Tensor& ctl, const torch::Tensor& job_expert,
                            const torch::Tensor& job_slot,
                            const std::optional<torch::Tensor>& stats);

/*!
 * \brief Copy missing experts from pinned host AWQ weights into GPU cache slots.
 *
 * Reads ``ctl[2]`` (job count) and the ``job_expert`` / ``job_slot`` arrays on
 * the device, then copies gate_up qweight/scales and down qweight/scales for
 * each job. Host tensors must be contiguous pinned CPU memory in GPU AWQ layout:
 *   host_gate_up_qweight (E, K, 2I/8) int32, host_gate_up_scales (E, 2I) float32,
 *   host_down_qweight (E, I, H/8) int32, host_down_scales (E, H) float32.
 * GPU tensors have the same per-slot layout with leading dimension S.
 * ``plane_mask`` selects the planes to copy: bit 0 = gate_up qweight/scales,
 * bit 1 = down qweight/scales (3 copies both).
 */
void MoeCacheFill(const torch::Tensor& host_gate_up_qweight,
                  const torch::Tensor& host_gate_up_scales,
                  const torch::Tensor& host_down_qweight, const torch::Tensor& host_down_scales,
                  const torch::Tensor& gate_up_qweight, const torch::Tensor& gate_up_scales,
                  const torch::Tensor& down_qweight, const torch::Tensor& down_scales,
                  const torch::Tensor& job_expert, const torch::Tensor& job_slot,
                  const torch::Tensor& ctl, int64_t plane_mask);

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

/*!
 * \brief Fused MoE router gate (sglang ``moe_fused_gate`` subset):
 * scoring + optional correction bias (ranking only) + grouped routing + top-k +
 * optional renormalization / scaling.
 *
 * For every row (leading dims of scores flattened):
 *   activated = softmax(fp32(scores)) | sigmoid(fp32(scores)) | sqrt(softplus(fp32(scores)))
 *   rank      = activated + bias (bias is only used for ranking, not for weights)
 *   grouped routing (num_expert_group > 1): per-group score = sum of the top-2
 *   rank values, keep the topk_group groups (ties -> lower group id), drop the
 *   other groups' experts before the top-k;
 *   (weights, ids) = top-k of rank (ties -> lower expert id), weight =
 *   activated[expert]; when normalize is true divide the selected weights by
 *   their sum (sum <= 0 leaves them at 0), then multiply by routed_scaling_factor.
 * \param scores Contiguous (..., E) tensor on CPU or CUDA (float32/float16/bfloat16).
 * \param topk Number of selected experts, 1 <= topk <= E.
 * \param bias Optional contiguous (E,) correction bias (float32/float16/bfloat16),
 *        same device as scores.
 * \param scoring_func "softmax" (default), "sigmoid" or "sqrtsoftplus".
 * \param normalize Renormalize the selected weights to sum to 1 (default true).
 * \param routed_scaling_factor Multiplied into the output weights (default 1.0).
 * \param num_expert_group Number of expert groups (>= 1, default 1).
 * \param topk_group Number of kept groups (1 <= topk_group <= num_expert_group).
 * \return (weights float32, ids int32), each scores.shape[:-1] + (topk,).
 */
std::tuple<torch::Tensor, torch::Tensor> MoeFusedGate(
    const torch::Tensor& scores, int64_t topk, const std::optional<torch::Tensor>& bias,
    const std::string& scoring_func, bool normalize, double routed_scaling_factor,
    int64_t num_expert_group, int64_t topk_group);

/*!
 * \brief Small-M router logits GEMV: y = x @ weight^T with fp32 output.
 *
 * One block per output channel computes up to 8 token rows' dot products while
 * reading the weight row once (vectorized 128-bit loads for aligned shapes).
 * \param x Contiguous (..., K) tensor on CPU or CUDA (float32/float16/bfloat16).
 * \param weight Contiguous (N, K) tensor, same dtype/device as x.
 * \return A newly allocated (..., N) float32 tensor on x's device.
 */
torch::Tensor RouterGemv(const torch::Tensor& x, const torch::Tensor& weight);

/*!
 * \brief Fused expert token permutation + symmetric int8 quantization.
 *
 * Gathers token rows by ``sorted_token_ids // topk`` (padding / negative ids
 * produce zero rows) and quantizes each gathered row in the same kernel, either
 * per token (group_size == 0) or per token per group (group_size > 0):
 *   scale = max_abs / 127, q = clamp(round_half_to_even(x / scale), -127, 127)
 * with q = 0 and scale = 0 for padding rows and all-zero groups.
 * \param x Contiguous 2-D (T, H) tensor on CPU or CUDA (float32/float16/bfloat16).
 * \param sorted_token_ids Contiguous int32/int64 1-D (P,) tensor on the same device.
 * \param topk Top-k per token (>= 1).
 * \param group_size 0 for per-token quantization, else a positive divisor of H.
 * \return (q int8 (P, H), scale float32 (P,) or (P, H / group_size)).
 */
std::tuple<torch::Tensor, torch::Tensor> MoePermuteQuant(const torch::Tensor& x,
                                                         const torch::Tensor& sorted_token_ids,
                                                         int64_t topk, int64_t group_size);

/*!
 * \brief Grouped AWQ W4A16 expert GEMM over block-aligned rows.
 *
 * Block b (rows [b * block_m, (b + 1) * block_m)) uses expert expert_ids[b]:
 *   W_e[n, k] = round_to_x_dtype((q[e, k, n] - zp[e, k/G, n]) * scale[e, k/G, n])
 *   y[r, n]   = sum_k x[r, k] * W_e[n, k] + bias[e, n]
 * float16 / bfloat16 activations use Tensor Core mma.sync.m16n8k16 for block_m
 * in {16, 32, 64}; float32 and other block sizes use a naive scalar kernel.
 * Blocks with expert id < 0 / >= E, blocks starting at or after num_rows and
 * rows at/after num_rows are zero-filled (without bias).
 * \param x Contiguous (M, K) tensor on CPU or CUDA (float32/float16/bfloat16).
 * \param qweight Contiguous int32 AWQ weights (E, K, N/8), same device.
 * \param scales Contiguous (E, K/G, N) per-group scales with x's dtype.
 * \param qzeros Contiguous int32 AWQ zero points (E, K/G, N/8).
 * \param expert_ids Contiguous int32/int64 (ceil(M / block_m),) on the same device.
 * \param block_m Rows per block (>= 1).
 * \param bias Optional contiguous (E, N) float32/float16/bfloat16 tensor.
 * \param num_rows Optional scalar int32/int64 tensor on the same device, read on device.
 * \param out_dtype Optional output dtype (float32 default; float16/bfloat16 allowed).
 * \return A newly allocated (M, N) tensor with out_dtype.
 */
torch::Tensor GroupedGemmW4A16(const torch::Tensor& x, const torch::Tensor& qweight,
                               const torch::Tensor& scales, const torch::Tensor& qzeros,
                               const torch::Tensor& expert_ids, int64_t block_m,
                               const std::optional<torch::Tensor>& bias,
                               const std::optional<torch::Tensor>& num_rows,
                               const std::optional<at::ScalarType>& out_dtype);

/*!
 * \brief Fused MoE experts forward: permute + gate_up GEMM + silu_and_mul +
 * down GEMM + top-k weighted unpermute-sum.
 *
 * Equivalent to
 *   align_block_size -> permute -> grouped_gemm(w13) -> silu_and_mul ->
 *   grouped_gemm(w2) -> sum_reduce
 * with the same intermediate rounding boundaries (gate_up rounded to hidden's
 * dtype, silu_and_mul rounded, down rounded, fp32 weighted accumulation and a
 * single final rounding), fusing the token gather into the gate_up kernel and
 * the weighted scatter into the down kernel epilogue.
 * \param hidden Contiguous (T, H) tensor on CPU or CUDA (float32/float16/bfloat16).
 * \param w13 Contiguous (E, 2 * I, H) tensor, same dtype/device as hidden;
 *        first I rows are the gate projection, next I rows the up projection.
 * \param w2 Contiguous (E, H, I) tensor, same dtype/device as hidden.
 * \param topk_weights Contiguous float32 (T, K) router weights.
 * \param topk_ids Contiguous int32/int64 (T, K) expert ids in [0, E).
 * \param block_m Rows per grouped-GEMM block (>= 1, default 64).
 * \return A newly allocated (T, H) tensor with hidden's dtype and device.
 */
torch::Tensor FusedExperts(const torch::Tensor& hidden, const torch::Tensor& w13,
                           const torch::Tensor& w2, const torch::Tensor& topk_weights,
                           const torch::Tensor& topk_ids, int64_t block_m);

// ---------------------------------------------------------------------------
// Qwen4-35B-A3B QSA (Qwen Sparse Attention) operators
// ---------------------------------------------------------------------------

/*!
 * \brief Fused indexer Q prep: GemmaRMSNorm + M-RoPE per query head, raw-K store,
 * RoPE-position store (mirrors sglang qsa_index_q_norm_rope_store).
 *
 * qk is (tokens, (num_q_heads + 1) * head_dim); head rows [0, num_q_heads) are
 * normed (y = x * rsqrt(mean(x^2) + eps) * (1 + weight)) and rotated with
 * per-axis M-RoPE (NeoX rotate-half when is_neox_style, GPT-J otherwise), heads
 * >= num_q_heads are zero-filled, head num_q_heads is stored verbatim into
 * key_state_buffer[cache_loc] and positions are written into
 * rope_position_buffer[cache_loc, 0:3].
 * \param qk Contiguous (T, (num_q_heads + 1) * D) f32/f16/bf16 tensor on CPU/CUDA.
 * \param positions int32/int64 (T,) or (num_axes, T) with num_axes in {1, 3}.
 * \param cos_sin_cache Contiguous fp32 (capacity, rotary_dim) cache ([cos, sin] halves).
 * \param axis_map Contiguous int32/int64 (rotary_dim / 2,) position axis per pair.
 * \param weight Contiguous (D,) Gemma norm weight (kernel adds +1).
 * \param cache_loc Contiguous int32/int64 (T,) slot indices.
 * \param key_state_buffer Contiguous (slots, D) tensor, same dtype as qk (written).
 * \param rope_position_buffer Contiguous int64 (slots, 3) tensor (written).
 * \param num_q_heads Number of index query heads.
 * \param rotary_dim Rotated prefix width (even, <= D).
 * \param eps RMSNorm epsilon.
 * \param is_neox_style NeoX (true) or GPT-J (false) RoPE pairing.
 * \param q_heads_padded Output head count (>= num_q_heads; defaults to num_q_heads).
 * \param out_dtype Output dtype (default qk.dtype; float8_e4m3fn allowed).
 * \return Newly allocated (T, q_heads_padded, D) tensor.
 */
torch::Tensor QsaIndexQNormRopeStore(
    const torch::Tensor& qk, const torch::Tensor& positions, const torch::Tensor& cos_sin_cache,
    const torch::Tensor& axis_map, const torch::Tensor& weight, const torch::Tensor& cache_loc,
    const torch::Tensor& key_state_buffer, const torch::Tensor& rope_position_buffer,
    int64_t num_q_heads, int64_t rotary_dim, double eps, bool is_neox_style,
    const std::optional<int64_t>& q_heads_padded, const std::optional<at::ScalarType>& out_dtype);

/*!
 * \brief Fused compressed-K prep: fp32 group mean -> GemmaRMSNorm -> M-RoPE ->
 * compressed cache store (mirrors sglang qsa_index_k_compress_store).
 *
 * \param key_state_buffer Contiguous (slots, D) f32/f16/bf16 raw-K buffer.
 * \param group_locs Contiguous int32/int64 (groups, compress_ratio) state slots;
 *        column 0 is the group start (its RoPE position rotates the group).
 * \param rope_position_buffer Contiguous int64 (slots, 3) per-slot positions.
 * \param cos_sin_cache Contiguous fp32 (capacity, rotary_dim).
 * \param axis_map Contiguous int32/int64 (rotary_dim / 2,).
 * \param weight Contiguous (D,) Gemma norm weight.
 * \param write_locs Contiguous int32/int64 (groups,) compressed-cache slots.
 * \param compressed_k_buffer Contiguous (compressed_slots, D) output buffer
 *        (f32/f16/bf16 matching key_state_buffer, or float8_e4m3fn), written in place.
 */
void QsaIndexKCompressStore(
    const torch::Tensor& key_state_buffer, const torch::Tensor& group_locs,
    const torch::Tensor& rope_position_buffer, const torch::Tensor& cos_sin_cache,
    const torch::Tensor& axis_map, const torch::Tensor& weight, const torch::Tensor& write_locs,
    const torch::Tensor& compressed_k_buffer, int64_t compress_ratio, int64_t rotary_dim,
    double eps, bool is_neox_style);

/*!
 * \brief QSA MQA indexer logits over packed variable-length rows:
 *   logits[r, n] = sum_h relu(q[r, h, :] . k[n, 0, :]) / scale
 * for row_starts[r] <= n < row_ends[r], -inf elsewhere.
 * q and k may be f32/f16/bf16/float8_e4m3fn (independently). score_scale <= 0
 * selects 1 / sqrt(head_dim).
 * \return fp32 (rows, keys) tensor.
 */
torch::Tensor QsaMqaLogits(const torch::Tensor& q, const torch::Tensor& k,
                           const torch::Tensor& row_starts, const torch::Tensor& row_ends,
                           double score_scale);

/*!
 * \brief Request-relative QSA MQA logits: out[r, j] scores key row_starts[r] + j
 * for j < row_ends[r] - row_starts[r], -inf elsewhere. Output (rows, width) fp32.
 */
torch::Tensor QsaMqaLogitsRelative(const torch::Tensor& q, const torch::Tensor& k,
                                   const torch::Tensor& row_starts, const torch::Tensor& row_ends,
                                   int64_t width, double score_scale);

/*!
 * \brief Paged QSA MQA decode logits.
 * k_cache: (num_pages, page_size, 1, D); page_table: (batch, max_pages);
 * context_lens: (batch,); output: fp32 (batch, max_model_len) with -inf past
 * each row's context length (and past page_table coverage).
 */
torch::Tensor QsaMqaLogitsDecode(const torch::Tensor& q, const torch::Tensor& k_cache,
                                 const torch::Tensor& page_table, const torch::Tensor& context_lens,
                                 int64_t max_model_len, double score_scale);

/*!
 * \brief Row-wise top-k over logits[r, row_starts[r]:row_ends[r]].
 * Returns int32 (rows, topk) indices relative to row_starts[r], sorted by score
 * descending (ties: smaller index first), padded with -1.
 */
torch::Tensor QsaTopk(const torch::Tensor& logits, const torch::Tensor& row_starts,
                      const torch::Tensor& row_ends, int64_t topk);

/*!
 * \brief Expand compressed block indices to fixed-width logical token indices
 * (mirrors sglang expand_qsa_block_indices).
 *
 * block_indices: (rows, ceil(token_topk / compress_ratio)); valid entries >= 0
 * are expanded to block * ratio + [0, ratio), filtered to [0, sequence_lengths),
 * compacted to the front, then the incomplete tail block
 * [floor((query_positions + 1) / ratio) * ratio, query_positions] is appended.
 * Output int32 (rows, token_topk + compress_ratio - 1), -1 padded.
 */
torch::Tensor ExpandQsaBlockIndices(const torch::Tensor& block_indices,
                                    const torch::Tensor& query_positions,
                                    const torch::Tensor& sequence_lengths, int64_t compress_ratio,
                                    int64_t token_topk);

/*!
 * \brief Gather each sequence's compressed key rows into one packed tensor.
 * compressed: (slots, heads, dim); token_slot_table: (seqs, max_tokens);
 * cu_blocks: (seqs + 1,). Row cu_blocks[s] + j of the output copies
 * compressed[token_slot_table[s, j * compress_ratio] / compress_ratio].
 * total_blocks and max_blocks are host integers. Output dtype matches compressed.
 */
torch::Tensor GatherQsaCompressedKeys(const torch::Tensor& compressed,
                                      const torch::Tensor& token_slot_table,
                                      const torch::Tensor& cu_blocks, int64_t total_blocks,
                                      int64_t max_blocks, int64_t compress_ratio);

/*!
 * \brief Pack selected prefill KV rows from a token pool into contiguous scratch.
 * k/v: (num_slots, H, D); req_to_token: (max_reqs, max_tokens);
 * req_indices: (B,); cu_k: (B + 1,). For request b and logical token t < len_b:
 * packed[cu_k[b] + t] = k[req_to_token[req_indices[b], t]].
 * total_k and max_k are host integers; out_dtype defaults to k.dtype.
 * \return A tuple (packed_k, packed_v) of shape (total_k, H, D).
 */
std::tuple<torch::Tensor, torch::Tensor> PackQsaPrefillKv(
    const torch::Tensor& k, const torch::Tensor& v, const torch::Tensor& req_to_token,
    const torch::Tensor& req_indices, const torch::Tensor& cu_k, int64_t total_k, int64_t max_k,
    const std::optional<at::ScalarType>& out_dtype);

/*!
 * \brief Sparse GQA prefill over packed sequences.
 * q: (Tq, Hq, D); k/v: (Tk, Hk, D); indices: (Tq, topk) or (Tq, Hk, topk) holding
 * request-relative token positions (-1 invalid); cu_seqlens: (B + 1,) offsets into
 * q and k/v. Row i of a sequence attends min(topk, i + 1) entries (causal) for
 * each KV head group. scale <= 0 selects 1 / sqrt(D). Output has q's shape/dtype.
 */
torch::Tensor SparseGqaPrefill(const torch::Tensor& q, const torch::Tensor& k,
                               const torch::Tensor& v, const torch::Tensor& indices,
                               const torch::Tensor& cu_seqlens, double scale);

/*!
 * \brief Sparse GQA decode / MTP verify over KV-pool slots with split-K merge.
 * q: (rows, Hq, D); k_cache/v_cache: (num_slots, Hk, D); req_to_token:
 * (max_reqs, max_tokens); row_req_indices: (rows,); indices: (rows, topk) logical
 * positions (-1 or >= seq_lens[row] invalid); seq_lens: (rows,); num_splits <= 0
 * selects automatically. MTP verify passes rows = batch * draft_tokens with
 * repeated request indices and per-row sequence lengths.
 */
torch::Tensor SparseGqaDecode(const torch::Tensor& q, const torch::Tensor& k_cache,
                              const torch::Tensor& v_cache, const torch::Tensor& req_to_token,
                              const torch::Tensor& row_req_indices, const torch::Tensor& indices,
                              const torch::Tensor& seq_lens, double scale, int64_t num_splits);

/*!
 * \brief FP4 (E2M1 + per-16 E4M3FN scale) fake quantization round-trip:
 * blocks of 16 along the last dim: scale = e4m3(clamp(amax / 6, 2^-9, 448)),
 * q = round_fp4(clamp(x / scale, -6, 6)), out = q * scale (rounded to x.dtype).
 * Requires last dim % 16 == 0. x: f32/f16/bf16 on CPU/CUDA.
 */
torch::Tensor FakeQuantCompressedKv(const torch::Tensor& x);

/*!
 * \brief Quantize a tensor to packed FP4 codes (2 E2M1 nibbles per byte, low
 * nibble = even index) and E4M3FN block-16 scales (uint8 bits).
 * \return A tuple (codes (..., D / 2) uint8, scales (..., D / 16) uint8).
 */
std::tuple<torch::Tensor, torch::Tensor> QuantizeCompressedKvFp4(const torch::Tensor& x);

/*!
 * \brief Dequantize packed FP4 codes + E4M3FN block-16 scales to out_dtype
 * (default bfloat16). codes: (..., D / 2) uint8; scales: (..., D / 16) uint8.
 */
torch::Tensor DequantCompressedKvFp4(const torch::Tensor& codes, const torch::Tensor& scales,
                                     const std::optional<at::ScalarType>& out_dtype);

/*!
 * \brief Per-token-group FP8 (E4M3FN) quantization along the last dimension:
 *   scale = max(amax, eps) / 448   (or 2^ceil(log2(scale)) when scale_ue8m0)
 *   q     = clamp(x / scale, -448, 448) cast to float8_e4m3fn
 * x: (..., D) f32/f16/bf16 with D % group_size == 0.
 * \return (q float8_e4m3fn (..., D), scale fp32 (..., D / group_size)).
 */
std::tuple<torch::Tensor, torch::Tensor> PerTokenGroupQuantFp8(const torch::Tensor& x,
                                                               int64_t group_size, double eps,
                                                               bool scale_ue8m0);

/*!
 * \brief Scaled FP8 GEMM: y = (x_q @ w_q^T) * x_scale * w_scale + bias.
 * x_q: (M, K) float8_e4m3fn; w_q: (N, K) float8_e4m3fn; x_scale/w_scale:
 * scalar or per-row (M,) / per-column (N,) fp32 tensors. Software dequantizing
 * fallback (no FP8 Tensor Core on sm_86); output dtype defaults to bfloat16.
 */
torch::Tensor Fp8ScaledMm(const torch::Tensor& x_q, const torch::Tensor& x_scale,
                          const torch::Tensor& w_q, const torch::Tensor& w_scale,
                          const std::optional<torch::Tensor>& bias,
                          const std::optional<at::ScalarType>& out_dtype);

/*!
 * \brief Fused per-token FP8 quantization + scaled GEMM:
 *   (x_q, x_scale) = per_token_group_quant_fp8(x, K)
 *   y = (x_q @ w_q^T) * x_scale * w_scale + bias
 * x: (M, K) float32/float16/bfloat16; w_q: (N, K) float8_e4m3fn; w_scale:
 * scalar or per-column (N,) fp32. On SM89+/SM120 CUDA with M <= 16 and
 * K % 256 == 0 the quantization is fused into the mma.sync GEMM kernel
 * (per-row amax + inline A-fragment quantization); otherwise falls back to
 * PerTokenGroupQuantFp8 + Fp8ScaledMm. Output dtype defaults to bfloat16.
 */
torch::Tensor Fp8ScaledMmQuant(const torch::Tensor& x, const torch::Tensor& w_q,
                               const torch::Tensor& w_scale,
                               const std::optional<torch::Tensor>& bias,
                               const std::optional<at::ScalarType>& out_dtype);

/*!
 * \brief Fused quantized gate_up GEMM + SwiGLU epilogue.
 * w_q: (2N, K) float8_e4m3fn holding merged [gate (N rows); up (N rows)];
 * w_scale/bias: scalar or (2N,). Returns (M, N) where
 *   y = silu(round(gate)) * round(up)
 * with the same rounding boundaries as fp8_scaled_mm_quant + gated_activation.
 * Native fused kernel on SM89+/SM120 CUDA for M <= 16, K % 256 == 0;
 * otherwise falls back to fp8_scaled_mm_quant + gated_activation.
 */
torch::Tensor Fp8ScaledMmQuantSiluMul(const torch::Tensor& x, const torch::Tensor& w_q,
                                      const torch::Tensor& w_scale,
                                      const std::optional<torch::Tensor>& bias,
                                      const std::optional<at::ScalarType>& out_dtype);

/*!
 * \brief MXFP8 group quantization (OCP 1x32 block, E8M0 scale):
 * per 32-element block along the last dim: amax = max|x|;
 * scale = 2^ceil(log2(max(amax, 2^-126) / 448)) stored as biased E8M0 uint8
 * (clamped to [0, 254]); q = clamp(x / scale, -448, 448) cast float8_e4m3fn.
 * Requires last dim % 32 == 0.
 */
std::tuple<torch::Tensor, torch::Tensor> Mxfp8GroupQuant(const torch::Tensor& x);

/*!
 * \brief MXFP8 dequantize: out = float(q) * 2^(int(scale) - 127), rounded once
 * to out_dtype (default bfloat16). q: (..., D) float8_e4m3fn; scale:
 * (..., D / 32) uint8.
 */
torch::Tensor Mxfp8Dequantize(const torch::Tensor& q, const torch::Tensor& scale,
                              const std::optional<at::ScalarType>& out_dtype);

/*!
 * \brief Fused QK GemmaRMSNorm + partial NeoX RoPE + gate deinterleave
 * (mirrors sglang fused_qk_gemma_rmsnorm_rope_gate).
 *
 * q_gate: (T, num_q_heads * (1 + has_gate) * D), k: (T, num_kv_heads * D),
 * q_weight/k_weight: (D,), cos_sin_cache: fp32 (cap, rotary_dim) [cos, sin],
 * positions: int32/int64 (T,) or (3, T), mrope_axis_map: int32/int64 (rotary_dim / 2,)
 * required when positions is 2-D. Returns [q_out (T, num_q_heads * D),
 * k_out (T, num_kv_heads * D), gate_out (T, num_q_heads, D) if has_gate].
 */
std::vector<torch::Tensor> FusedQkGemmaRmsnormRopeGate(
    const torch::Tensor& q_gate, const torch::Tensor& k, const torch::Tensor& q_weight,
    const torch::Tensor& k_weight, const torch::Tensor& cos_sin_cache, const torch::Tensor& positions,
    double eps, int64_t num_q_heads, int64_t num_kv_heads, int64_t head_dim, int64_t rotary_dim,
    bool has_gate, const std::optional<torch::Tensor>& mrope_axis_map);

/*!
 * \brief Fused mHC boundary: grouped GemmaRMSNorm followed by hc_mix.
 * x: (T, hc * hidden); norm_weight: (hc * hidden,); w_down: (lowrank, hc * hidden);
 * w_up: (hc * hidden, lowrank). Equivalent to
 * grouped_gemma_rmsnorm(x, norm_weight, hidden, eps) -> hc_mix(..., hc).
 * \return A tuple (normed (T, hc * hidden), mixed (T, hidden)).
 */
std::tuple<torch::Tensor, torch::Tensor> FusedHcMix(const torch::Tensor& x,
                                                    const torch::Tensor& norm_weight,
                                                    const torch::Tensor& w_down,
                                                    const torch::Tensor& w_up, int64_t hc,
                                                    double eps);

/*!
 * \brief Qwen4 mHC mix with per-row symmetric int8 weights (W8A16).
 *
 * Same math as ``hc_mix``; ``w_down_q`` (L, K) and ``w_up_q`` (K, L) are int8
 * with float32 row scales ``w_down_s`` (L,) and ``w_up_s`` (K,). Activations
 * stay in x's dtype. Small batches (M <= 8) run dedicated SIMT kernels; larger
 * batches dequantize the weights and reuse ``hc_mix``.
 */
torch::Tensor HcMixInt8(const torch::Tensor& x, const torch::Tensor& w_down_q,
                        const torch::Tensor& w_down_s, const torch::Tensor& w_up_q,
                        const torch::Tensor& w_up_s, int64_t hc);

/*!
 * \brief ``grouped_gemma_rmsnorm`` followed by ``HcMixInt8`` in one op.
 *
 * \return A tuple (normed (T, hc * hidden), mixed (T, hidden)).
 */
std::tuple<torch::Tensor, torch::Tensor> FusedHcMixInt8(
    const torch::Tensor& x, const torch::Tensor& norm_weight, const torch::Tensor& w_down_q,
    const torch::Tensor& w_down_s, const torch::Tensor& w_up_q, const torch::Tensor& w_up_s,
    int64_t hc, double eps);

/*!
 * \brief Fused QK RoPE + optional RMSNorm + paged KV cache write.
 *
 * q: (T, Hq, D); k/v: (T, Hk, D); cos/sin: fp32 broadcastable to (T, Hq, D)
 * with rotate-half pairing over the last dim (rotary width = cos.size(-1) <= D);
 * k_cache/v_cache: (num_blocks, Hk, block_size, D) updated in place at
 * [block_ids[t], :, offsets[t], :]. qk_norm_policy: 0 none, 1 RoPE then RMSNorm,
 * 2 RMSNorm then RoPE (standard RMSNorm with weight, or unit weight when None).
 * k_scale / v_scale scale values before casting into the cache (e.g. fp8_e4m3fn).
 * \return [q_out (T, Hq, D), k_out (T, Hk, D)].
 */
std::vector<torch::Tensor> RopeNormStoreKv(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& cos, const torch::Tensor& sin, const torch::Tensor& k_cache,
    const torch::Tensor& v_cache, const torch::Tensor& block_ids, const torch::Tensor& offsets,
    const std::optional<torch::Tensor>& q_weight, const std::optional<torch::Tensor>& k_weight,
    double eps, int64_t qk_norm_policy, double k_scale, double v_scale);

/*!
 * \brief Fused GDN in_proj split/reshape/cat for the interleaved checkpoint
 * layout [g0_q, g0_k, g0_v, g0_z, ...] (mirrors sglang
 * fused_qkvzba_split_reshape_cat). mixed_qkvz: (T, num_heads_qk * QKVZ_DIM_T);
 * mixed_ba: (T, num_heads_qk * BA_DIM_T). Returns [mixed_qkv (T, 2*Hqk*Dqk + Hv*Dv),
 * z (T, num_heads_v, head_v), b (T, num_heads_v), a (T, num_heads_v)].
 */
std::vector<torch::Tensor> FusedQkvzbaSplitReshapeCat(const torch::Tensor& mixed_qkvz,
                                                      const torch::Tensor& mixed_ba,
                                                      int64_t num_heads_qk, int64_t num_heads_v,
                                                      int64_t head_qk, int64_t head_v);

/*!
 * \brief Fused sampling: repetition penalty -> temperature -> top-k -> top-p
 * (softmax on survivors) -> Gumbel-max sample.
 * logits: (B, V) f32/f16/bf16; penalty_mask: optional uint8 (B, ceil(V / 8))
 * history bitmask; repetition_penalty: 0 disables; temperature <= 0 selects
 * deterministic argmax; topk: 0 disables (max 1024); topp: 0 disables;
 * gumbel_noise: optional fp32 (B, V), otherwise deterministic hash noise from
 * seed. Returns int32 (B, 1).
 */
torch::Tensor FusedSampler(const torch::Tensor& logits,
                           const std::optional<torch::Tensor>& penalty_mask,
                           double repetition_penalty, double temperature, int64_t topk,
                           double topp, const std::optional<torch::Tensor>& gumbel_noise,
                           int64_t seed);

/*!
 * \brief Fused residual add + RMSNorm.
 * s = float(x) + float(residual); residual_out = cast_T(s);
 * normed = cast_T(s * rsqrt(mean(s^2) + eps) * weight).
 * x/residual: same shape (..., D) contiguous f32/f16/bf16 (also double);
 * weight: (D,) with the same dtype. Returns (normed, residual_out).
 */
std::tuple<torch::Tensor, torch::Tensor> FusedAddRmsnorm(const torch::Tensor& x,
                                                         const torch::Tensor& residual,
                                                         const torch::Tensor& weight,
                                                         double eps);

/*!
 * \brief Fused QK RMSNorm + RoPE.
 * n = cast_T(x * rsqrt(mean(x^2) + eps) * weight) (no 1+w shift),
 * out = RoPE(n, cos_sin_cache[positions]) on the first rotary_dim channels.
 * q: (T, Hq, D), k: (T, Hk, D), q_weight/k_weight: (D,), cos_sin_cache: fp32
 * (cap, rotary_dim) layout [cos(rot/2) | sin(rot/2)], positions: (T,) int32/
 * int64, rotary_dim even <= D. Returns (q_out, k_out).
 */
std::tuple<torch::Tensor, torch::Tensor> FusedQkNormRope(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& q_weight,
    const torch::Tensor& k_weight, const torch::Tensor& cos_sin_cache,
    const torch::Tensor& positions, double eps, bool is_neox_style, int64_t rotary_dim);

/*!
 * \brief Fused inplace RoPE + flat KV cache store (sglang
 * apply_rope_inplace_with_kvcache semantics).
 * Rotates the first rope_dim channels of every head of q (T, Hq, D) and k
 * (T, Hk, D) in place with cos_sin_cache[positions[t]] (fp32
 * (cap, rope_dim) laid out [cos(R/2) | sin(R/2)], NeoX rotate-half or GPT-J
 * interleaved), then stores the rotated k and raw v (T, Hk, D) into the flat
 * caches k_cache / v_cache (cache_size, Hk * D) at row out_loc[t].
 * rope_dim == 0 defaults to D. q / k / k_cache / v_cache are updated in place.
 */
void ApplyRopeInplaceWithKvcache(const torch::Tensor& q, const torch::Tensor& k,
                                 const torch::Tensor& v, const torch::Tensor& k_cache,
                                 const torch::Tensor& v_cache, const torch::Tensor& cos_sin_cache,
                                 const torch::Tensor& positions, const torch::Tensor& out_loc,
                                 bool is_neox, int64_t rope_dim);

/*!
 * \brief Fused QK RoPE + reshape_and_cache store (sglang
 * fused_qk_rope_reshape_and_cache semantics).
 * Rotates the first rotary_dim channels of every head of q (T, Hq, D) and k
 * (T, Hk, D) with cos_sin[positions[t] (+ offs[t])] (fp32 (cap, cols) where
 * cols is rotary_dim for compact [cos(R/2) | sin(R/2)] or 2 * rotary_dim for
 * full [cos(R) | sin(R)]), returns (q_out, k_out) and stores the rotated
 * (optionally k_scale-divided) k and raw (optionally v_scale-divided) v into
 * key_cache / value_cache at flat slot slot_mapping[t] (negative slots are
 * skipped). flash_layout=true: 4-D NHD caches (num_blocks, block_size, Hk, D);
 * flash_layout=false: 5-D key_cache (num_blocks, Hk, D / x, block_size, x) with
 * value_cache 4-D (num_blocks, Hk, D, block_size) or 5-D shuffle
 * (num_blocks, Hk, block_size / x, D, x). Cache dtype may match q or be
 * float8_e4m3fn. rotary_dim == 0 defaults to D.
 */
std::tuple<torch::Tensor, torch::Tensor> FusedQkRopeReshapeAndCache(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& key_cache, const torch::Tensor& value_cache,
    const torch::Tensor& slot_mapping, const torch::Tensor& positions,
    const torch::Tensor& cos_sin, double k_scale, double v_scale, bool is_neox,
    bool flash_layout, int64_t rotary_dim, const std::optional<torch::Tensor>& offs);

/*!
 * \brief Fused per-head QK RMSNorm + RoPE + paged KV cache append.
 * Applies the same per-head RMSNorm + RoPE rounding semantics as
 * fused_qk_norm_rope to q / k and writes rotated k plus raw v into a paged KV
 * cache using flashinfer append_paged_kv_cache slot mapping (batch_indices /
 * positions / kv_indices / kv_indptr; NHD layout 0, HND layout 1) in one launch.
 * q: (T, Hq, D), k / v: (T, Hk, D), q_weight / k_weight: (D,),
 * cos_sin_cache: fp32 (cap, rotary_dim) [cos(rot/2) | sin(rot/2)],
 * positions / batch_indices: (T,) int32/int64, kv_indices: (total_pages,),
 * kv_indptr: (B + 1,), kv_last_page_len: (B,), k_cache / v_cache: 4-D with
 * q's dtype and last dim contiguous. rotary_dim == 0 defaults to D.
 * \return q_out (T, Hq, D).
 */
torch::Tensor FusedQkNormRopeAppendPagedKvCache(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& q_weight, const torch::Tensor& k_weight,
    const torch::Tensor& cos_sin_cache, const torch::Tensor& positions,
    const torch::Tensor& batch_indices, const torch::Tensor& k_cache,
    const torch::Tensor& v_cache, const torch::Tensor& kv_indices,
    const torch::Tensor& kv_indptr, const torch::Tensor& kv_last_page_len, double eps,
    bool is_neox_style, int64_t rotary_dim, int64_t kv_layout);

/*!
 * \brief Fused RMSNorm + SiLU: y = cast_T(silu(x * rsqrt(mean(x^2)+eps) * weight)).
 * x: (..., H) f32/f16/bf16/f64; weight: (H,) same dtype. Returns same dtype/shape.
 */
torch::Tensor FusedRmsnormSilu(const torch::Tensor& x, const torch::Tensor& weight, double eps);

/*!
 * \brief Per-row RMSNorm followed by sigmoid gate:
 * y = cast_T(x * rsqrt(mean(x^2)+eps) * sigmoid(gate)).
 * x/gate: same shape/dtype/device (f32/f16/bf16/f64), contiguous.
 */
torch::Tensor RmsnormSigmoidGate(const torch::Tensor& x, const torch::Tensor& gate, double eps);

/*!
 * \brief Gated residual RMSNorm (flashinfer-compatible):
 *   v = branch * (weight + gain_center)  (if weight is provided)
 *   out = alpha * residual + beta * (v * rsqrt(mean(v^2) + eps))
 * branch: (..., H) f32/f16/bf16; residual: same shape f32/f16/bf16 (output dtype);
 * weight: optional (H,) same dtype as branch; alpha/beta: (H,) float32.
 */
torch::Tensor GatedResidualRmsnorm(const torch::Tensor& branch, const torch::Tensor& residual,
                                   const std::optional<torch::Tensor>& weight,
                                   const torch::Tensor& alpha, const torch::Tensor& beta,
                                   double eps, double gain_center);

/*!
 * \brief Row-wise softmax / log_softmax over the last dimension.
 * x: (..., V) contiguous f32/f16/bf16/f64. Returns fp32 (..., V).
 */
torch::Tensor Softmax(const torch::Tensor& x, bool log_softmax);
torch::Tensor LogSoftmax(const torch::Tensor& x);

/*!
 * \brief Row-wise argmax over the last dimension.
 * x: (..., V) contiguous f32/f16/bf16/f64. Returns int32 (rows,) with the
 * smallest index on ties.
 */
torch::Tensor Argmax(const torch::Tensor& x);

/*!
 * \brief Row-wise top-k over the last dimension (descending, ties smaller index).
 * Returns (values fp32 (rows, k), indices int32 (rows, k)).
 */
std::tuple<torch::Tensor, torch::Tensor> TopK(const torch::Tensor& x, int64_t k);

/*!
 * \brief Keep the top-k probabilities per row, zero the rest and renormalize.
 * probs: (..., V) contiguous f32/f16/bf16/f64. Output has probs' dtype/shape.
 * topk >= V copies probs unchanged.
 */
torch::Tensor TopKRenormProbs(const torch::Tensor& probs, int64_t topk);

/*!
 * \brief Top-p (nucleus) renorm: keep the shortest descending prefix whose
 * cumulative probability reaches topp, zero the rest, renormalize.
 * topp <= 0 or topp >= 1 copies probs unchanged.
 */
torch::Tensor TopPRenormProbs(const torch::Tensor& probs, double topp);

/*!
 * \brief Min-p renorm: keep p >= min_p * max(p), zero the rest, renormalize.
 * min_p <= 0 copies probs unchanged.
 */
torch::Tensor MinPRenormProb(const torch::Tensor& probs, double min_p);

/*!
 * \brief Inverse-CDF sampling from per-row probabilities.
 * probs: (..., V) contiguous; uniform_samples: contiguous fp32 with one value
 * per row (numel == rows). Returns int32 (rows, 1).
 */
torch::Tensor SamplingFromProbs(const torch::Tensor& probs, const torch::Tensor& uniform_samples);

/*!
 * \brief Temperature-scaled softmax + inverse-CDF sampling from logits.
 * temperature <= 0 selects deterministic argmax. uniform_samples: contiguous
 * fp32 with one value per row. Returns int32 (rows, 1).
 */
torch::Tensor SamplingFromLogits(const torch::Tensor& logits,
                                 const torch::Tensor& uniform_samples, double temperature);

/*!
 * \brief Per-row (max, logsumexp - max) over the last dimension, fp32 outputs
 * with shape x.shape[:-1]. Keeping the two terms separate preserves precision
 * for shifted logits.
 */
std::tuple<torch::Tensor, torch::Tensor> RowLogsumexp(const torch::Tensor& x);

/*!
 * \brief Chain speculative sampling with explicit uniform samples.
 * draft_probs: (B, S, V); draft_token_ids: (B, S) int32/int64; target_probs:
 * (B, S+1, V); uniform_samples: contiguous fp32 with B * (S+1) elements
 * (first S acceptance coins per request, final one for the sampled token).
 * Returns (output_token_ids int32 (B, S+1), accepted_token_num int32 (B,),
 * emitted_draft_token_num int32 (B,)). Rejected tail slots are -1.
 */
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ChainSpeculativeSampling(
    const torch::Tensor& draft_probs, const torch::Tensor& draft_token_ids,
    const torch::Tensor& target_probs, const torch::Tensor& uniform_samples);

/*!
 * \brief Merge two partial attention (V, S) states (flashinfer base-2 LSE).
 *
 * s_a/s_b are base-2 logsumexp values (float32):
 *   m = max(s_a, s_b), ea = 2^(s_a - m), eb = 2^(s_b - m),
 *   v_merged = (v_a * ea + v_b * eb) / (ea + eb),
 *   s_merged = m + log2(ea + eb).
 * Both -inf inputs yield v_merged = 0 and s_merged = -inf.
 * v_a/v_b: contiguous (S, H, D) f32/f16/bf16; s_a/s_b: contiguous fp32 (S, H).
 * Returns (v_merged same dtype/shape as v_a, s_merged fp32 (S, H)).
 */
std::tuple<torch::Tensor, torch::Tensor> MergeState(const torch::Tensor& v_a,
                                                    const torch::Tensor& s_a,
                                                    const torch::Tensor& v_b,
                                                    const torch::Tensor& s_b);

/*!
 * \brief In-place merge of (v, s) with (v_other, s_other).
 * mask: optional contiguous bool/int32/int64 (S,) on the same device; rows with
 * mask == 0 are left unchanged.
 */
void MergeStateInPlace(torch::Tensor v, torch::Tensor s, const torch::Tensor& v_other,
                       const torch::Tensor& s_other, const std::optional<torch::Tensor>& mask);

/*!
 * \brief Merge K partial attention states along dim 1.
 * v: contiguous (S, K, H, D) f32/f16/bf16; s: contiguous fp32 (S, K, H).
 * Returns (v_merged (S, H, D), s_merged fp32 (S, H)).
 */
std::tuple<torch::Tensor, torch::Tensor> MergeStates(const torch::Tensor& v,
                                                     const torch::Tensor& s);

/*!
 * \brief FlashInfer-compatible paged KV cache append.
 *
 * For each token i in [0, nnz): b = batch_indices[i], pos = positions[i],
 * page_iter = kv_indptr[b] + pos / page_size, entry = pos % page_size,
 * phys = kv_indices[page_iter], then writes append_key/value[i, h, :] into
 * cache[phys, entry, h, :] (NHD) or cache[phys, h, entry, :] (HND).
 * append_key/value: contiguous (nnz, H, D) f32/f16/bf16; k_cache/v_cache:
 * 4-D (last dim contiguous, arbitrary strides; NHD shape (pages, page_size, H, D),
 * HND shape (pages, H, page_size, D)); indices int32/int64.
 * kv_layout: 0 = NHD, 1 = HND. kv_last_page_len is validated for length only.
 */
void AppendPagedKvCache(const torch::Tensor& append_key, const torch::Tensor& append_value,
                        const torch::Tensor& batch_indices, const torch::Tensor& positions,
                        const torch::Tensor& k_cache, const torch::Tensor& v_cache,
                        const torch::Tensor& kv_indices, const torch::Tensor& kv_indptr,
                        const torch::Tensor& kv_last_page_len, int64_t kv_layout);

/*!
 * \brief SGLang/vLLM-compatible reshape-and-cache write.
 *
 * key/value: contiguous (T, H, D) f32/f16/bf16; key_cache/value_cache:
 * (num_blocks, block_size, H, D) with last dim contiguous (arbitrary strides);
 * slot_mapping: contiguous int32/int64 (T,), negative slots are skipped;
 * swa_slot_mapping: optional contiguous int32/int64 (num_slots,), remaps the
 * slot before the negative check (slot_mapping must be non-negative then).
 * When k_scale/v_scale != 1, values are divided by the scale before casting to
 * the cache dtype (cache dtype may be float8_e4m3fn, or match key/value).
 */
void ReshapeAndCacheFlash(const torch::Tensor& key, const torch::Tensor& value,
                          const torch::Tensor& key_cache, const torch::Tensor& value_cache,
                          const torch::Tensor& slot_mapping,
                          const std::optional<torch::Tensor>& swa_slot_mapping, double k_scale,
                          double v_scale);

/*!
 * \brief SwiGLU + per-token int8 quantization from a concatenated gate_up tensor.
 *
 * Equivalent to silu_and_mul_quant(gate_up[..., :inter], gate_up[..., inter:])
 * without materializing the two contiguous halves.
 * \param gate_up Contiguous floating (..., 2 * inter) tensor on CPU or CUDA.
 * \param inter Width of the gate (and up) half.
 * \return (q, scale): q int8 (..., inter), scale float32 (...).
 */
std::tuple<torch::Tensor, torch::Tensor> SiluAndMulQuantSplit(const torch::Tensor& gate_up,
                                                              int64_t inter);

/*!
 * \brief Fused W8A8 GEMV gate_up + SwiGLU + per-token int8 quantize (shared expert).
 *
 * x: contiguous (M, K) floating tensor with 1 <= M <= 8; wq: contiguous int8
 * (2 * inter, K) with float32 row scales ws (2 * inter,). Persistent workspaces:
 * sw float32 (>= M, inter), max_buf/counter int32 (>= M,) zero-initialized
 * (reset by the last block of each row before returning). Returns (q, scale)
 * with the same rounding as quantize_per_token + linear_w8a8 + silu_and_mul_quant_split.
 */
std::tuple<torch::Tensor, torch::Tensor> LinearW8A8SwigluQuant(
    const torch::Tensor& x, const torch::Tensor& wq, const torch::Tensor& ws,
    const torch::Tensor& sw, const torch::Tensor& max_buf, const torch::Tensor& counter,
    int64_t inter);

/*!
 * \brief Compute one AWQ W4A8 expert on the CPU from cache-layout host weights.
 *
 * ``gu_qw_kj`` has shape (hidden, 2 * inter / 8) and ``dn_qw_kj`` has shape
 * (inter, hidden / 8) (the GPU AWQ layout used by the pinned host cache),
 * with per-channel float32 scales. ``xq_row`` holds the per-token quantized
 * int8 activation values as float32 and ``xs`` its scale. The output row is
 * written as float32 values already rounded to bfloat16 (matching the GPU
 * W4A8 path's intermediate roundings).
 */
void AwqMoeExpertRowKjCpu(const float* xq_row, float xs, int64_t hidden, int64_t inter,
                          const int32_t* gu_qw_kj, const float* gu_sc,
                          const int32_t* dn_qw_kj, const float* dn_sc, float* out_row);

/*!
 * \brief Register one layer for spill MoE (async CPU off-card experts).
 *
 * Host tensors must be pinned CPU memory; ``hidden/inter/topk`` describe the
 * layer; ``max_rows`` is the maximum token batch supported by the host buffers.
 * Returns an opaque token used by ``SpillMoeRing`` / ``SpillMoeFinalize``.
 */
int64_t SpillMoeRegister(const torch::Tensor& host_gate_up_qweight,
                         const torch::Tensor& host_gate_up_scales,
                         const torch::Tensor& host_down_qweight,
                         const torch::Tensor& host_down_scales,
                         const torch::Tensor& ids_host, const torch::Tensor& x_host,
                         const torch::Tensor& w_host, const torch::Tensor& assign_host,
                         int64_t hidden, int64_t inter, int64_t topk, int64_t max_rows);

/*!
 * \brief GPU ring kernel for spill MoE: classify assignments, copy inputs to
 * pinned host memory and signal the CPU worker.
 *
 * ids: (T, topk) int32 CUDA; x: (T, hidden) bf16 CUDA; weights: (T, topk)
 * float32 CUDA; slot_table: (E,) int32 CUDA (>= 0 for on-card experts).
 * mapped_out: (T * topk,) int32 CUDA receiving slot ids (dummy 0 for misses);
 * weights_out: (T * topk,) float32 CUDA receiving weights (-1 for misses);
 * stats: optional int64 CUDA (2,) cache counters (misses added to index 1).
 */
void SpillMoeRing(int64_t token, const torch::Tensor& ids, const torch::Tensor& x,
                  const torch::Tensor& weights, const torch::Tensor& slot_table,
                  const torch::Tensor& mapped_out, const torch::Tensor& weights_out,
                  const torch::Tensor& stats);

/*!
 * \brief GPU fused finalize for spill MoE: wait for the CPU worker, then sum
 * the top-k assignments in order (GPU down rows for hits, pinned CPU rows for
 * misses), apply the shared-expert gate and add, with the exact rounding
 * order of ``MoeFinalizeShared``.
 *
 * down: (T * topk, H) CUDA; weights: (T, topk) float32 CUDA with -1 marking
 * misses; orig_weights: (T, topk) float32 CUDA; shared/x: (T, H) CUDA;
 * gate_w: (H,) CUDA. Returns (T, H).
 */
torch::Tensor SpillMoeFinalize(const torch::Tensor& down, const torch::Tensor& weights,
                               const torch::Tensor& orig_weights, const torch::Tensor& shared,
                               const torch::Tensor& x, const torch::Tensor& gate_w,
                               int64_t token, int64_t topk, int64_t num_tokens);

/*!
 * \brief Fused MoE epilogue: assignment-order routed sum + shared-expert gate + add.
 *
 * down: contiguous (num_tokens * topk, H) with rows in assignment order
 * (row t * topk + j); topk_weights: contiguous float32 (num_tokens, topk);
 * shared: contiguous (num_tokens, H) pre-gate shared-expert output; x: (num_tokens, H);
 * gate_w: (H,). Returns (num_tokens, H):
 *   out[t] = routed_sum[t] + sigmoid(x[t] . gate_w) * shared[t]
 * with the same intermediate roundings as moe_sum_reduce + shared_expert_gate + add.
 */
torch::Tensor MoeFinalizeShared(const torch::Tensor& down, const torch::Tensor& topk_weights,
                                const torch::Tensor& shared, const torch::Tensor& x,
                                const torch::Tensor& gate_w, int64_t topk, int64_t num_tokens);

/*!
 * \brief Paged KV scatter write from token positions (single kernel).
 *
 * k/v: contiguous (T, Hk, D); k_cache/v_cache: contiguous (num_blocks, Hk, block_size, D)
 * with an identity block table (logical block = position / block_size); positions:
 * contiguous int32/int64 (T,). If seq_lens is given, seq_lens[0] is set to seq_len.
 */
void KvCacheWritePos(const torch::Tensor& k, const torch::Tensor& v,
                     const torch::Tensor& k_cache, const torch::Tensor& v_cache,
                     const torch::Tensor& positions, int64_t block_size,
                     const std::optional<torch::Tensor>& seq_lens, int64_t seq_len);

/*!
 * \brief DFlash2 block-local dynamic grouped causal conv.
 *
 * x: (B, H); delta: (B, taps * num_groups); base: (taps, H); H = num_groups * group_size.
 * out[b, j] = sum_tap (base[tap, j] + delta[b, tap, j / group_size]) * x[b - tap, j].
 */
torch::Tensor Dflash2GroupedConv(const torch::Tensor& x, const torch::Tensor& delta,
                                 const torch::Tensor& base, int64_t num_groups, int64_t group_size,
                                 int64_t taps, int64_t delta_offset);

/*!
 * \brief Fused DFlash2 conv + residual add + RMSNorm.
 *
 * Returns (h, updated): updated = round(residual + grouped_conv(x, delta, base)),
 * h = rmsnorm(updated, norm_weight, eps). ``delta_offset`` selects the tap slice
 * inside the full ``delta`` row (avoiding a strided slice copy).
 */
std::tuple<torch::Tensor, torch::Tensor> Dflash2ConvAddNorm(
    const torch::Tensor& x, const torch::Tensor& delta, const torch::Tensor& base,
    const torch::Tensor& residual, const torch::Tensor& norm_weight, int64_t num_groups,
    int64_t group_size, int64_t taps, double eps, int64_t delta_offset);

/*!
 * \brief Fused DFlash2 greedy candidate-selector walk.
 *
 * unary: float32 (P, topk); cand_ids: int64 (P, topk); h_sel: float32 (P, rank);
 * pred_q/succ_q: int8 (V, rank) with float32 scales (V,); anchor: int64 (1,).
 * Returns int64 (P,) selected token ids (slot s depends on slot s-1's selection).
 */
torch::Tensor Dflash2SelectorWalk(const torch::Tensor& unary, const torch::Tensor& cand_ids,
                                  const torch::Tensor& h_sel, const torch::Tensor& pred_q,
                                  const torch::Tensor& pred_scale, const torch::Tensor& succ_q,
                                  const torch::Tensor& succ_scale, const torch::Tensor& anchor);

/*!
 * \brief Write a DFlash2 draft block's K/V into the draft cache.
 *
 * k_cache/v_cache: contiguous (T_cache, Hk, D); k_blk/v_blk: contiguous (B, Hk, D);
 * prefix_t: int32/int64 (1,) start position; writes rows prefix_t[0] + b.
 */
void Dflash2BlockWriteKv(const torch::Tensor& k_cache, const torch::Tensor& v_cache,
                         const torch::Tensor& k_blk, const torch::Tensor& v_blk,
                         const torch::Tensor& prefix_t);

/*!
 * \brief Copy a batch of contiguous tensors in one kernel.
 *
 * All tensors must share dtype/device; dst[i] and src[i] must have identical
 * shapes. Used for batched recorder snapshots.
 */
void BatchCopy(const std::vector<torch::Tensor>& dst, const std::vector<torch::Tensor>& src);

}  // namespace tinyops

#endif  // TINYOPS_OPS_H_
