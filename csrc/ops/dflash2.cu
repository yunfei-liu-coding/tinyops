/*!
 * \file tinyops/ops/dflash2.cu
 * \brief DFlash2 draft-model fused helpers:
 *   - dflash2_grouped_conv: dynamic grouped depthwise causal conv (block-local)
 *   - dflash2_conv_add_norm: grouped conv + residual add + RMSNorm
 *   - dflash2_selector_walk: greedy candidate-selector walk (codebook bilinear)
 *   - dflash2_block_write_kv: write a draft block's K/V into the draft cache
 */
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

constexpr int kDraftThreads = 256;
constexpr int kDraftNormThreads = 1024;

// ---------------------------------------------------------------------------
// dflash2_grouped_conv
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void Dflash2GroupedConvKernel(const scalar_t* __restrict__ x,
                                         const scalar_t* __restrict__ delta,
                                         const scalar_t* __restrict__ base,
                                         scalar_t* __restrict__ out, int64_t B, int64_t H,
                                         int64_t num_groups, int64_t group_size, int64_t taps,
                                         int64_t delta_stride, int64_t delta_offset) {
  const int64_t b = blockIdx.x;
  const int64_t j = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  if (b >= B || j >= H) {
    return;
  }
  const int64_t g = j / group_size;
  float acc = 0.0f;
  for (int64_t tap = 0; tap < taps; ++tap) {
    if (b < tap) {
      continue;
    }
    const float coeff =
        static_cast<float>(base[tap * H + j]) +
        static_cast<float>(delta[b * delta_stride + delta_offset + tap * num_groups + g]);
    acc += coeff * static_cast<float>(x[(b - tap) * H + j]);
  }
  out[b * H + j] = static_cast<scalar_t>(acc);
}

template <typename scalar_t>
void Dflash2GroupedConvCpu(const scalar_t* x, const scalar_t* delta, const scalar_t* base,
                           scalar_t* out, int64_t B, int64_t H, int64_t num_groups,
                           int64_t group_size, int64_t taps, int64_t delta_stride,
                           int64_t delta_offset) {
  for (int64_t b = 0; b < B; ++b) {
    for (int64_t j = 0; j < H; ++j) {
      const int64_t g = j / group_size;
      float acc = 0.0f;
      for (int64_t tap = 0; tap < taps; ++tap) {
        if (b < tap) {
          continue;
        }
        const float coeff =
            static_cast<float>(base[tap * H + j]) +
            static_cast<float>(delta[b * delta_stride + delta_offset + tap * num_groups + g]);
        acc += coeff * static_cast<float>(x[(b - tap) * H + j]);
      }
      out[b * H + j] = static_cast<scalar_t>(acc);
    }
  }
}

// ---------------------------------------------------------------------------
// dflash2_conv_add_norm
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void Dflash2ConvAddNormKernel(const scalar_t* __restrict__ x,
                                         const scalar_t* __restrict__ delta,
                                         const scalar_t* __restrict__ base,
                                         const scalar_t* __restrict__ residual,
                                         const scalar_t* __restrict__ norm_weight,
                                         scalar_t* __restrict__ h_out, scalar_t* __restrict__ upd_out,
                                         int64_t B, int64_t H, int64_t num_groups,
                                         int64_t group_size, int64_t taps, float eps,
                                         int64_t delta_stride, int64_t delta_offset) {
  __shared__ float red[kDraftNormThreads / 32];
  const int64_t b = blockIdx.x;
  if (b >= B) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  float sum_sq = 0.0f;
  for (int64_t j = tid; j < H; j += kDraftNormThreads) {
    const int64_t g = j / group_size;
    float conv = 0.0f;
    for (int64_t tap = 0; tap < taps; ++tap) {
      if (b < tap) {
        continue;
      }
      const float coeff =
          static_cast<float>(base[tap * H + j]) +
          static_cast<float>(delta[b * delta_stride + delta_offset + tap * num_groups + g]);
      conv += coeff * static_cast<float>(x[(b - tap) * H + j]);
    }
    const float upd_f = static_cast<float>(residual[b * H + j]) + conv;
    const scalar_t upd = static_cast<scalar_t>(upd_f);
    upd_out[b * H + j] = upd;
    const float uf = static_cast<float>(upd);
    sum_sq += uf * uf;
  }
  const float total = BlockReduceSum<kDraftNormThreads>(sum_sq, red);
  const float inv_rms = rsqrtf(total / static_cast<float>(H) + eps);
  for (int64_t j = tid; j < H; j += kDraftNormThreads) {
    const float uf = static_cast<float>(upd_out[b * H + j]);
    h_out[b * H + j] = static_cast<scalar_t>(uf * inv_rms * static_cast<float>(norm_weight[j]));
  }
}

template <typename scalar_t>
void Dflash2ConvAddNormCpu(const scalar_t* x, const scalar_t* delta, const scalar_t* base,
                           const scalar_t* residual, const scalar_t* norm_weight,
                           scalar_t* h_out, scalar_t* upd_out, int64_t B, int64_t H,
                           int64_t num_groups, int64_t group_size, int64_t taps, float eps,
                           int64_t delta_stride, int64_t delta_offset) {
  for (int64_t b = 0; b < B; ++b) {
    double sum_sq = 0.0;
    for (int64_t j = 0; j < H; ++j) {
      const int64_t g = j / group_size;
      float conv = 0.0f;
      for (int64_t tap = 0; tap < taps; ++tap) {
        if (b < tap) {
          continue;
        }
        const float coeff =
            static_cast<float>(base[tap * H + j]) +
            static_cast<float>(delta[b * delta_stride + delta_offset + tap * num_groups + g]);
        conv += coeff * static_cast<float>(x[(b - tap) * H + j]);
      }
      const float upd_f = static_cast<float>(residual[b * H + j]) + conv;
      const scalar_t upd = static_cast<scalar_t>(upd_f);
      upd_out[b * H + j] = upd;
      const double uf = static_cast<double>(upd);
      sum_sq += uf * uf;
    }
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(H) + eps));
    for (int64_t j = 0; j < H; ++j) {
      const float uf = static_cast<float>(upd_out[b * H + j]);
      h_out[b * H + j] = static_cast<scalar_t>(uf * inv_rms * static_cast<float>(norm_weight[j]));
    }
  }
}

// ---------------------------------------------------------------------------
// dflash2_selector_walk
// ---------------------------------------------------------------------------
template <int kThreads>
__global__ void Dflash2SelectorWalkKernel(
    const float* __restrict__ unary, const int64_t* __restrict__ cand_ids,
    const float* __restrict__ h_sel, const int8_t* __restrict__ pred_q,
    const float* __restrict__ pred_scale, const int8_t* __restrict__ succ_q,
    const float* __restrict__ succ_scale, const int64_t* __restrict__ anchor,
    int64_t* __restrict__ out, int64_t num_pred, int64_t topk, int64_t rank) {
  extern __shared__ float smem[];
  float* pred_vec = smem;
  float* scores = smem + rank;
  __shared__ int64_t cur;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  constexpr int kWarps = kThreads / 32;
  for (int64_t slot = 0; slot < num_pred; ++slot) {
    if (tid == 0) {
      cur = (slot == 0) ? anchor[0] : out[slot - 1];
    }
    __syncthreads();
    const int64_t token = cur;
    const float pscale = pred_scale[token];
    const int8_t* pq = pred_q + token * rank;
    const float* hs = h_sel + slot * rank;
    for (int64_t r = tid; r < rank; r += kThreads) {
      pred_vec[r] = (static_cast<float>(pq[r]) * pscale) * hs[r];
    }
    __syncthreads();
    const float* urow = unary + slot * topk;
    const int64_t* crow = cand_ids + slot * topk;
    for (int64_t c = warp; c < topk; c += kWarps) {
      const int64_t cand = crow[c];
      const int8_t* sq = succ_q + cand * rank;
      const float sscale = succ_scale[cand];
      float acc = 0.0f;
      for (int64_t r = lane; r < rank; r += 32) {
        acc += (static_cast<float>(sq[r]) * sscale) * pred_vec[r];
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
      }
      if (lane == 0) {
        scores[c] = urow[c] + acc;
      }
    }
    __syncthreads();
    if (tid == 0) {
      int64_t best = 0;
      for (int64_t c = 1; c < topk; ++c) {
        if (scores[c] > scores[best]) {
          best = c;
        }
      }
      out[slot] = crow[best];
    }
    __syncthreads();
  }
}

void Dflash2SelectorWalkCpu(const float* unary, const int64_t* cand_ids, const float* h_sel,
                            const int8_t* pred_q, const float* pred_scale, const int8_t* succ_q,
                            const float* succ_scale, const int64_t* anchor, int64_t* out,
                            int64_t num_pred, int64_t topk, int64_t rank) {
  std::vector<float> pred(static_cast<size_t>(rank));
  std::vector<float> scores(static_cast<size_t>(topk));
  for (int64_t slot = 0; slot < num_pred; ++slot) {
    const int64_t token = (slot == 0) ? anchor[0] : out[slot - 1];
    const float pscale = pred_scale[token];
    const int8_t* pq = pred_q + token * rank;
    const float* hs = h_sel + slot * rank;
    for (int64_t r = 0; r < rank; ++r) {
      pred[static_cast<size_t>(r)] = (static_cast<float>(pq[r]) * pscale) * hs[r];
    }
    const float* urow = unary + slot * topk;
    const int64_t* crow = cand_ids + slot * topk;
    for (int64_t c = 0; c < topk; ++c) {
      const int64_t cand = crow[c];
      const int8_t* sq = succ_q + cand * rank;
      const float sscale = succ_scale[cand];
      float acc = 0.0f;
      for (int64_t r = 0; r < rank; ++r) {
        acc += (static_cast<float>(sq[r]) * sscale) * pred[static_cast<size_t>(r)];
      }
      scores[static_cast<size_t>(c)] = urow[c] + acc;
    }
    int64_t best = 0;
    for (int64_t c = 1; c < topk; ++c) {
      if (scores[static_cast<size_t>(c)] > scores[static_cast<size_t>(best)]) {
        best = c;
      }
    }
    out[slot] = crow[best];
  }
}

// ---------------------------------------------------------------------------
// dflash2_block_write_kv
// ---------------------------------------------------------------------------
template <typename scalar_t, typename idx_t>
__global__ void Dflash2BlockWriteKvKernel(scalar_t* __restrict__ k_cache,
                                          scalar_t* __restrict__ v_cache,
                                          const scalar_t* __restrict__ k_blk,
                                          const scalar_t* __restrict__ v_blk,
                                          const idx_t* __restrict__ prefix_t, int64_t B,
                                          int64_t num_heads, int64_t head_dim) {
  const int64_t total = B * num_heads * head_dim;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t b = idx / (num_heads * head_dim);
    const int64_t rem = idx - b * (num_heads * head_dim);
    const int64_t h = rem / head_dim;
    const int64_t d = rem - h * head_dim;
    const int64_t pos = static_cast<int64_t>(prefix_t[0]) + b;
    const int64_t dst = (pos * num_heads + h) * head_dim + d;
    k_cache[dst] = k_blk[idx];
    v_cache[dst] = v_blk[idx];
  }
}

template <typename scalar_t, typename idx_t>
void Dflash2BlockWriteKvCpu(scalar_t* k_cache, scalar_t* v_cache, const scalar_t* k_blk,
                            const scalar_t* v_blk, const idx_t* prefix_t, int64_t B,
                            int64_t num_heads, int64_t head_dim) {
  for (int64_t b = 0; b < B; ++b) {
    const int64_t pos = static_cast<int64_t>(prefix_t[0]) + b;
    for (int64_t h = 0; h < num_heads; ++h) {
      for (int64_t d = 0; d < head_dim; ++d) {
        const int64_t dst = (pos * num_heads + h) * head_dim + d;
        const int64_t src = (b * num_heads + h) * head_dim + d;
        k_cache[dst] = k_blk[src];
        v_cache[dst] = v_blk[src];
      }
    }
  }
}

}  // namespace

torch::Tensor Dflash2GroupedConv(const torch::Tensor& x, const torch::Tensor& delta,
                                 const torch::Tensor& base, int64_t num_groups, int64_t group_size,
                                 int64_t taps, int64_t delta_offset) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.dflash2_grouped_conv: expected a CPU or CUDA tensor, got device ",
              x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.dflash2_grouped_conv: unsupported dtype ", x.scalar_type());
  TORCH_CHECK(x.is_contiguous() && delta.is_contiguous() && base.is_contiguous(),
              "tinyops.dflash2_grouped_conv: x, delta and base must be contiguous");
  TORCH_CHECK(x.dim() == 2, "tinyops.dflash2_grouped_conv: x must be 2-D (B, H)");
  TORCH_CHECK(delta.dim() == 2, "tinyops.dflash2_grouped_conv: delta must be 2-D (B, taps*ng)");
  TORCH_CHECK(base.dim() == 2, "tinyops.dflash2_grouped_conv: base must be 2-D (taps, H)");
  const int64_t B = x.size(0);
  const int64_t H = x.size(1);
  TORCH_CHECK(num_groups > 0 && group_size > 0 && H == num_groups * group_size,
              "tinyops.dflash2_grouped_conv: H (", H, ") must equal num_groups (", num_groups,
              ") * group_size (", group_size, ")");
  TORCH_CHECK(taps > 0 && delta.size(0) == B && delta_offset >= 0 &&
                  delta.size(1) >= delta_offset + taps * num_groups && base.size(0) == taps &&
                  base.size(1) == H,
              "tinyops.dflash2_grouped_conv: shape mismatch for delta/base");
  TORCH_CHECK(delta.scalar_type() == x.scalar_type() && base.scalar_type() == x.scalar_type() &&
                  delta.device() == x.device() && base.device() == x.device(),
              "tinyops.dflash2_grouped_conv: delta/base must match x dtype and device");
  torch::Tensor out = torch::empty_like(x);
  if (B == 0 || H == 0) {
    return out;
  }
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>(B),
                    static_cast<unsigned int>(CeilDiv(H, kDraftThreads)));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                    "dflash2_grouped_conv_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        Dflash2GroupedConvKernel<scalar_t>
                                            <<<grid, kDraftThreads, 0, stream>>>(
                                                x.data_ptr<scalar_t>(), delta.data_ptr<scalar_t>(),
                                                base.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
                                                B, H, num_groups, group_size, taps,
                                                delta.size(1), delta_offset);
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                  "dflash2_grouped_conv_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      Dflash2GroupedConvCpu<scalar_t>(
                                          x.data_ptr<scalar_t>(), delta.data_ptr<scalar_t>(),
                                          base.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), B,
                                          H, num_groups, group_size, taps, delta.size(1),
                                          delta_offset);
                                    }
                                  });
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> Dflash2ConvAddNorm(
    const torch::Tensor& x, const torch::Tensor& delta, const torch::Tensor& base,
    const torch::Tensor& residual, const torch::Tensor& norm_weight, int64_t num_groups,
    int64_t group_size, int64_t taps, double eps, int64_t delta_offset) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.dflash2_conv_add_norm: expected a CPU or CUDA tensor, got device ",
              x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.dflash2_conv_add_norm: unsupported dtype ", x.scalar_type());
  TORCH_CHECK(x.is_contiguous() && delta.is_contiguous() && base.is_contiguous() &&
                  residual.is_contiguous() && norm_weight.is_contiguous(),
              "tinyops.dflash2_conv_add_norm: all inputs must be contiguous");
  TORCH_CHECK(x.dim() == 2, "tinyops.dflash2_conv_add_norm: x must be 2-D (B, H)");
  const int64_t B = x.size(0);
  const int64_t H = x.size(1);
  TORCH_CHECK(num_groups > 0 && group_size > 0 && H == num_groups * group_size,
              "tinyops.dflash2_conv_add_norm: H must equal num_groups * group_size");
  TORCH_CHECK(taps > 0 && delta.dim() == 2 && delta.size(0) == B && delta_offset >= 0 &&
                  delta.size(1) >= delta_offset + taps * num_groups && base.dim() == 2 &&
                  base.size(0) == taps && base.size(1) == H,
              "tinyops.dflash2_conv_add_norm: shape mismatch for delta/base");
  TORCH_CHECK(residual.sizes().equals(x.sizes()),
              "tinyops.dflash2_conv_add_norm: residual must match x shape");
  TORCH_CHECK(norm_weight.dim() == 1 && norm_weight.size(0) == H,
              "tinyops.dflash2_conv_add_norm: norm_weight must be 1-D (H,)");
  TORCH_CHECK(delta.scalar_type() == x.scalar_type() && base.scalar_type() == x.scalar_type() &&
                  residual.scalar_type() == x.scalar_type() &&
                  norm_weight.scalar_type() == x.scalar_type(),
              "tinyops.dflash2_conv_add_norm: all inputs must share dtype");
  TORCH_CHECK(delta.device() == x.device() && base.device() == x.device() &&
                  residual.device() == x.device() && norm_weight.device() == x.device(),
              "tinyops.dflash2_conv_add_norm: all inputs must be on the same device");
  torch::Tensor h = torch::empty_like(x);
  torch::Tensor upd = torch::empty_like(x);
  if (B == 0 || H == 0) {
    return std::make_tuple(h, upd);
  }
  const float feps = static_cast<float>(eps);
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const unsigned int blocks = static_cast<unsigned int>(B);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                    "dflash2_conv_add_norm_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        Dflash2ConvAddNormKernel<scalar_t>
                                            <<<blocks, kDraftNormThreads, 0, stream>>>(
                                                x.data_ptr<scalar_t>(), delta.data_ptr<scalar_t>(),
                                                base.data_ptr<scalar_t>(),
                                                residual.data_ptr<scalar_t>(),
                                                norm_weight.data_ptr<scalar_t>(),
                                                h.data_ptr<scalar_t>(), upd.data_ptr<scalar_t>(),
                                                B, H, num_groups, group_size, taps, feps,
                                                delta.size(1), delta_offset);
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return std::make_tuple(h, upd);
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                  "dflash2_conv_add_norm_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      Dflash2ConvAddNormCpu<scalar_t>(
                                          x.data_ptr<scalar_t>(), delta.data_ptr<scalar_t>(),
                                          base.data_ptr<scalar_t>(),
                                          residual.data_ptr<scalar_t>(),
                                          norm_weight.data_ptr<scalar_t>(),
                                          h.data_ptr<scalar_t>(), upd.data_ptr<scalar_t>(), B, H,
                                          num_groups, group_size, taps, feps, delta.size(1),
                                          delta_offset);
                                    }
                                  });
  return std::make_tuple(h, upd);
}

torch::Tensor Dflash2SelectorWalk(const torch::Tensor& unary, const torch::Tensor& cand_ids,
                                  const torch::Tensor& h_sel, const torch::Tensor& pred_q,
                                  const torch::Tensor& pred_scale, const torch::Tensor& succ_q,
                                  const torch::Tensor& succ_scale, const torch::Tensor& anchor) {
  TORCH_CHECK(unary.is_cpu() || unary.is_cuda(),
              "tinyops.dflash2_selector_walk: expected a CPU or CUDA tensor, got device ",
              unary.device());
  TORCH_CHECK(unary.is_contiguous() && unary.dim() == 2 && unary.scalar_type() == at::kFloat,
              "tinyops.dflash2_selector_walk: unary must be contiguous float32 (P, topk)");
  const int64_t P = unary.size(0);
  const int64_t topk = unary.size(1);
  TORCH_CHECK(cand_ids.is_contiguous() && cand_ids.dim() == 2 && cand_ids.size(0) == P &&
                  cand_ids.size(1) == topk && cand_ids.scalar_type() == at::kLong,
              "tinyops.dflash2_selector_walk: cand_ids must be contiguous int64 (P, topk)");
  TORCH_CHECK(h_sel.is_contiguous() && h_sel.dim() == 2 && h_sel.size(0) == P &&
                  h_sel.scalar_type() == at::kFloat,
              "tinyops.dflash2_selector_walk: h_sel must be contiguous float32 (P, rank)");
  const int64_t rank = h_sel.size(1);
  TORCH_CHECK(rank > 0 && topk > 0,
              "tinyops.dflash2_selector_walk: rank and topk must be > 0");
  TORCH_CHECK(pred_q.is_contiguous() && pred_q.dim() == 2 && pred_q.size(1) == rank &&
                  pred_q.scalar_type() == at::kChar,
              "tinyops.dflash2_selector_walk: pred_q must be contiguous int8 (V, rank)");
  TORCH_CHECK(succ_q.is_contiguous() && succ_q.sizes().equals(pred_q.sizes()) &&
                  succ_q.scalar_type() == at::kChar,
              "tinyops.dflash2_selector_walk: succ_q must be contiguous int8 (V, rank)");
  TORCH_CHECK(pred_scale.is_contiguous() && pred_scale.dim() == 1 &&
                  pred_scale.size(0) == pred_q.size(0) && pred_scale.scalar_type() == at::kFloat,
              "tinyops.dflash2_selector_walk: pred_scale must be contiguous float32 (V,)");
  TORCH_CHECK(succ_scale.is_contiguous() && succ_scale.sizes().equals(pred_scale.sizes()) &&
                  succ_scale.scalar_type() == at::kFloat,
              "tinyops.dflash2_selector_walk: succ_scale must be contiguous float32 (V,)");
  TORCH_CHECK(anchor.is_contiguous() && anchor.dim() == 1 && anchor.size(0) == 1 &&
                  anchor.scalar_type() == at::kLong,
              "tinyops.dflash2_selector_walk: anchor must be contiguous int64 (1,)");
  TORCH_CHECK(cand_ids.device() == unary.device() && h_sel.device() == unary.device() &&
                  pred_q.device() == unary.device() && pred_scale.device() == unary.device() &&
                  succ_q.device() == unary.device() && succ_scale.device() == unary.device() &&
                  anchor.device() == unary.device(),
              "tinyops.dflash2_selector_walk: all tensors must be on the same device");
  torch::Tensor out = torch::empty({P}, unary.options().dtype(at::kLong));
  if (P == 0) {
    return out;
  }
  if (unary.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(unary.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t smem = static_cast<size_t>(rank + topk) * sizeof(float);
    Dflash2SelectorWalkKernel<kDraftThreads><<<1, kDraftThreads, smem, stream>>>(
        unary.data_ptr<float>(), cand_ids.data_ptr<int64_t>(), h_sel.data_ptr<float>(),
        pred_q.data_ptr<int8_t>(), pred_scale.data_ptr<float>(), succ_q.data_ptr<int8_t>(),
        succ_scale.data_ptr<float>(), anchor.data_ptr<int64_t>(), out.data_ptr<int64_t>(), P, topk,
        rank);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }
  Dflash2SelectorWalkCpu(unary.data_ptr<float>(), cand_ids.data_ptr<int64_t>(),
                         h_sel.data_ptr<float>(), pred_q.data_ptr<int8_t>(),
                         pred_scale.data_ptr<float>(), succ_q.data_ptr<int8_t>(),
                         succ_scale.data_ptr<float>(), anchor.data_ptr<int64_t>(),
                         out.data_ptr<int64_t>(), P, topk, rank);
  return out;
}

void Dflash2BlockWriteKv(const torch::Tensor& k_cache, const torch::Tensor& v_cache,
                         const torch::Tensor& k_blk, const torch::Tensor& v_blk,
                         const torch::Tensor& prefix_t) {
  TORCH_CHECK(k_blk.is_cpu() || k_blk.is_cuda(),
              "tinyops.dflash2_block_write_kv: expected a CPU or CUDA tensor, got device ",
              k_blk.device());
  TORCH_CHECK(k_blk.scalar_type() == at::kFloat || k_blk.scalar_type() == at::kHalf ||
                  k_blk.scalar_type() == at::kBFloat16,
              "tinyops.dflash2_block_write_kv: unsupported dtype ", k_blk.scalar_type());
  TORCH_CHECK(k_blk.is_contiguous() && v_blk.is_contiguous() && k_cache.is_contiguous() &&
                  v_cache.is_contiguous(),
              "tinyops.dflash2_block_write_kv: all tensors must be contiguous");
  TORCH_CHECK(k_blk.dim() == 3 && v_blk.sizes().equals(k_blk.sizes()),
              "tinyops.dflash2_block_write_kv: k_blk and v_blk must be 3-D (B, Hk, D)");
  TORCH_CHECK(k_cache.dim() == 3 && v_cache.sizes().equals(k_cache.sizes()),
              "tinyops.dflash2_block_write_kv: caches must be 3-D (T, Hk, D)");
  const int64_t B = k_blk.size(0);
  const int64_t num_heads = k_blk.size(1);
  const int64_t head_dim = k_blk.size(2);
  TORCH_CHECK(k_cache.size(1) == num_heads && k_cache.size(2) == head_dim,
              "tinyops.dflash2_block_write_kv: cache shape ", k_cache.sizes(),
              " does not match k_blk ", k_blk.sizes());
  TORCH_CHECK(v_blk.scalar_type() == k_blk.scalar_type() &&
                  k_cache.scalar_type() == k_blk.scalar_type() &&
                  v_cache.scalar_type() == k_blk.scalar_type(),
              "tinyops.dflash2_block_write_kv: all tensors must share dtype");
  TORCH_CHECK(v_blk.device() == k_blk.device() && k_cache.device() == k_blk.device() &&
                  v_cache.device() == k_blk.device() && prefix_t.device() == k_blk.device(),
              "tinyops.dflash2_block_write_kv: all tensors must be on the same device");
  TORCH_CHECK(prefix_t.is_contiguous() && prefix_t.dim() == 1 && prefix_t.size(0) == 1 &&
                  (prefix_t.scalar_type() == at::kInt || prefix_t.scalar_type() == at::kLong),
              "tinyops.dflash2_block_write_kv: prefix_t must be contiguous int32/int64 (1,)");
  if (B == 0 || num_heads == 0 || head_dim == 0) {
    return;
  }
  if (k_blk.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(k_blk.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t total = B * num_heads * head_dim;
    const unsigned int blocks = static_cast<unsigned int>(CeilDiv(total, kDraftThreads));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, k_blk.scalar_type(),
                                    "dflash2_block_write_kv_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        if (prefix_t.scalar_type() == at::kInt) {
                                          Dflash2BlockWriteKvKernel<scalar_t, int32_t>
                                              <<<blocks, kDraftThreads, 0, stream>>>(
                                                  k_cache.data_ptr<scalar_t>(),
                                                  v_cache.data_ptr<scalar_t>(),
                                                  k_blk.data_ptr<scalar_t>(),
                                                  v_blk.data_ptr<scalar_t>(),
                                                  prefix_t.data_ptr<int32_t>(), B, num_heads,
                                                  head_dim);
                                        } else {
                                          Dflash2BlockWriteKvKernel<scalar_t, int64_t>
                                              <<<blocks, kDraftThreads, 0, stream>>>(
                                                  k_cache.data_ptr<scalar_t>(),
                                                  v_cache.data_ptr<scalar_t>(),
                                                  k_blk.data_ptr<scalar_t>(),
                                                  v_blk.data_ptr<scalar_t>(),
                                                  prefix_t.data_ptr<int64_t>(), B, num_heads,
                                                  head_dim);
                                        }
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return;
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, k_blk.scalar_type(),
                                  "dflash2_block_write_kv_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      if (prefix_t.scalar_type() == at::kInt) {
                                        Dflash2BlockWriteKvCpu<scalar_t, int32_t>(
                                            k_cache.data_ptr<scalar_t>(),
                                            v_cache.data_ptr<scalar_t>(),
                                            k_blk.data_ptr<scalar_t>(), v_blk.data_ptr<scalar_t>(),
                                            prefix_t.data_ptr<int32_t>(), B, num_heads, head_dim);
                                      } else {
                                        Dflash2BlockWriteKvCpu<scalar_t, int64_t>(
                                            k_cache.data_ptr<scalar_t>(),
                                            v_cache.data_ptr<scalar_t>(),
                                            k_blk.data_ptr<scalar_t>(), v_blk.data_ptr<scalar_t>(),
                                            prefix_t.data_ptr<int64_t>(), B, num_heads, head_dim);
                                      }
                                    }
                                  });
}

}  // namespace tinyops
