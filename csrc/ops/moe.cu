/*!
 * \file tinyops/ops/moe.cu
 * \brief Mixture-of-Experts primitives (Qwen4-35B-A3B / Qwen2Moe / Qwen3-MoE):
 * routing (topk_softmax), shared-expert sigmoid gate (shared_expert_gate),
 * expert block alignment (moe_align_block_size), token permutation
 * (moe_permute), grouped expert GEMM (grouped_gemm) and weighted reduction
 * (moe_sum_reduce / moe_topk_sum).
 *
 * Typical pipeline (per MoE layer):
 *   weights, ids = topk_softmax(router_logits, k)
 *   sorted_ids, expert_ids, num_post = moe_align_block_size(ids, E, block_m)
 *   xp = moe_permute(hidden, sorted_ids, k)
 *   gate_up = grouped_gemm(xp, w13, expert_ids, block_m)
 *   act = silu_and_mul(gate_up[:, :I], gate_up[:, I:])
 *   down = grouped_gemm(act, w2, expert_ids, block_m)
 *   out = moe_sum_reduce(down, weights, sorted_ids, k, num_tokens)
 *   out += shared_expert_gate(hidden, gate_w, shared_expert_out)
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include <ATen/Dispatch.h>

#include "tinyops/awq.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

// ---------------------------------------------------------------------------
// Shared CUDA helpers
// ---------------------------------------------------------------------------
template <int kThreads>
__device__ __forceinline__ float BlockReduceMax(float val, float* shared) {
  static_assert(kThreads % 32 == 0 && kThreads <= 1024);
  constexpr int kWarps = kThreads / 32;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    shared[warp] = val;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kWarps) ? shared[lane] : -INFINITY;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    if (lane == 0) {
      shared[0] = v;
    }
  }
  __syncthreads();
  const float result = shared[0];
  __syncthreads();
  return result;
}

// Block-wide argmax with lower-index tie-breaking; result broadcast to all threads.
template <int kThreads>
__device__ __forceinline__ void BlockReduceArgMax(float val, int idx, float* shared_v,
                                                  int* shared_i, float& out_val, int& out_idx) {
  static_assert(kThreads % 32 == 0 && kThreads <= 1024);
  constexpr int kWarps = kThreads / 32;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, val, offset);
    const int oi = __shfl_down_sync(0xffffffffu, idx, offset);
    if (ov > val || (ov == val && oi < idx)) {
      val = ov;
      idx = oi;
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    shared_v[warp] = val;
    shared_i[warp] = idx;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kWarps) ? shared_v[lane] : -INFINITY;
    int i = (lane < kWarps) ? shared_i[lane] : 0x7fffffff;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, v, offset);
      const int oi = __shfl_down_sync(0xffffffffu, i, offset);
      if (ov > v || (ov == v && oi < i)) {
        v = ov;
        i = oi;
      }
    }
    if (lane == 0) {
      shared_v[0] = v;
      shared_i[0] = i;
    }
  }
  __syncthreads();
  out_val = shared_v[0];
  out_idx = shared_i[0];
  __syncthreads();
}

__host__ __device__ __forceinline__ int64_t ReadIndex(const void* ptr, int64_t i, bool is64) {
  return is64 ? reinterpret_cast<const int64_t*>(ptr)[i]
              : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

template <typename scalar_t>
__global__ void CastFloatToScalarKernel(const float* __restrict__ src, scalar_t* __restrict__ dst,
                                        int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (; idx < n; idx += stride) {
    dst[idx] = static_cast<scalar_t>(src[idx]);
  }
}

// ---------------------------------------------------------------------------
// topk_softmax
// ---------------------------------------------------------------------------
template <typename scalar_t>
void TopkSoftmaxCpu(const scalar_t* logits, float* weights, int32_t* ids, int64_t rows,
                    int64_t experts, int64_t k, bool normalize) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  std::vector<float> probs(static_cast<size_t>(experts));
  std::vector<uint8_t> used(static_cast<size_t>(experts));
  for (int64_t r = 0; r < rows; ++r) {
    const scalar_t* lr = logits + r * experts;
    float row_max = neg_inf;
    for (int64_t e = 0; e < experts; ++e) {
      const float v = static_cast<float>(lr[e]);
      if (v > row_max) row_max = v;
    }
    double sum = 0.0;
    for (int64_t e = 0; e < experts; ++e) {
      const float v = static_cast<float>(lr[e]);
      const double p =
          (v == neg_inf) ? 0.0 : std::exp(static_cast<double>(v) - static_cast<double>(row_max));
      probs[static_cast<size_t>(e)] = static_cast<float>(p);
      sum += p;
    }
    const double inv_sum = sum > 0.0 ? 1.0 / sum : 0.0;
    for (int64_t e = 0; e < experts; ++e) {
      probs[static_cast<size_t>(e)] = static_cast<float>(probs[static_cast<size_t>(e)] * inv_sum);
      used[static_cast<size_t>(e)] = 0;
    }
    float top_sum = 0.0f;
    for (int64_t j = 0; j < k; ++j) {
      int64_t best = -1;
      float best_val = neg_inf;
      for (int64_t e = 0; e < experts; ++e) {
        if (used[static_cast<size_t>(e)]) continue;
        const float w = probs[static_cast<size_t>(e)];
        if (best < 0 || w > best_val) {
          best = e;
          best_val = w;
        }
      }
      used[static_cast<size_t>(best)] = 1;
      ids[r * k + j] = static_cast<int32_t>(best);
      weights[r * k + j] = best_val;
      top_sum += best_val;
    }
    if (normalize && top_sum > 0.0f) {
      const float inv = 1.0f / top_sum;
      for (int64_t j = 0; j < k; ++j) {
        weights[r * k + j] *= inv;
      }
    }
  }
}

template <typename scalar_t, int kThreads>
__global__ void TopkSoftmaxKernel(const scalar_t* __restrict__ logits,
                                  float* __restrict__ weights, int32_t* __restrict__ ids,
                                  int64_t rows, int64_t experts, int64_t k, bool normalize) {
  __shared__ float red_v[kThreads / 32];
  __shared__ int red_i[kThreads / 32];
  extern __shared__ float s_probs[];
  const int tid = static_cast<int>(threadIdx.x);
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const scalar_t* lr = logits + row * experts;
    float local_max = -INFINITY;
    for (int64_t e = tid; e < experts; e += kThreads) {
      const float v = static_cast<float>(lr[e]);
      if (v > local_max) local_max = v;
    }
    const float row_max = BlockReduceMax<kThreads>(local_max, red_v);
    float local_sum = 0.0f;
    for (int64_t e = tid; e < experts; e += kThreads) {
      const float v = static_cast<float>(lr[e]);
      const float p = (v == -INFINITY) ? 0.0f : expf(v - row_max);
      s_probs[e] = p;
      local_sum += p;
    }
    const float total = BlockReduceSum<kThreads>(local_sum, red_v);
    const float inv_total = total > 0.0f ? 1.0f / total : 0.0f;
    for (int64_t e = tid; e < experts; e += kThreads) {
      s_probs[e] *= inv_total;
    }
    __syncthreads();
    for (int64_t j = 0; j < k; ++j) {
      float best_val = -INFINITY;
      int best_idx = 0x7fffffff;
      for (int64_t e = tid; e < experts; e += kThreads) {
        const float w = s_probs[e];
        const int ei = static_cast<int>(e);
        if (w > best_val || (w == best_val && ei < best_idx)) {
          best_val = w;
          best_idx = ei;
        }
      }
      float gv = -INFINITY;
      int gi = 0;
      BlockReduceArgMax<kThreads>(best_val, best_idx, red_v, red_i, gv, gi);
      if (tid == 0) {
        ids[row * k + j] = gi;
        weights[row * k + j] = gv;
        s_probs[gi] = -INFINITY;
      }
      __syncthreads();
    }
    if (tid == 0 && normalize) {
      float sum = 0.0f;
      for (int64_t j = 0; j < k; ++j) {
        sum += weights[row * k + j];
      }
      if (sum > 0.0f) {
        const float inv = 1.0f / sum;
        for (int64_t j = 0; j < k; ++j) {
          weights[row * k + j] *= inv;
        }
      }
    }
    __syncthreads();
  }
}

// Warp-per-row fast path for small expert counts (<= 256) and k <= 8: keeps the
// row in registers, uses shuffle reductions and avoids shared-memory barriers.
template <typename scalar_t, int kWarps>
__global__ void TopkSoftmaxWarpKernel(const scalar_t* __restrict__ logits,
                                      float* __restrict__ weights, int32_t* __restrict__ ids,
                                      int64_t rows, int64_t experts, int64_t k, bool normalize) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarps + warp;
  if (row >= rows) {
    return;
  }
  const scalar_t* lr = logits + row * experts;
  float v[8];
  float p[8];
  float local_max = -INFINITY;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int64_t e = static_cast<int64_t>(i) * 32 + lane;
    v[i] = (e < experts) ? static_cast<float>(lr[e]) : -INFINITY;
    if (v[i] > local_max) {
      local_max = v[i];
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, offset));
  }
  float local_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int64_t e = static_cast<int64_t>(i) * 32 + lane;
    const float val = (e < experts) ? v[i] : -INFINITY;
    const float pp = (val == -INFINITY) ? 0.0f : expf(val - local_max);
    p[i] = pp;
    local_sum += pp;
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset);
  }
  const float inv_total = local_sum > 0.0f ? 1.0f / local_sum : 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    p[i] *= inv_total;
  }
  for (int64_t j = 0; j < k; ++j) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int64_t e = static_cast<int64_t>(i) * 32 + lane;
      if (e >= experts) {
        continue;
      }
      const float w = p[i];
      const int ei = static_cast<int>(e);
      if (w > bv || (w == bv && ei < bi)) {
        bv = w;
        bi = ei;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, bv, offset);
      const int oi = __shfl_down_sync(0xffffffffu, bi, offset);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    const float gv = __shfl_sync(0xffffffffu, bv, 0);
    const int gi = __shfl_sync(0xffffffffu, bi, 0);
    if (lane == 0) {
      ids[row * k + j] = gi;
      weights[row * k + j] = gv;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int64_t e = static_cast<int64_t>(i) * 32 + lane;
      if (e == gi) {
        p[i] = -INFINITY;
      }
    }
  }
  if (lane == 0 && normalize) {
    float sum = 0.0f;
    for (int64_t j = 0; j < k; ++j) {
      sum += weights[row * k + j];
    }
    if (sum > 0.0f) {
      const float inv = 1.0f / sum;
      for (int64_t j = 0; j < k; ++j) {
        weights[row * k + j] *= inv;
      }
    }
  }
}

template <typename scalar_t>
void LaunchTopkSoftmaxCuda(const scalar_t* logits, float* weights, int32_t* ids, int64_t rows,
                           int64_t experts, int64_t k, bool normalize, cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    if (experts <= 256 && k <= 8) {
      constexpr int kWarps = 8;
      constexpr int kBlock = kWarps * 32;
      const unsigned int blocks = static_cast<unsigned int>(CeilDiv(rows, kWarps));
      TopkSoftmaxWarpKernel<scalar_t, kWarps><<<blocks, kBlock, 0, stream>>>(
          logits, weights, ids, rows, experts, k, normalize);
      return;
    }
    constexpr int kThreads = 256;
    constexpr int64_t kMaxBlocks = 65535;
    const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
    const size_t smem = static_cast<size_t>(experts) * sizeof(float);
    TopkSoftmaxKernel<scalar_t, kThreads>
        <<<blocks, kThreads, smem, stream>>>(logits, weights, ids, rows, experts, k, normalize);
  }
}

// ---------------------------------------------------------------------------
// shared_expert_gate
// ---------------------------------------------------------------------------
template <typename scalar_t>
void SharedExpertGateCpu(const scalar_t* x, const scalar_t* weight, const scalar_t* out,
                         scalar_t* y, int64_t rows, int64_t hidden) {
  for (int64_t r = 0; r < rows; ++r) {
    const scalar_t* xr = x + r * hidden;
    double dot = 0.0;
    for (int64_t i = 0; i < hidden; ++i) {
      dot += static_cast<double>(xr[i]) * static_cast<double>(weight[i]);
    }
    const float gate = 1.0f / (1.0f + std::exp(-static_cast<float>(dot)));
    const scalar_t* orow = out + r * hidden;
    scalar_t* yrow = y + r * hidden;
    for (int64_t i = 0; i < hidden; ++i) {
      yrow[i] = static_cast<scalar_t>(static_cast<float>(orow[i]) * gate);
    }
  }
}

template <typename scalar_t, int kThreads>
__global__ void SharedExpertGateKernel(const scalar_t* __restrict__ x,
                                       const scalar_t* __restrict__ weight,
                                       const scalar_t* __restrict__ out, scalar_t* __restrict__ y,
                                       int64_t rows, int64_t hidden, bool vectorized) {
  using Traits = RowVecTraits<scalar_t>;
  __shared__ float shared[kThreads / 32];
  const int tid = static_cast<int>(threadIdx.x);
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const scalar_t* xr = x + row * hidden;
    const scalar_t* orow = out + row * hidden;
    scalar_t* yrow = y + row * hidden;
    float dot = 0.0f;
    if (vectorized) {
      const int64_t nvec = hidden / Traits::kElems;
      const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(xr);
      const typename Traits::Raw* wv = reinterpret_cast<const typename Traits::Raw*>(weight);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float f[Traits::kElems];
        float w[Traits::kElems];
        Traits::Unpack(xv[i], f);
        Traits::Unpack(wv[i], w);
#pragma unroll
        for (int k = 0; k < Traits::kElems; ++k) {
          dot += f[k] * w[k];
        }
      }
    } else {
      for (int64_t i = tid; i < hidden; i += kThreads) {
        dot += static_cast<float>(xr[i]) * static_cast<float>(weight[i]);
      }
    }
    const float total = BlockReduceSum<kThreads>(dot, shared);
    const float gate = 1.0f / (1.0f + expf(-total));
    if (vectorized) {
      const int64_t nvec = hidden / Traits::kElems;
      const typename Traits::Raw* ov = reinterpret_cast<const typename Traits::Raw*>(orow);
      typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(yrow);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float f[Traits::kElems];
        Traits::Unpack(ov[i], f);
#pragma unroll
        for (int k = 0; k < Traits::kElems; ++k) {
          f[k] *= gate;
        }
        yv[i] = Traits::Pack(f);
      }
    } else {
      for (int64_t i = tid; i < hidden; i += kThreads) {
        yrow[i] = static_cast<scalar_t>(static_cast<float>(orow[i]) * gate);
      }
    }
  }
}

template <typename scalar_t>
void LaunchSharedExpertGateCuda(const scalar_t* x, const scalar_t* weight, const scalar_t* out,
                                scalar_t* y, int64_t rows, int64_t hidden, cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    const bool vectorized = hidden % kElems == 0 && IsAligned16(x) && IsAligned16(weight) &&
                            IsAligned16(out) && IsAligned16(y);
    const int64_t work = vectorized ? hidden / kElems : hidden;
    constexpr int64_t kMaxBlocks = 65535;
    const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
    if (work <= 32) {
      SharedExpertGateKernel<scalar_t, 32><<<blocks, 32, 0, stream>>>(x, weight, out, y, rows,
                                                                       hidden, vectorized);
    } else if (work <= 64) {
      SharedExpertGateKernel<scalar_t, 64><<<blocks, 64, 0, stream>>>(x, weight, out, y, rows,
                                                                       hidden, vectorized);
    } else if (work <= 128) {
      SharedExpertGateKernel<scalar_t, 128><<<blocks, 128, 0, stream>>>(x, weight, out, y, rows,
                                                                         hidden, vectorized);
    } else {
      SharedExpertGateKernel<scalar_t, 256><<<blocks, 256, 0, stream>>>(x, weight, out, y, rows,
                                                                         hidden, vectorized);
    }
  }
}

// ---------------------------------------------------------------------------
// moe_align_block_size
// ---------------------------------------------------------------------------
template <typename idx_t>
void MoeAlignBlockSizeCpu(const idx_t* ids, int32_t* sorted_ids, int32_t* expert_ids,
                          int32_t* num_post, int64_t num_assignments, int64_t num_experts,
                          int64_t block_size, int64_t max_padded, int64_t max_blocks) {
  if (max_padded > 0) {
    std::fill(sorted_ids, sorted_ids + max_padded, static_cast<int32_t>(num_assignments));
  }
  if (max_blocks > 0) {
    std::fill(expert_ids, expert_ids + max_blocks, static_cast<int32_t>(-1));
  }
  std::vector<int64_t> counts(static_cast<size_t>(num_experts), 0);
  for (int64_t i = 0; i < num_assignments; ++i) {
    const int64_t e = static_cast<int64_t>(ids[i]);
    TORCH_CHECK(e >= 0 && e < num_experts, "tinyops.moe_align_block_size: topk_ids[", i, "] = ", e,
                " is out of range [0, ", num_experts, ")");
    ++counts[static_cast<size_t>(e)];
  }
  std::vector<int64_t> offsets(static_cast<size_t>(num_experts), 0);
  int64_t total = 0;
  int64_t block_cursor = 0;
  for (int64_t e = 0; e < num_experts; ++e) {
    offsets[static_cast<size_t>(e)] = total;
    const int64_t count = counts[static_cast<size_t>(e)];
    const int64_t padded = CeilDiv(count, block_size) * block_size;
    const int64_t nb = padded / block_size;
    for (int64_t b = 0; b < nb; ++b) {
      expert_ids[block_cursor + b] = static_cast<int32_t>(e);
    }
    block_cursor += nb;
    total += padded;
  }
  std::vector<int64_t> cursor = offsets;
  for (int64_t i = 0; i < num_assignments; ++i) {
    const int64_t e = static_cast<int64_t>(ids[i]);
    const int64_t pos = cursor[static_cast<size_t>(e)]++;
    sorted_ids[pos] = static_cast<int32_t>(i);
  }
  num_post[0] = static_cast<int32_t>(total);
}

__global__ void MoeAlignBlockSizeKernel(const void* __restrict__ topk_ids, bool ids64,
                                        int32_t* __restrict__ sorted_ids,
                                        int32_t* __restrict__ expert_ids,
                                        int32_t* __restrict__ num_post, int64_t num_assignments,
                                        int64_t num_experts, int64_t block_size,
                                        int64_t max_padded, int64_t max_blocks) {
  extern __shared__ int32_t s_buf[];
  int32_t* counts = s_buf;
  int32_t* offsets = s_buf + num_experts;
  int32_t* cursors = s_buf + 2 * num_experts;
  const int tid = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  for (int64_t e = tid; e < num_experts; e += nt) {
    counts[e] = 0;
  }
  for (int64_t i = tid; i < max_padded; i += nt) {
    sorted_ids[i] = static_cast<int32_t>(num_assignments);
  }
  for (int64_t i = tid; i < max_blocks; i += nt) {
    expert_ids[i] = -1;
  }
  __syncthreads();
  for (int64_t i = tid; i < num_assignments; i += nt) {
    const int32_t e = static_cast<int32_t>(ReadIndex(topk_ids, i, ids64));
    atomicAdd(&counts[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int64_t total = 0;
    int64_t block_cursor = 0;
    for (int64_t e = 0; e < num_experts; ++e) {
      const int64_t count = counts[e];
      offsets[e] = static_cast<int32_t>(total);
      cursors[e] = 0;
      const int64_t padded = ((count + block_size - 1) / block_size) * block_size;
      const int64_t nb = padded / block_size;
      for (int64_t b = 0; b < nb; ++b) {
        if (block_cursor + b < max_blocks) {
          expert_ids[block_cursor + b] = static_cast<int32_t>(e);
        }
      }
      block_cursor += nb;
      total += padded;
    }
    num_post[0] = static_cast<int32_t>(total);
  }
  __syncthreads();
  for (int64_t i = tid; i < num_assignments; i += nt) {
    const int32_t e = static_cast<int32_t>(ReadIndex(topk_ids, i, ids64));
    const int32_t pos = offsets[e] + atomicAdd(&cursors[e], 1);
    sorted_ids[pos] = static_cast<int32_t>(i);
  }
}

// ---------------------------------------------------------------------------
// moe_permute
// ---------------------------------------------------------------------------
template <typename idx_t>
void MoePermuteCpu(const uint8_t* x, const idx_t* ids, uint8_t* y, int64_t padded_rows,
                   int64_t num_assignments, int64_t topk, int64_t row_bytes) {
  for (int64_t p = 0; p < padded_rows; ++p) {
    const int64_t id = static_cast<int64_t>(ids[p]);
    uint8_t* drow = y + p * row_bytes;
    if (id >= 0 && id < num_assignments) {
      const int64_t token = id / topk;
      std::memcpy(drow, x + token * row_bytes, static_cast<size_t>(row_bytes));
    } else {
      std::memset(drow, 0, static_cast<size_t>(row_bytes));
    }
  }
}

template <typename idx_t>
__global__ void MoePermuteKernel(const uint8_t* __restrict__ x, const idx_t* __restrict__ ids,
                                 uint8_t* __restrict__ y, int64_t padded_rows,
                                 int64_t num_assignments, int64_t topk, int64_t row_bytes,
                                 bool vec_ok) {
  constexpr int kThreads = 256;
  const int tid = static_cast<int>(threadIdx.x);
  for (int64_t p = blockIdx.x; p < padded_rows; p += gridDim.x) {
    const int64_t id = static_cast<int64_t>(ids[p]);
    uint8_t* drow = y + p * row_bytes;
    if (id >= 0 && id < num_assignments) {
      const uint8_t* srow = x + (id / topk) * row_bytes;
      if (vec_ok) {
        const int64_t nvec = row_bytes / 16;
        const uint4* sv = reinterpret_cast<const uint4*>(srow);
        uint4* dv = reinterpret_cast<uint4*>(drow);
        for (int64_t i = tid; i < nvec; i += kThreads) {
          dv[i] = sv[i];
        }
      } else {
        for (int64_t i = tid; i < row_bytes; i += kThreads) {
          drow[i] = srow[i];
        }
      }
    } else {
      if (vec_ok) {
        const int64_t nvec = row_bytes / 16;
        uint4* dv = reinterpret_cast<uint4*>(drow);
        for (int64_t i = tid; i < nvec; i += kThreads) {
          dv[i] = make_uint4(0, 0, 0, 0);
        }
      } else {
        for (int64_t i = tid; i < row_bytes; i += kThreads) {
          drow[i] = 0;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// grouped_gemm
// ---------------------------------------------------------------------------
template <typename scalar_t>
void GroupedGemmCpu(const scalar_t* x, const scalar_t* w, const scalar_t* bias, scalar_t* y,
                    int64_t M, int64_t N, int64_t K, int64_t E, int64_t block_m,
                    const void* expert_ids, bool ids64, int64_t num_rows) {
  const int64_t num_blocks = CeilDiv(M, block_m);
  const int64_t limit = std::min(M, num_rows);
  for (int64_t b = 0; b < num_blocks; ++b) {
    const int64_t e = ReadIndex(expert_ids, b, ids64);
    const int64_t r0 = b * block_m;
    const int64_t r1 = std::min(M, r0 + block_m);
    if (e < 0 || e >= E || r0 >= limit) {
      std::fill(y + r0 * N, y + r1 * N, static_cast<scalar_t>(0));
      continue;
    }
    const scalar_t* w_e = w + e * N * K;
    const scalar_t* b_e = bias != nullptr ? bias + e * N : nullptr;
    for (int64_t r = r0; r < r1; ++r) {
      scalar_t* yr = y + r * N;
      if (r >= limit) {
        std::fill(yr, yr + N, static_cast<scalar_t>(0));
        continue;
      }
      const scalar_t* xr = x + r * K;
      for (int64_t n = 0; n < N; ++n) {
        const scalar_t* wn = w_e + n * K;
        double acc = 0.0;
        for (int64_t k = 0; k < K; ++k) {
          acc += static_cast<double>(xr[k]) * static_cast<double>(wn[k]);
        }
        if (b_e != nullptr) {
          acc += static_cast<double>(b_e[n]);
        }
        yr[n] = static_cast<scalar_t>(static_cast<float>(acc));
      }
    }
  }
}

__device__ __forceinline__ bool IsAligned16Dev(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

template <typename scalar_t, int BM>
__global__ void GroupedGemmTiledKernel(const scalar_t* __restrict__ x,
                                       const scalar_t* __restrict__ w,
                                       const scalar_t* __restrict__ bias,
                                       scalar_t* __restrict__ y, int64_t M, int64_t N, int64_t K,
                                       int64_t E, const void* __restrict__ expert_ids,
                                       bool ids64, const void* __restrict__ num_rows_ptr,
                                       bool nr64) {
  constexpr int BN = 64;
  constexpr int BK = 32;
  constexpr int kPad = BK + 1;
  constexpr int TM = 4;
  constexpr int TN = 4;
  constexpr int kColGroups = BN / TN;
  constexpr int kThreads = (BM / TM) * kColGroups;
  const int64_t block_id = blockIdx.x;
  const int64_t n_base = static_cast<int64_t>(blockIdx.y) * BN;
  const int64_t r_base = block_id * BM;
  const int64_t e = ReadIndex(expert_ids, block_id, ids64);
  const int64_t nr = num_rows_ptr != nullptr ? ReadIndex(num_rows_ptr, 0, nr64) : M;
  const int64_t limit = nr < M ? nr : M;
  const int tid = static_cast<int>(threadIdx.x);
  const int col_group = tid % kColGroups;
  const int row_group = tid / kColGroups;
  const int r0 = row_group * TM;
  const int c0 = col_group * TN;

  if (e < 0 || e >= E || r_base >= limit) {
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      const int64_t gr = r_base + r0 + i;
      if (gr >= M) continue;
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        const int64_t gn = n_base + c0 + j;
        if (gn < N) {
          y[gr * N + gn] = static_cast<scalar_t>(0);
        }
      }
    }
    return;
  }

  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i) {
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      acc[i][j] = 0.0f;
    }
  }
  __shared__ float sx[BM][kPad];
  __shared__ float sw[BN][kPad];
  const scalar_t* w_e = w + e * N * K;
  for (int64_t k0 = 0; k0 < K; k0 += BK) {
    for (int idx = tid; idx < BM * BK; idx += kThreads) {
      const int r = idx / BK;
      const int kk = idx % BK;
      const int64_t gr = r_base + r;
      const int64_t gk = k0 + kk;
      float v = 0.0f;
      if (gr < M && gk < K) {
        v = static_cast<float>(x[gr * K + gk]);
      }
      sx[r][kk] = v;
    }
    for (int idx = tid; idx < BN * BK; idx += kThreads) {
      const int c = idx / BK;
      const int kk = idx % BK;
      const int64_t gn = n_base + c;
      const int64_t gk = k0 + kk;
      float v = 0.0f;
      if (gn < N && gk < K) {
        v = static_cast<float>(w_e[gn * K + gk]);
      }
      sw[c][kk] = v;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float xv[TM];
      float wv[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) {
        xv[i] = sx[r0 + i][kk];
      }
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        wv[j] = sw[c0 + j][kk];
      }
#pragma unroll
      for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          acc[i][j] += xv[i] * wv[j];
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int64_t gr = r_base + r0 + i;
    if (gr >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int64_t gn = n_base + c0 + j;
      if (gn >= N) continue;
      float v = 0.0f;
      if (gr < limit) {
        v = acc[i][j];
        if (bias != nullptr) {
          v += static_cast<float>(bias[e * N + gn]);
        }
      }
      y[gr * N + gn] = static_cast<scalar_t>(v);
    }
  }
}

// Wide fp32 SIMT kernel for block_m == 64: BN = 128 (256 threads) or 256
// (512 threads), 4 x 8 register tile per thread. Each thread owns columns
// interleaved by kColGroups (instead of a contiguous strip) so the padded
// shared-memory reads stay bank-conflict free. K tiles are prefetched into
// float4 registers and overlapped with the current tile's FMA loop.
template <int kBNW, int kThreadsW>
__global__ void GroupedGemmF32WideKernel(const float* __restrict__ x,
                                         const float* __restrict__ w,
                                         const float* __restrict__ bias, float* __restrict__ y,
                                         int64_t M, int64_t N, int64_t K, int64_t E,
                                         const void* __restrict__ expert_ids, bool ids64,
                                         const void* __restrict__ num_rows_ptr, bool nr64) {
  constexpr int kBM = 64;
  constexpr int kBK = 32;
  constexpr int kPad = kBK + 1;
  constexpr int kTM = 4;
  constexpr int kTN = 8;
  constexpr int kColGroups = kBNW / kTN;
  constexpr int kRowGroups = kThreadsW / kColGroups;
  static_assert(kRowGroups * kTM == kBM, "invalid row tile split");
  constexpr int kAChunks = kBM * (kBK / 4);
  constexpr int kBChunks = kBNW * (kBK / 4);
  constexpr int kAIters = (kAChunks + kThreadsW - 1) / kThreadsW;
  constexpr int kBIter = (kBChunks + kThreadsW - 1) / kThreadsW;
  constexpr int kAGeneric = (kBM * kBK + kThreadsW - 1) / kThreadsW;
  constexpr int kBGeneric = (kBNW * kBK + kThreadsW - 1) / kThreadsW;

  __shared__ float sx[kBM * kPad];
  __shared__ float sw[kBNW * kPad];

  const int tid = static_cast<int>(threadIdx.x);
  const int col_group = tid % kColGroups;
  const int row_group = tid / kColGroups;

  const int64_t block_id = static_cast<int64_t>(blockIdx.x);
  const int64_t n0 = static_cast<int64_t>(blockIdx.y) * kBNW;
  const int64_t m0 = block_id * kBM;
  const int64_t e = ReadIndex(expert_ids, block_id, ids64);
  const int64_t nr = num_rows_ptr != nullptr ? ReadIndex(num_rows_ptr, 0, nr64) : M;
  const int64_t limit = nr < M ? nr : M;

  const int r0 = row_group * kTM;
  if (e < 0 || e >= E || m0 >= limit) {
#pragma unroll
    for (int i = 0; i < kTM; ++i) {
      const int64_t gr = m0 + r0 + i;
      if (gr >= M) continue;
#pragma unroll
      for (int j = 0; j < kTN; ++j) {
        const int64_t gn = n0 + col_group + j * kColGroups;
        if (gn < N) {
          y[gr * N + gn] = 0.0f;
        }
      }
    }
    return;
  }

  const float* w_e = w + e * N * K;
  float acc[kTM][kTN];
#pragma unroll
  for (int i = 0; i < kTM; ++i) {
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      acc[i][j] = 0.0f;
    }
  }

  auto compute_tile = [&]() {
#pragma unroll
    for (int kk = 0; kk < kBK; ++kk) {
      float xv[kTM];
      float wv[kTN];
#pragma unroll
      for (int i = 0; i < kTM; ++i) {
        xv[i] = sx[(r0 + i) * kPad + kk];
      }
#pragma unroll
      for (int j = 0; j < kTN; ++j) {
        wv[j] = sw[(col_group + j * kColGroups) * kPad + kk];
      }
#pragma unroll
      for (int i = 0; i < kTM; ++i) {
#pragma unroll
        for (int j = 0; j < kTN; ++j) {
          acc[i][j] += xv[i] * wv[j];
        }
      }
    }
  };

  const bool fast = K > 0 && (K % kBK) == 0 && IsAligned16Dev(x) && IsAligned16Dev(w);
  if (fast) {
    float4 ra[kAIters];
    float4 rb[kBIter];
    auto load_tile = [&](int64_t k0) {
#pragma unroll
      for (int it = 0; it < kAIters; ++it) {
        const int idx = tid + it * kThreadsW;
        if (idx < kAChunks) {
          const int r = idx >> 3;
          const int cq = idx & 7;
          const int64_t gr = m0 + r;
          ra[it] = gr < limit ? *reinterpret_cast<const float4*>(x + gr * K + k0 + cq * 4)
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
#pragma unroll
      for (int it = 0; it < kBIter; ++it) {
        const int idx = tid + it * kThreadsW;
        if (idx < kBChunks) {
          const int c = idx >> 3;
          const int cq = idx & 7;
          const int64_t gn = n0 + c;
          rb[it] = gn < N ? *reinterpret_cast<const float4*>(w_e + gn * K + k0 + cq * 4)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
    };
    auto store_tile = [&]() {
#pragma unroll
      for (int it = 0; it < kAIters; ++it) {
        const int idx = tid + it * kThreadsW;
        if (idx < kAChunks) {
          const int r = idx >> 3;
          const int cq = idx & 7;
          float* dst = &sx[r * kPad + cq * 4];
          dst[0] = ra[it].x;
          dst[1] = ra[it].y;
          dst[2] = ra[it].z;
          dst[3] = ra[it].w;
        }
      }
#pragma unroll
      for (int it = 0; it < kBIter; ++it) {
        const int idx = tid + it * kThreadsW;
        if (idx < kBChunks) {
          const int c = idx >> 3;
          const int cq = idx & 7;
          float* dst = &sw[c * kPad + cq * 4];
          dst[0] = rb[it].x;
          dst[1] = rb[it].y;
          dst[2] = rb[it].z;
          dst[3] = rb[it].w;
        }
      }
    };
    load_tile(0);
    for (int64_t k0 = 0; k0 < K; k0 += kBK) {
      store_tile();
      __syncthreads();
      if (k0 + kBK < K) {
        load_tile(k0 + kBK);
      }
      compute_tile();
      __syncthreads();
    }
  } else {
    for (int64_t k0 = 0; k0 < K; k0 += kBK) {
#pragma unroll
      for (int it = 0; it < kAGeneric; ++it) {
        const int idx = tid + it * kThreadsW;
        if (idx < kBM * kBK) {
          const int r = idx / kBK;
          const int kk = idx % kBK;
          const int64_t gr = m0 + r;
          const int64_t gk = k0 + kk;
          sx[r * kPad + kk] = (gr < limit && gk < K) ? x[gr * K + gk] : 0.0f;
        }
      }
#pragma unroll
      for (int it = 0; it < kBGeneric; ++it) {
        const int idx = tid + it * kThreadsW;
        if (idx < kBNW * kBK) {
          const int c = idx / kBK;
          const int kk = idx % kBK;
          const int64_t gn = n0 + c;
          const int64_t gk = k0 + kk;
          sw[c * kPad + kk] = (gn < N && gk < K) ? w_e[gn * K + gk] : 0.0f;
        }
      }
      __syncthreads();
      compute_tile();
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < kTM; ++i) {
    const int64_t gr = m0 + r0 + i;
    if (gr >= M) continue;
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      const int64_t gn = n0 + col_group + j * kColGroups;
      if (gn >= N) continue;
      float v = 0.0f;
      if (gr < limit) {
        v = acc[i][j];
        if (bias != nullptr) {
          v += bias[e * N + gn];
        }
      }
      y[gr * N + gn] = v;
    }
  }
}

template <typename scalar_t>
__global__ void GroupedGemmRowKernel(const scalar_t* __restrict__ x,
                                     const scalar_t* __restrict__ w,
                                     const scalar_t* __restrict__ bias,
                                     scalar_t* __restrict__ y, int64_t M, int64_t N, int64_t K,
                                     int64_t E, int64_t block_m,
                                     const void* __restrict__ expert_ids, bool ids64,
                                     const void* __restrict__ num_rows_ptr, bool nr64) {
  const int64_t r = blockIdx.x;
  const int64_t n = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  if (n >= N) return;
  const int64_t nr =
      num_rows_ptr != nullptr ? ReadIndex(num_rows_ptr, 0, nr64) : M;
  const int64_t limit = nr < M ? nr : M;
  const int64_t b = r / block_m;
  const int64_t e = ReadIndex(expert_ids, b, ids64);
  if (e < 0 || e >= E || r >= limit) {
    y[r * N + n] = static_cast<scalar_t>(0);
    return;
  }
  const scalar_t* xr = x + r * K;
  const scalar_t* wn = w + (e * N + n) * K;
  float acc = 0.0f;
  for (int64_t k = 0; k < K; ++k) {
    acc += static_cast<float>(xr[k]) * static_cast<float>(wn[k]);
  }
  if (bias != nullptr) {
    acc += static_cast<float>(bias[e * N + n]);
  }
  y[r * N + n] = static_cast<scalar_t>(acc);
}

// Wide Tensor Core path for float16 / bfloat16 with block_m == 64: BN = 128
// with 8 warps (4 along M, 2 along N), halving the number of times each x row
// block is re-read across N tiles. K tiles are loaded into registers ahead of
// the MMA so global loads overlap compute; vectorized 16-byte loads are used
// when K is a multiple of 32 and the tensors are 16-byte aligned.
template <typename T, int kBNW, int kThreadsW>
__global__ void GroupedGemmTcWideKernel(const T* __restrict__ x, const T* __restrict__ w,
                                        const T* __restrict__ bias, T* __restrict__ y, int64_t M,
                                        int64_t N, int64_t K, int64_t E,
                                        const void* __restrict__ expert_ids, bool ids64,
                                        const void* __restrict__ num_rows_ptr, bool nr64) {
  constexpr int kBM = 64;
  constexpr int kBK = 32;
  constexpr int kWords = kBK / 2;
  constexpr int kStride = 20;
  constexpr int kWarps = kThreadsW / 32;
  constexpr int kWarpsM = kBM / 16;
  constexpr int kWarpsN = kWarps / kWarpsM;
  constexpr int kNTiles = kBNW / kWarpsN / 8;
  static_assert(kNTiles >= 1 && kNTiles * kWarpsN * 8 == kBNW, "invalid BN tile split");
  constexpr int kAChunks = kBM * 4;
  constexpr int kAIters = (kAChunks + kThreadsW - 1) / kThreadsW;
  constexpr int kBChunks = kBNW * 4;
  constexpr int kBIter = (kBChunks + kThreadsW - 1) / kThreadsW;
  constexpr int kAWords = kBM * kWords;
  constexpr int kAGeneric = (kAWords + kThreadsW - 1) / kThreadsW;
  constexpr int kBWords = kBNW * kWords;
  constexpr int kBGeneric = (kBWords + kThreadsW - 1) / kThreadsW;
  constexpr int kBiasCode = std::is_same_v<T, at::Half> ? 1 : 2;

  __shared__ __align__(16) uint32_t sA[kBM * kStride];
  __shared__ __align__(16) uint32_t sB[kBNW * kStride];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  const int64_t block = static_cast<int64_t>(blockIdx.x);
  const int64_t n0 = static_cast<int64_t>(blockIdx.y) * kBNW;
  const int64_t m0 = block * kBM;
  const int64_t nr = num_rows_ptr != nullptr ? ReadIndex(num_rows_ptr, 0, nr64) : M;
  const int64_t limit = nr < M ? nr : M;
  const int64_t e = ReadIndex(expert_ids, block, ids64);

  if (e < 0 || e >= E || m0 >= limit) {
    const int64_t rows = (M - m0 < kBM) ? (M - m0) : kBM;
    if (rows > 0) {
      for (int64_t idx = tid; idx < rows * N; idx += kThreadsW) {
        y[(m0 + idx / N) * N + (idx % N)] = static_cast<T>(0);
      }
    }
    return;
  }

  const T* w_e = w + e * N * K;
  const int row_a = warp_m * 16 + (lane & 15);
  const int col_a = (lane >> 4) * 4;
  const int row_b = warp_n * kNTiles * 8 + (lane & 7);
  const int col_b = (lane & 8) ? 4 : 0;

  float acc[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[nt][i] = 0.0f;
    }
  }

  auto mma_tile = [&]() {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      LdMatrixX4(a, &sA[row_a * kStride + ks * 8 + col_a]);
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        uint32_t b[2];
        LdMatrixX2(b, &sB[(row_b + nt * 8) * kStride + ks * 8 + col_b]);
        MmaF16<T>::Run(acc[nt], a, b);
      }
    }
  };

  const bool fast = K > 0 && (K % kBK) == 0 && IsAligned16Dev(x) && IsAligned16Dev(w);
  if (fast) {
    uint4 ra[kAIters];
    uint4 rb[kBIter];
    auto load_tile = [&](int64_t k0) {
#pragma unroll
      for (int it = 0; it < kAIters; ++it) {
        const int idx = tid + it * kThreadsW;
        if (idx < kAChunks) {
          const int r = idx >> 2;
          const int cq = idx & 3;
          const int64_t gr = m0 + r;
          ra[it] = gr < limit ? *reinterpret_cast<const uint4*>(x + gr * K + k0 + cq * 8)
                              : make_uint4(0u, 0u, 0u, 0u);
        }
      }
#pragma unroll
      for (int it = 0; it < kBIter; ++it) {
        const int idx = tid + it * kThreadsW;
        if (idx < kBChunks) {
          const int c = idx >> 2;
          const int cq = idx & 3;
          const int64_t gn = n0 + c;
          rb[it] = gn < N ? *reinterpret_cast<const uint4*>(w_e + gn * K + k0 + cq * 8)
                          : make_uint4(0u, 0u, 0u, 0u);
        }
      }
    };
    auto store_tile = [&]() {
#pragma unroll
      for (int it = 0; it < kAIters; ++it) {
        const int idx = tid + it * kThreadsW;
        if (idx < kAChunks) {
          const int r = idx >> 2;
          const int cq = idx & 3;
          uint32_t* dst = &sA[r * kStride + cq * 4];
          dst[0] = ra[it].x;
          dst[1] = ra[it].y;
          dst[2] = ra[it].z;
          dst[3] = ra[it].w;
        }
      }
#pragma unroll
      for (int it = 0; it < kBIter; ++it) {
        const int idx = tid + it * kThreadsW;
        if (idx < kBChunks) {
          const int c = idx >> 2;
          const int cq = idx & 3;
          uint32_t* dst = &sB[c * kStride + cq * 4];
          dst[0] = rb[it].x;
          dst[1] = rb[it].y;
          dst[2] = rb[it].z;
          dst[3] = rb[it].w;
        }
      }
    };
    load_tile(0);
    for (int64_t k0 = 0; k0 < K; k0 += kBK) {
      store_tile();
      __syncthreads();
      if (k0 + kBK < K) {
        load_tile(k0 + kBK);
      }
      mma_tile();
      __syncthreads();
    }
  } else {
    const bool k_even = (K & 1) == 0;
    for (int64_t k0 = 0; k0 < K; k0 += kBK) {
#pragma unroll
      for (int it = 0; it < kAGeneric; ++it) {
        const int idx = tid + it * kThreadsW;
        if (idx < kAWords) {
          const int r = idx >> 4;
          const int cw = idx & 15;
          const int64_t gr = m0 + r;
          const int64_t gk = k0 + cw * 2;
          uint32_t word = 0u;
          if (gr < limit && gk < K) {
            if (k_even) {
              word = *reinterpret_cast<const uint32_t*>(x + gr * K + gk);
            } else {
              word = LoadPairU16<T>(x + gr * K + gk, K - gk);
            }
          }
          sA[r * kStride + cw] = word;
        }
      }
#pragma unroll
      for (int it = 0; it < kBGeneric; ++it) {
        const int idx = tid + it * kThreadsW;
        if (idx < kBWords) {
          const int c = idx >> 4;
          const int cw = idx & 15;
          const int64_t gn = n0 + c;
          const int64_t gk = k0 + cw * 2;
          uint32_t word = 0u;
          if (gn < N && gk < K) {
            if (k_even) {
              word = *reinterpret_cast<const uint32_t*>(w_e + gn * K + gk);
            } else {
              word = LoadPairU16<T>(w_e + gn * K + gk, K - gk);
            }
          }
          sB[c * kStride + cw] = word;
        }
      }
      __syncthreads();
      mma_tile();
      __syncthreads();
    }
  }

  const int64_t row_base = m0 + warp_m * 16;
  const int64_t col_base = n0 + warp_n * kNTiles * 8;
  const int64_t r0 = row_base + group_id;
  const int64_t r1 = r0 + 8;

  auto store_row = [&](int64_t gr, int64_t col, float v0, float v1, bool has1) {
    if (gr >= M) {
      return;
    }
    T* p = y + gr * N + col;
    if (has1 && (reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
      StoreOut2<T>(p, v0, v1);
    } else {
      p[0] = static_cast<T>(v0);
      if (has1) {
        p[1] = static_cast<T>(v1);
      }
    }
  };

#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int64_t col = col_base + nt * 8 + tid_in_group * 2;
    if (col >= N) {
      continue;
    }
    const bool has1 = col + 1 < N;
    float b0 = 0.0f;
    float b1 = 0.0f;
    if (bias != nullptr) {
      b0 = LoadBias1(bias, e * N + col, kBiasCode);
      if (has1) {
        b1 = LoadBias1(bias, e * N + col + 1, kBiasCode);
      }
    }
    if (r0 < limit) {
      store_row(r0, col, acc[nt][0] + b0, acc[nt][1] + b1, has1);
    } else {
      store_row(r0, col, 0.0f, 0.0f, has1);
    }
    if (r1 < limit) {
      store_row(r1, col, acc[nt][2] + b0, acc[nt][3] + b1, has1);
    } else {
      store_row(r1, col, 0.0f, 0.0f, has1);
    }
  }
}

// Tensor Core path for float16 / bfloat16: mma.sync.m16n8k16 with fp32
// accumulation. Rows are grouped in blocks of BM (16/32/64) aligned to expert
// boundaries, matching the SIMT tiled kernel's layout; each warp computes a
// 16 x (kNTiles * 8) output tile from padded shared-memory K tiles.
template <typename T, int BM>
__global__ void GroupedGemmTcKernel(const T* __restrict__ x, const T* __restrict__ w,
                                    const T* __restrict__ bias, T* __restrict__ y, int64_t M,
                                    int64_t N, int64_t K, int64_t E,
                                    const void* __restrict__ expert_ids, bool ids64,
                                    const void* __restrict__ num_rows_ptr, bool nr64) {
  constexpr int kBN = 64;
  constexpr int kBK = 32;
  constexpr int kWords = kBK / 2;
  constexpr int kStride = 20;
  constexpr int kThreads = 128;
  constexpr int kWarpsM = BM / 16;
  constexpr int kWarpsN = 4 / kWarpsM;
  constexpr int kNTiles = kBN / kWarpsN / 8;
  constexpr int kAIter = (BM * kWords) / kThreads;
  constexpr int kBIter = (kBN * kWords) / kThreads;
  constexpr int kBiasCode = std::is_same_v<T, at::Half> ? 1 : 2;

  __shared__ __align__(16) uint32_t sA[BM * kStride];
  __shared__ __align__(16) uint32_t sB[kBN * kStride];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  const int64_t block = static_cast<int64_t>(blockIdx.x);
  const int64_t n0 = static_cast<int64_t>(blockIdx.y) * kBN;
  const int64_t m0 = block * BM;
  const int64_t nr = num_rows_ptr != nullptr ? ReadIndex(num_rows_ptr, 0, nr64) : M;
  const int64_t limit = nr < M ? nr : M;
  const int64_t e = ReadIndex(expert_ids, block, ids64);

  if (e < 0 || e >= E || m0 >= limit) {
    const int64_t rows = (M - m0 < BM) ? (M - m0) : BM;
    if (rows > 0) {
      for (int64_t idx = tid; idx < rows * N; idx += kThreads) {
        y[(m0 + idx / N) * N + (idx % N)] = static_cast<T>(0);
      }
    }
    return;
  }

  const T* w_e = w + e * N * K;
  const bool k_even = (K & 1) == 0;
  const int row_a = warp_m * 16 + (lane & 15);
  const int col_a = (lane >> 4) * 4;
  const int row_b = warp_n * kNTiles * 8 + (lane & 7);
  const int col_b = (lane & 8) ? 4 : 0;

  float acc[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[nt][i] = 0.0f;
    }
  }

  for (int64_t k0 = 0; k0 < K; k0 += kBK) {
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx / kWords;
      const int cw = idx % kWords;
      const int64_t gr = m0 + r;
      const int64_t gk = k0 + cw * 2;
      uint32_t word = 0u;
      if (gr < limit && gk < K) {
        if (k_even) {
          word = *reinterpret_cast<const uint32_t*>(x + gr * K + gk);
        } else {
          word = LoadPairU16<T>(x + gr * K + gk, K - gk);
        }
      }
      sA[r * kStride + cw] = word;
    }
#pragma unroll
    for (int it = 0; it < kBIter; ++it) {
      const int idx = tid + it * kThreads;
      const int c = idx / kWords;
      const int cw = idx % kWords;
      const int64_t gn = n0 + c;
      const int64_t gk = k0 + cw * 2;
      uint32_t word = 0u;
      if (gn < N && gk < K) {
        if (k_even) {
          word = *reinterpret_cast<const uint32_t*>(w_e + gn * K + gk);
        } else {
          word = LoadPairU16<T>(w_e + gn * K + gk, K - gk);
        }
      }
      sB[c * kStride + cw] = word;
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      LdMatrixX4(a, &sA[row_a * kStride + ks * 8 + col_a]);
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        uint32_t b[2];
        LdMatrixX2(b, &sB[(row_b + nt * 8) * kStride + ks * 8 + col_b]);
        MmaF16<T>::Run(acc[nt], a, b);
      }
    }
    __syncthreads();
  }

  const int64_t row_base = m0 + warp_m * 16;
  const int64_t col_base = n0 + warp_n * kNTiles * 8;
  const int64_t r0 = row_base + group_id;
  const int64_t r1 = r0 + 8;

  auto store_row = [&](int64_t gr, int64_t col, float v0, float v1, bool has1) {
    if (gr >= M) {
      return;
    }
    T* p = y + gr * N + col;
    if (has1 && (reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
      StoreOut2<T>(p, v0, v1);
    } else {
      p[0] = static_cast<T>(v0);
      if (has1) {
        p[1] = static_cast<T>(v1);
      }
    }
  };

#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int64_t col = col_base + nt * 8 + tid_in_group * 2;
    if (col >= N) {
      continue;
    }
    const bool has1 = col + 1 < N;
    float b0 = 0.0f;
    float b1 = 0.0f;
    if (bias != nullptr) {
      b0 = LoadBias1(bias, e * N + col, kBiasCode);
      if (has1) {
        b1 = LoadBias1(bias, e * N + col + 1, kBiasCode);
      }
    }
    if (r0 < limit) {
      store_row(r0, col, acc[nt][0] + b0, acc[nt][1] + b1, has1);
    } else {
      store_row(r0, col, 0.0f, 0.0f, has1);
    }
    if (r1 < limit) {
      store_row(r1, col, acc[nt][2] + b0, acc[nt][3] + b1, has1);
    } else {
      store_row(r1, col, 0.0f, 0.0f, has1);
    }
  }
}

template <typename scalar_t>
void LaunchGroupedGemmCuda(const scalar_t* x, const scalar_t* w, const scalar_t* bias, scalar_t* y,
                           int64_t M, int64_t N, int64_t K, int64_t E, int64_t block_m,
                           const void* expert_ids, bool ids64, const void* num_rows_ptr,
                           bool nr64, cudaStream_t stream) {
  const int64_t num_blocks = CeilDiv(M, block_m);
  if constexpr (std::is_same_v<scalar_t, at::Half> || std::is_same_v<scalar_t, at::BFloat16>) {
    if ((block_m == 16 || block_m == 32 || block_m == 64) && CeilDiv(N, 64) <= 65535) {
      const dim3 grid(static_cast<unsigned int>(num_blocks),
                      static_cast<unsigned int>(CeilDiv(N, 64)));
      if (block_m == 16) {
        GroupedGemmTcKernel<scalar_t, 16><<<grid, 128, 0, stream>>>(
            x, w, bias, y, M, N, K, E, expert_ids, ids64, num_rows_ptr, nr64);
      } else if (block_m == 32) {
        GroupedGemmTcKernel<scalar_t, 32><<<grid, 128, 0, stream>>>(
            x, w, bias, y, M, N, K, E, expert_ids, ids64, num_rows_ptr, nr64);
      } else {
        const int64_t tiles256 = CeilDiv(N, 256);
        if (tiles256 <= 65535 && num_blocks * tiles256 >= 64) {
          const dim3 wide_grid(static_cast<unsigned int>(num_blocks),
                               static_cast<unsigned int>(tiles256));
          GroupedGemmTcWideKernel<scalar_t, 256, 512><<<wide_grid, 512, 0, stream>>>(
              x, w, bias, y, M, N, K, E, expert_ids, ids64, num_rows_ptr, nr64);
        } else {
          const dim3 wide_grid(static_cast<unsigned int>(num_blocks),
                               static_cast<unsigned int>(CeilDiv(N, 128)));
          GroupedGemmTcWideKernel<scalar_t, 128, 256><<<wide_grid, 256, 0, stream>>>(
              x, w, bias, y, M, N, K, E, expert_ids, ids64, num_rows_ptr, nr64);
        }
      }
      return;
    }
  }
  if (block_m == 8 || block_m == 16 || block_m == 32 || block_m == 64) {
    const dim3 grid(static_cast<unsigned int>(num_blocks),
                    static_cast<unsigned int>(CeilDiv(N, 64)));
    if (block_m == 8) {
      GroupedGemmTiledKernel<scalar_t, 8><<<grid, 32, 0, stream>>>(
          x, w, bias, y, M, N, K, E, expert_ids, ids64, num_rows_ptr, nr64);
    } else if (block_m == 16) {
      GroupedGemmTiledKernel<scalar_t, 16><<<grid, 64, 0, stream>>>(
          x, w, bias, y, M, N, K, E, expert_ids, ids64, num_rows_ptr, nr64);
    } else if (block_m == 32) {
      GroupedGemmTiledKernel<scalar_t, 32><<<grid, 128, 0, stream>>>(
          x, w, bias, y, M, N, K, E, expert_ids, ids64, num_rows_ptr, nr64);
    } else {
      if constexpr (std::is_same_v<scalar_t, float>) {
        const int64_t tiles128 = CeilDiv(N, 128);
        if (tiles128 <= 65535) {
          const dim3 wide_grid(static_cast<unsigned int>(num_blocks),
                               static_cast<unsigned int>(tiles128));
          GroupedGemmF32WideKernel<128, 256><<<wide_grid, 256, 0, stream>>>(
              x, w, bias, y, M, N, K, E, expert_ids, ids64, num_rows_ptr, nr64);
          return;
        }
      }
      GroupedGemmTiledKernel<scalar_t, 64><<<grid, 256, 0, stream>>>(
          x, w, bias, y, M, N, K, E, expert_ids, ids64, num_rows_ptr, nr64);
    }
    return;
  }
  const dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>(CeilDiv(N, 256)));
  GroupedGemmRowKernel<scalar_t><<<grid, 256, 0, stream>>>(
      x, w, bias, y, M, N, K, E, block_m, expert_ids, ids64, num_rows_ptr, nr64);
}

// ---------------------------------------------------------------------------
// moe_sum_reduce
// ---------------------------------------------------------------------------
template <typename scalar_t, typename idx_t>
void MoeSumReduceCpu(const scalar_t* x, const float* weights, const idx_t* sorted_ids,
                     scalar_t* y, int64_t padded_rows, int64_t H, int64_t topk,
                     int64_t num_tokens) {
  const int64_t num_assignments = num_tokens * topk;
  std::vector<float> acc(static_cast<size_t>(num_tokens * H), 0.0f);
  for (int64_t p = 0; p < padded_rows; ++p) {
    const int64_t id = static_cast<int64_t>(sorted_ids[p]);
    if (id < 0 || id >= num_assignments) continue;
    const int64_t token = id / topk;
    const int64_t slot = id % topk;
    const float w = weights[token * topk + slot];
    const scalar_t* xrow = x + p * H;
    float* arow = acc.data() + token * H;
    for (int64_t h = 0; h < H; ++h) {
      arow[h] += w * static_cast<float>(xrow[h]);
    }
  }
  const int64_t total = num_tokens * H;
  for (int64_t i = 0; i < total; ++i) {
    y[i] = static_cast<scalar_t>(acc[static_cast<size_t>(i)]);
  }
}

template <typename scalar_t, typename idx_t>
__global__ void MoeSumReduceScatterKernel(const scalar_t* __restrict__ x,
                                          const float* __restrict__ weights,
                                          const idx_t* __restrict__ sorted_ids,
                                          float* __restrict__ acc, int64_t padded_rows, int64_t H,
                                          int64_t topk, int64_t num_tokens) {
  constexpr int kThreads = 256;
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t num_assignments = num_tokens * topk;
  for (int64_t p = blockIdx.x; p < padded_rows; p += gridDim.x) {
    const int64_t id = static_cast<int64_t>(sorted_ids[p]);
    if (id < 0 || id >= num_assignments) continue;
    const int64_t token = id / topk;
    const int64_t slot = id % topk;
    const float w = weights[token * topk + slot];
    const scalar_t* xrow = x + p * H;
    float* arow = acc + token * H;
    for (int64_t h = tid; h < H; h += kThreads) {
      atomicAdd(&arow[h], w * static_cast<float>(xrow[h]));
    }
  }
}

// Deterministic gather variant: count valid assignments per token, store the
// padded row indices into a compact list (counting sort), then each block
// reduces its token's rows in fp32 registers and writes the output once. No
// global atomics over the hidden dimension and no fp32 staging buffer.
template <typename idx_t>
__global__ void MoeSumReduceSetupKernel(const idx_t* __restrict__ sorted_ids,
                                        int32_t* __restrict__ counts,
                                        int32_t* __restrict__ offsets,
                                        int32_t* __restrict__ cursor, int64_t num_tokens,
                                        int64_t padded_rows, int64_t topk,
                                        int64_t num_assignments) {
  constexpr int kThreads = 256;
  constexpr int kSharedCap = 4096;
  constexpr int kWarps = kThreads / 32;
  __shared__ int32_t s_counts[kSharedCap];
  __shared__ int32_t warp_s[kWarps];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const bool use_shared = num_tokens <= kSharedCap;
  int32_t* cnt = use_shared ? s_counts : counts;
  for (int64_t i = tid; i < num_tokens; i += kThreads) {
    cnt[i] = 0;
  }
  __syncthreads();
  for (int64_t p = tid; p < padded_rows; p += kThreads) {
    const int64_t id = static_cast<int64_t>(sorted_ids[p]);
    if (id < 0 || id >= num_assignments) {
      continue;
    }
    atomicAdd(&cnt[id / topk], 1);
  }
  __syncthreads();
  int32_t running = 0;
  for (int64_t base = 0; base < num_tokens; base += kThreads) {
    const int64_t idx = base + tid;
    const int32_t v = (idx < num_tokens) ? cnt[idx] : 0;
    int32_t incl = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int32_t up = __shfl_up_sync(0xffffffffu, incl, off);
      if (lane >= off) {
        incl += up;
      }
    }
    if (lane == 31) {
      warp_s[warp] = incl;
    }
    __syncthreads();
    int32_t warp_base = 0;
    int32_t chunk_total = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const int32_t t = warp_s[w];
      if (w < warp) {
        warp_base += t;
      }
      chunk_total += t;
    }
    const int32_t excl = running + warp_base + incl - v;
    if (idx < num_tokens) {
      offsets[idx] = excl;
      cursor[idx] = excl;
    }
    running += chunk_total;
    __syncthreads();
  }
  if (tid == 0) {
    offsets[num_tokens] = running;
  }
}

template <typename idx_t>
__global__ void MoeSumReduceScatterListKernel(const idx_t* __restrict__ sorted_ids,
                                              const float* __restrict__ weights,
                                              int32_t* __restrict__ cursor,
                                              int32_t* __restrict__ row_list,
                                              float* __restrict__ w_list, int64_t padded_rows,
                                              int64_t topk, int64_t num_assignments) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; p < padded_rows;
       p += stride) {
    const int64_t id = static_cast<int64_t>(sorted_ids[p]);
    if (id < 0 || id >= num_assignments) {
      continue;
    }
    const int64_t token = id / topk;
    const int32_t slot = atomicAdd(&cursor[token], 1);
    row_list[slot] = static_cast<int32_t>(p);
    w_list[slot] = weights[id];
  }
}

template <typename scalar_t, bool kVectorized>
__global__ void MoeSumReduceGatherKernel(const scalar_t* __restrict__ x,
                                         const int32_t* __restrict__ row_list,
                                         const float* __restrict__ w_list,
                                         const int32_t* __restrict__ offsets,
                                         scalar_t* __restrict__ y, int64_t num_tokens,
                                         int64_t H) {
  const int tid = static_cast<int>(threadIdx.x);
  const int threads = static_cast<int>(blockDim.x);
  for (int64_t token = blockIdx.x; token < num_tokens; token += gridDim.x) {
    const int32_t start = offsets[token];
    const int32_t cnt = offsets[token + 1] - start;
    if constexpr (kVectorized) {
      using Traits = RowVecTraits<scalar_t>;
      constexpr int kElems = Traits::kElems;
      const int64_t nvec = H / kElems;
      typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(y + token * H);
      for (int64_t i = tid; i < nvec; i += threads) {
        float acc[kElems];
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          acc[k] = 0.0f;
        }
        for (int32_t j = 0; j < cnt; ++j) {
          const int32_t p = row_list[start + j];
          const float w = w_list[start + j];
          float f[kElems];
          Traits::Unpack(
              reinterpret_cast<const typename Traits::Raw*>(x + static_cast<int64_t>(p) * H)[i], f);
#pragma unroll
          for (int k = 0; k < kElems; ++k) {
            acc[k] += w * f[k];
          }
        }
        yv[i] = Traits::Pack(acc);
      }
    } else {
      scalar_t* yrow = y + token * H;
      for (int64_t h = tid; h < H; h += threads) {
        float acc = 0.0f;
        for (int32_t j = 0; j < cnt; ++j) {
          const int32_t p = row_list[start + j];
          const float w = w_list[start + j];
          acc += w * static_cast<float>(x[static_cast<int64_t>(p) * H + h]);
        }
        yrow[h] = static_cast<scalar_t>(acc);
      }
    }
  }
}

template <typename scalar_t>
void LaunchMoeSumReduceGatherCuda(const scalar_t* x, const int32_t* row_list,
                                  const float* w_list, const int32_t* offsets, scalar_t* y,
                                  int64_t num_tokens, int64_t H, unsigned int blocks,
                                  cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    const bool vec = H % kElems == 0 && IsAligned16(x) && IsAligned16(y);
    if (vec) {
      MoeSumReduceGatherKernel<scalar_t, true><<<blocks, 256, 0, stream>>>(
          x, row_list, w_list, offsets, y, num_tokens, H);
    } else {
      MoeSumReduceGatherKernel<scalar_t, false><<<blocks, 256, 0, stream>>>(
          x, row_list, w_list, offsets, y, num_tokens, H);
    }
  } else {
    MoeSumReduceGatherKernel<scalar_t, false><<<blocks, 256, 0, stream>>>(
        x, row_list, w_list, offsets, y, num_tokens, H);
  }
}

// ---------------------------------------------------------------------------
// moe_topk_sum
// ---------------------------------------------------------------------------
template <typename scalar_t>
void MoeTopkSumCpu(const scalar_t* x, const float* weights, scalar_t* y, int64_t rows,
                   int64_t topk, int64_t H) {
  for (int64_t r = 0; r < rows; ++r) {
    const scalar_t* xrow = x + r * topk * H;
    const float* wrow = weights + r * topk;
    scalar_t* yrow = y + r * H;
    for (int64_t h = 0; h < H; ++h) {
      float acc = 0.0f;
      for (int64_t j = 0; j < topk; ++j) {
        acc += wrow[j] * static_cast<float>(xrow[j * H + h]);
      }
      yrow[h] = static_cast<scalar_t>(acc);
    }
  }
}

template <typename scalar_t, bool kVectorized>
__global__ void MoeTopkSumKernel(const scalar_t* __restrict__ x,
                                 const float* __restrict__ weights, scalar_t* __restrict__ y,
                                 int64_t rows, int64_t topk, int64_t H) {
  using Traits = RowVecTraits<scalar_t>;
  constexpr int kElems = Traits::kElems;
  const int tid = static_cast<int>(threadIdx.x);
  const int threads = static_cast<int>(blockDim.x);
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const scalar_t* xrow = x + row * topk * H;
    const float* wrow = weights + row * topk;
    scalar_t* yrow = y + row * H;
    if constexpr (kVectorized) {
      const int64_t nvec = H / kElems;
      typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(yrow);
      for (int64_t i = tid; i < nvec; i += threads) {
        float acc[kElems];
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          acc[k] = 0.0f;
        }
        for (int64_t j = 0; j < topk; ++j) {
          const float w = wrow[j];
          const typename Traits::Raw rv =
              reinterpret_cast<const typename Traits::Raw*>(xrow + j * H)[i];
          float f[kElems];
          Traits::Unpack(rv, f);
#pragma unroll
          for (int k = 0; k < kElems; ++k) {
            acc[k] += w * f[k];
          }
        }
        yv[i] = Traits::Pack(acc);
      }
    } else {
      for (int64_t h = tid; h < H; h += threads) {
        float acc = 0.0f;
        for (int64_t j = 0; j < topk; ++j) {
          acc += wrow[j] * static_cast<float>(xrow[j * H + h]);
        }
        yrow[h] = static_cast<scalar_t>(acc);
      }
    }
  }
}

template <typename scalar_t>
void LaunchMoeTopkSumCuda(const scalar_t* x, const float* weights, scalar_t* y, int64_t rows,
                          int64_t topk, int64_t H, unsigned int blocks, cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    const bool vec = H % kElems == 0 && IsAligned16(x) && IsAligned16(y);
    if (vec) {
      const int64_t nvec = H / kElems;
      if (nvec <= 32) {
        MoeTopkSumKernel<scalar_t, true><<<blocks, 32, 0, stream>>>(x, weights, y, rows, topk, H);
      } else if (nvec <= 64) {
        MoeTopkSumKernel<scalar_t, true><<<blocks, 64, 0, stream>>>(x, weights, y, rows, topk, H);
      } else if (nvec <= 128) {
        MoeTopkSumKernel<scalar_t, true><<<blocks, 128, 0, stream>>>(x, weights, y, rows, topk, H);
      } else {
        MoeTopkSumKernel<scalar_t, true><<<blocks, 256, 0, stream>>>(x, weights, y, rows, topk, H);
      }
    } else {
      MoeTopkSumKernel<scalar_t, false><<<blocks, 256, 0, stream>>>(x, weights, y, rows, topk, H);
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------
std::tuple<torch::Tensor, torch::Tensor> TopkSoftmax(const torch::Tensor& logits, int64_t k,
                                                     bool normalize) {
  TORCH_CHECK(logits.is_cpu() || logits.is_cuda(),
              "tinyops.topk_softmax: expected a CPU or CUDA tensor, got device ", logits.device());
  TORCH_CHECK(logits.scalar_type() == at::kFloat || logits.scalar_type() == at::kHalf ||
                  logits.scalar_type() == at::kBFloat16,
              "tinyops.topk_softmax: unsupported dtype ", logits.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(logits.is_contiguous(), "tinyops.topk_softmax: logits must be contiguous");
  TORCH_CHECK(logits.dim() >= 1, "tinyops.topk_softmax: logits must have at least 1 dimension");
  const int64_t experts = logits.size(-1);
  TORCH_CHECK(experts > 0, "tinyops.topk_softmax: expert dimension must be > 0");
  TORCH_CHECK(k >= 1, "tinyops.topk_softmax: k must be >= 1, got ", k);
  TORCH_CHECK(k <= experts, "tinyops.topk_softmax: k (", k, ") must be <= number of experts (",
              experts, ")");
  if (logits.is_cuda()) {
    TORCH_CHECK(experts <= 12272,
                "tinyops.topk_softmax: too many experts for CUDA shared memory (max 12272), got ",
                experts);
  }

  std::vector<int64_t> out_shape(logits.sizes().begin(), logits.sizes().end());
  out_shape.back() = k;
  torch::Tensor weights = torch::empty(out_shape, logits.options().dtype(at::kFloat));
  torch::Tensor ids = torch::empty(out_shape, logits.options().dtype(at::kInt));
  const int64_t rows = logits.numel() / experts;
  if (rows == 0) {
    return {weights, ids};
  }

  if (logits.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, logits.scalar_type(), "topk_softmax_cuda", [&] {
          LaunchTopkSoftmaxCuda<scalar_t>(logits.data_ptr<scalar_t>(),
                                          weights.data_ptr<float>(), ids.data_ptr<int32_t>(), rows,
                                          experts, k, normalize, stream);
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return {weights, ids};
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, logits.scalar_type(), "topk_softmax_cpu", [&] {
        TopkSoftmaxCpu<scalar_t>(logits.data_ptr<scalar_t>(), weights.data_ptr<float>(),
                                 ids.data_ptr<int32_t>(), rows, experts, k, normalize);
      });
  return {weights, ids};
}

torch::Tensor SharedExpertGate(const torch::Tensor& x, const torch::Tensor& weight,
                               const torch::Tensor& out) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.shared_expert_gate: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.shared_expert_gate: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.shared_expert_gate: x must be contiguous");
  TORCH_CHECK(out.is_contiguous(), "tinyops.shared_expert_gate: out must be contiguous");
  TORCH_CHECK(weight.is_contiguous(), "tinyops.shared_expert_gate: weight must be contiguous");
  TORCH_CHECK(x.dim() >= 1, "tinyops.shared_expert_gate: x must have at least 1 dimension");
  TORCH_CHECK(out.device() == x.device(),
              "tinyops.shared_expert_gate: out must be on the same device as x");
  TORCH_CHECK(weight.device() == x.device(),
              "tinyops.shared_expert_gate: weight must be on the same device as x");
  TORCH_CHECK(out.scalar_type() == x.scalar_type(),
              "tinyops.shared_expert_gate: out must have the same dtype as x");
  TORCH_CHECK(weight.scalar_type() == x.scalar_type(),
              "tinyops.shared_expert_gate: weight must have the same dtype as x");
  TORCH_CHECK(out.sizes().equals(x.sizes()),
              "tinyops.shared_expert_gate: out shape ", out.sizes(), " must match x shape ",
              x.sizes());
  TORCH_CHECK(weight.dim() == 1, "tinyops.shared_expert_gate: weight must be 1-D");
  const int64_t hidden = x.size(-1);
  TORCH_CHECK(hidden > 0, "tinyops.shared_expert_gate: hidden dimension must be > 0");
  TORCH_CHECK(weight.numel() == hidden,
              "tinyops.shared_expert_gate: weight size ", weight.numel(),
              " does not match hidden size ", hidden);

  torch::Tensor y = torch::empty_like(out);
  const int64_t rows = x.numel() / hidden;
  if (rows == 0) {
    return y;
  }

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "shared_expert_gate_cuda", [&] {
          LaunchSharedExpertGateCuda<scalar_t>(x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                               out.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(),
                                               rows, hidden, stream);
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, x.scalar_type(), "shared_expert_gate_cpu", [&] {
        SharedExpertGateCpu<scalar_t>(x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                      out.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), rows,
                                      hidden);
      });
  return y;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> MoeAlignBlockSize(
    const torch::Tensor& topk_ids, int64_t num_experts, int64_t block_size) {
  TORCH_CHECK(topk_ids.is_cpu() || topk_ids.is_cuda(),
              "tinyops.moe_align_block_size: expected a CPU or CUDA tensor, got device ",
              topk_ids.device());
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt || topk_ids.scalar_type() == at::kLong,
              "tinyops.moe_align_block_size: topk_ids must be int32 or int64, got ",
              topk_ids.scalar_type());
  TORCH_CHECK(topk_ids.is_contiguous(),
              "tinyops.moe_align_block_size: topk_ids must be contiguous");
  TORCH_CHECK(num_experts >= 1,
              "tinyops.moe_align_block_size: num_experts must be >= 1, got ", num_experts);
  TORCH_CHECK(block_size >= 1,
              "tinyops.moe_align_block_size: block_size must be >= 1, got ", block_size);
  const int64_t num_assignments = topk_ids.numel();
  TORCH_CHECK(num_assignments <= std::numeric_limits<int32_t>::max() - 1,
              "tinyops.moe_align_block_size: too many assignments (", num_assignments, ")");
  const int64_t max_padded = num_assignments + num_experts * (block_size - 1);
  const int64_t max_blocks = CeilDiv(max_padded, block_size);
  auto int_options = topk_ids.options().dtype(at::kInt);
  torch::Tensor sorted_ids = torch::empty({max_blocks * block_size}, int_options);
  torch::Tensor expert_ids = torch::empty({max_blocks}, int_options);
  torch::Tensor num_post = torch::empty({1}, int_options);

  if (topk_ids.is_cuda()) {
    TORCH_CHECK(num_experts <= 4095,
                "tinyops.moe_align_block_size: too many experts for CUDA shared memory (max "
                "4095), got ",
                num_experts);
    const c10::cuda::CUDAGuard device_guard(topk_ids.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool ids64 = topk_ids.scalar_type() == at::kLong;
    const size_t smem = static_cast<size_t>(num_experts) * 3 * sizeof(int32_t);
    MoeAlignBlockSizeKernel<<<1, 256, smem, stream>>>(
        topk_ids.data_ptr(), ids64, sorted_ids.data_ptr<int32_t>(),
        expert_ids.data_ptr<int32_t>(), num_post.data_ptr<int32_t>(), num_assignments,
        num_experts, block_size, max_blocks * block_size, max_blocks);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return {sorted_ids, expert_ids, num_post};
  }

  if (topk_ids.scalar_type() == at::kInt) {
    MoeAlignBlockSizeCpu<int32_t>(topk_ids.data_ptr<int32_t>(), sorted_ids.data_ptr<int32_t>(),
                                  expert_ids.data_ptr<int32_t>(), num_post.data_ptr<int32_t>(),
                                  num_assignments, num_experts, block_size,
                                  max_blocks * block_size, max_blocks);
  } else {
    MoeAlignBlockSizeCpu<int64_t>(topk_ids.data_ptr<int64_t>(), sorted_ids.data_ptr<int32_t>(),
                                  expert_ids.data_ptr<int32_t>(), num_post.data_ptr<int32_t>(),
                                  num_assignments, num_experts, block_size,
                                  max_blocks * block_size, max_blocks);
  }
  return {sorted_ids, expert_ids, num_post};
}

torch::Tensor MoePermute(const torch::Tensor& x, const torch::Tensor& sorted_token_ids,
                         int64_t topk) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.moe_permute: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.is_contiguous(), "tinyops.moe_permute: x must be contiguous");
  TORCH_CHECK(x.dim() >= 1, "tinyops.moe_permute: x must have at least 1 dimension");
  TORCH_CHECK(topk >= 1, "tinyops.moe_permute: topk must be >= 1, got ", topk);
  TORCH_CHECK(sorted_token_ids.is_contiguous(),
              "tinyops.moe_permute: sorted_token_ids must be contiguous");
  TORCH_CHECK(sorted_token_ids.dim() == 1, "tinyops.moe_permute: sorted_token_ids must be 1-D");
  TORCH_CHECK(sorted_token_ids.scalar_type() == at::kInt ||
                  sorted_token_ids.scalar_type() == at::kLong,
              "tinyops.moe_permute: sorted_token_ids must be int32 or int64, got ",
              sorted_token_ids.scalar_type());
  TORCH_CHECK(sorted_token_ids.device() == x.device(),
              "tinyops.moe_permute: sorted_token_ids must be on the same device as x");

  const int64_t num_tokens = x.size(0);
  const int64_t padded_rows = sorted_token_ids.size(0);
  const int64_t num_assignments = num_tokens * topk;
  std::vector<int64_t> out_shape;
  out_shape.reserve(static_cast<size_t>(x.dim()));
  out_shape.push_back(padded_rows);
  for (int64_t d = 1; d < x.dim(); ++d) {
    out_shape.push_back(x.size(d));
  }
  torch::Tensor y = torch::empty(out_shape, x.options());
  int64_t row_elems = 1;
  for (int64_t d = 1; d < x.dim(); ++d) {
    row_elems *= x.size(d);
  }
  const int64_t row_bytes = row_elems * x.element_size();
  if (padded_rows == 0 || row_bytes == 0) {
    return y;
  }

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    constexpr int64_t kMaxBlocks = 65535;
    const unsigned int blocks = static_cast<unsigned int>(padded_rows < kMaxBlocks ? padded_rows
                                                                                    : kMaxBlocks);
    const bool vec_ok = row_bytes % 16 == 0 && IsAligned16(x.data_ptr()) && IsAligned16(y.data_ptr());
    if (sorted_token_ids.scalar_type() == at::kInt) {
      MoePermuteKernel<int32_t><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const uint8_t*>(x.data_ptr()),
          sorted_token_ids.data_ptr<int32_t>(), reinterpret_cast<uint8_t*>(y.data_ptr()),
          padded_rows, num_assignments, topk, row_bytes, vec_ok);
    } else {
      MoePermuteKernel<int64_t><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const uint8_t*>(x.data_ptr()),
          sorted_token_ids.data_ptr<int64_t>(), reinterpret_cast<uint8_t*>(y.data_ptr()),
          padded_rows, num_assignments, topk, row_bytes, vec_ok);
    }
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  if (sorted_token_ids.scalar_type() == at::kInt) {
    MoePermuteCpu<int32_t>(reinterpret_cast<const uint8_t*>(x.data_ptr()),
                           sorted_token_ids.data_ptr<int32_t>(),
                           reinterpret_cast<uint8_t*>(y.data_ptr()), padded_rows, num_assignments,
                           topk, row_bytes);
  } else {
    MoePermuteCpu<int64_t>(reinterpret_cast<const uint8_t*>(x.data_ptr()),
                           sorted_token_ids.data_ptr<int64_t>(),
                           reinterpret_cast<uint8_t*>(y.data_ptr()), padded_rows, num_assignments,
                           topk, row_bytes);
  }
  return y;
}

torch::Tensor GroupedGemm(const torch::Tensor& x, const torch::Tensor& weight,
                          const torch::Tensor& expert_ids, int64_t block_m,
                          const std::optional<torch::Tensor>& bias,
                          const std::optional<torch::Tensor>& num_rows) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.grouped_gemm: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.grouped_gemm: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.grouped_gemm: x must be contiguous");
  TORCH_CHECK(x.dim() == 2, "tinyops.grouped_gemm: x must be 2-D (M, K)");
  TORCH_CHECK(weight.is_contiguous(), "tinyops.grouped_gemm: weight must be contiguous");
  TORCH_CHECK(weight.dim() == 3, "tinyops.grouped_gemm: weight must be 3-D (E, N, K)");
  TORCH_CHECK(weight.device() == x.device(),
              "tinyops.grouped_gemm: weight must be on the same device as x");
  TORCH_CHECK(weight.scalar_type() == x.scalar_type(),
              "tinyops.grouped_gemm: weight must have the same dtype as x");
  TORCH_CHECK(block_m >= 1, "tinyops.grouped_gemm: block_m must be >= 1, got ", block_m);
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t E = weight.size(0);
  const int64_t N = weight.size(1);
  TORCH_CHECK(E >= 1, "tinyops.grouped_gemm: weight must have at least one expert");
  TORCH_CHECK(weight.size(2) == K, "tinyops.grouped_gemm: weight K (", weight.size(2),
              ") does not match x K (", K, ")");
  const int64_t num_blocks = CeilDiv(M, block_m);
  TORCH_CHECK(expert_ids.is_contiguous(), "tinyops.grouped_gemm: expert_ids must be contiguous");
  TORCH_CHECK(expert_ids.dim() == 1, "tinyops.grouped_gemm: expert_ids must be 1-D");
  TORCH_CHECK(expert_ids.device() == x.device(),
              "tinyops.grouped_gemm: expert_ids must be on the same device as x");
  TORCH_CHECK(expert_ids.scalar_type() == at::kInt || expert_ids.scalar_type() == at::kLong,
              "tinyops.grouped_gemm: expert_ids must be int32 or int64, got ",
              expert_ids.scalar_type());
  TORCH_CHECK(expert_ids.numel() == num_blocks, "tinyops.grouped_gemm: expert_ids length (",
              expert_ids.numel(), ") must equal ceil(M / block_m) = ", num_blocks);
  if (bias.has_value()) {
    const torch::Tensor& b = *bias;
    TORCH_CHECK(b.is_contiguous(), "tinyops.grouped_gemm: bias must be contiguous");
    TORCH_CHECK(b.dim() == 2, "tinyops.grouped_gemm: bias must be 2-D (E, N)");
    TORCH_CHECK(b.device() == x.device(),
                "tinyops.grouped_gemm: bias must be on the same device as x");
    TORCH_CHECK(b.scalar_type() == x.scalar_type(),
                "tinyops.grouped_gemm: bias must have the same dtype as x");
    TORCH_CHECK(b.size(0) == E && b.size(1) == N, "tinyops.grouped_gemm: bias shape ", b.sizes(),
                " does not match (E, N) = (", E, ", ", N, ")");
  }

  int64_t cpu_num_rows = M;
  if (num_rows.has_value()) {
    const torch::Tensor& nr = *num_rows;
    TORCH_CHECK(nr.is_contiguous(), "tinyops.grouped_gemm: num_rows must be contiguous");
    TORCH_CHECK(nr.numel() == 1, "tinyops.grouped_gemm: num_rows must hold exactly one value");
    TORCH_CHECK(nr.device() == x.device(),
                "tinyops.grouped_gemm: num_rows must be on the same device as x");
    TORCH_CHECK(nr.scalar_type() == at::kInt || nr.scalar_type() == at::kLong,
                "tinyops.grouped_gemm: num_rows must be int32 or int64, got ",
                nr.scalar_type());
    if (!x.is_cuda()) {
      cpu_num_rows = nr.scalar_type() == at::kLong ? *nr.data_ptr<int64_t>()
                                                    : static_cast<int64_t>(*nr.data_ptr<int32_t>());
    }
  }

  torch::Tensor y = torch::empty({M, N}, x.options());
  if (M == 0 || N == 0) {
    return y;
  }

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool ids64 = expert_ids.scalar_type() == at::kLong;
    const bool nr64 = num_rows.has_value() && num_rows->scalar_type() == at::kLong;
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "grouped_gemm_cuda", [&] {
          if constexpr (!std::is_same_v<scalar_t, double>) {
            LaunchGroupedGemmCuda<scalar_t>(
                x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                bias.has_value() ? bias->data_ptr<scalar_t>() : nullptr, y.data_ptr<scalar_t>(), M,
                N, K, E, block_m, expert_ids.data_ptr(), ids64,
                num_rows.has_value() ? num_rows->data_ptr() : nullptr, nr64, stream);
          }
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  const bool ids64 = expert_ids.scalar_type() == at::kLong;
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, x.scalar_type(), "grouped_gemm_cpu", [&] {
        GroupedGemmCpu<scalar_t>(x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                 bias.has_value() ? bias->data_ptr<scalar_t>() : nullptr,
                                 y.data_ptr<scalar_t>(), M, N, K, E, block_m,
                                 expert_ids.data_ptr(), ids64, cpu_num_rows);
      });
  return y;
}

torch::Tensor MoeSumReduce(const torch::Tensor& x, const torch::Tensor& topk_weights,
                           const torch::Tensor& sorted_token_ids, int64_t topk,
                           int64_t num_tokens) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.moe_sum_reduce: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.moe_sum_reduce: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.moe_sum_reduce: x must be contiguous");
  TORCH_CHECK(x.dim() == 2, "tinyops.moe_sum_reduce: x must be 2-D (M, H)");
  TORCH_CHECK(topk >= 1, "tinyops.moe_sum_reduce: topk must be >= 1, got ", topk);
  TORCH_CHECK(num_tokens >= 0, "tinyops.moe_sum_reduce: num_tokens must be >= 0, got ",
              num_tokens);
  TORCH_CHECK(topk_weights.is_contiguous(), "tinyops.moe_sum_reduce: topk_weights must be contiguous");
  TORCH_CHECK(topk_weights.dim() == 2, "tinyops.moe_sum_reduce: topk_weights must be 2-D");
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat,
              "tinyops.moe_sum_reduce: topk_weights must be float32, got ",
              topk_weights.scalar_type());
  TORCH_CHECK(topk_weights.device() == x.device(),
              "tinyops.moe_sum_reduce: topk_weights must be on the same device as x");
  TORCH_CHECK(topk_weights.size(0) == num_tokens && topk_weights.size(1) == topk,
              "tinyops.moe_sum_reduce: topk_weights shape ", topk_weights.sizes(),
              " does not match (num_tokens, topk) = (", num_tokens, ", ", topk, ")");
  TORCH_CHECK(sorted_token_ids.is_contiguous(),
              "tinyops.moe_sum_reduce: sorted_token_ids must be contiguous");
  TORCH_CHECK(sorted_token_ids.dim() == 1,
              "tinyops.moe_sum_reduce: sorted_token_ids must be 1-D");
  TORCH_CHECK(sorted_token_ids.scalar_type() == at::kInt ||
                  sorted_token_ids.scalar_type() == at::kLong,
              "tinyops.moe_sum_reduce: sorted_token_ids must be int32 or int64, got ",
              sorted_token_ids.scalar_type());
  TORCH_CHECK(sorted_token_ids.device() == x.device(),
              "tinyops.moe_sum_reduce: sorted_token_ids must be on the same device as x");

  const int64_t padded_rows = x.size(0);
  const int64_t H = x.size(1);
  TORCH_CHECK(sorted_token_ids.numel() == padded_rows,
              "tinyops.moe_sum_reduce: sorted_token_ids length (", sorted_token_ids.numel(),
              ") does not match x rows (", padded_rows, ")");
  torch::Tensor y = torch::empty({num_tokens, H}, x.options());
  if (num_tokens == 0 || H == 0) {
    return y;
  }

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t num_assignments = num_tokens * topk;
    if (padded_rows <= 0x7fffffffLL && num_tokens > 8) {
      const auto int_opts = x.options().dtype(at::kInt);
      torch::Tensor meta = torch::empty({2 * num_tokens + 1}, int_opts);
      int32_t* offsets_ptr = meta.data_ptr<int32_t>();
      int32_t* cursor_ptr = offsets_ptr + (num_tokens + 1);
      torch::Tensor counts;
      int32_t* counts_ptr = nullptr;
      if (num_tokens > 4096) {
        counts = torch::empty({num_tokens}, int_opts);
        counts_ptr = counts.data_ptr<int32_t>();
      }
      torch::Tensor row_list = torch::empty({padded_rows}, int_opts);
      torch::Tensor w_list = torch::empty({padded_rows}, x.options().dtype(at::kFloat));
      if (sorted_token_ids.scalar_type() == at::kInt) {
        MoeSumReduceSetupKernel<int32_t><<<1, 256, 0, stream>>>(
            sorted_token_ids.data_ptr<int32_t>(), counts_ptr, offsets_ptr, cursor_ptr, num_tokens,
            padded_rows, topk, num_assignments);
      } else {
        MoeSumReduceSetupKernel<int64_t><<<1, 256, 0, stream>>>(
            sorted_token_ids.data_ptr<int64_t>(), counts_ptr, offsets_ptr, cursor_ptr, num_tokens,
            padded_rows, topk, num_assignments);
      }
      if (padded_rows > 0) {
        const unsigned int pblocks = static_cast<unsigned int>(
            std::min<int64_t>(CeilDiv(padded_rows, 256), 65535));
        if (sorted_token_ids.scalar_type() == at::kInt) {
          MoeSumReduceScatterListKernel<int32_t><<<pblocks, 256, 0, stream>>>(
              sorted_token_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(), cursor_ptr,
              row_list.data_ptr<int32_t>(), w_list.data_ptr<float>(), padded_rows, topk,
              num_assignments);
        } else {
          MoeSumReduceScatterListKernel<int64_t><<<pblocks, 256, 0, stream>>>(
              sorted_token_ids.data_ptr<int64_t>(), topk_weights.data_ptr<float>(), cursor_ptr,
              row_list.data_ptr<int32_t>(), w_list.data_ptr<float>(), padded_rows, topk,
              num_assignments);
        }
      }
      const unsigned int token_blocks =
          static_cast<unsigned int>(num_tokens < 65535 ? num_tokens : 65535);
      AT_DISPATCH_FLOATING_TYPES_AND2(
          at::kHalf, at::kBFloat16, x.scalar_type(), "moe_sum_reduce_gather_cuda", [&] {
            LaunchMoeSumReduceGatherCuda<scalar_t>(
                x.data_ptr<scalar_t>(), row_list.data_ptr<int32_t>(), w_list.data_ptr<float>(),
                offsets_ptr, y.data_ptr<scalar_t>(), num_tokens, H, token_blocks, stream);
          });
      TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
      return y;
    }
    // Small token counts (launch-bound) or padded_rows > INT32_MAX: atomic scatter.
    torch::Tensor acc = torch::zeros({num_tokens, H}, x.options().dtype(at::kFloat));
    constexpr int64_t kMaxBlocks = 65535;
    const unsigned int blocks =
        static_cast<unsigned int>(padded_rows < kMaxBlocks ? padded_rows : kMaxBlocks);
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "moe_sum_reduce_scatter_cuda", [&] {
          if constexpr (!std::is_same_v<scalar_t, double>) {
            if (sorted_token_ids.scalar_type() == at::kInt) {
              MoeSumReduceScatterKernel<scalar_t, int32_t><<<blocks, 256, 0, stream>>>(
                  x.data_ptr<scalar_t>(), topk_weights.data_ptr<float>(),
                  sorted_token_ids.data_ptr<int32_t>(), acc.data_ptr<float>(), padded_rows, H, topk,
                  num_tokens);
            } else {
              MoeSumReduceScatterKernel<scalar_t, int64_t><<<blocks, 256, 0, stream>>>(
                  x.data_ptr<scalar_t>(), topk_weights.data_ptr<float>(),
                  sorted_token_ids.data_ptr<int64_t>(), acc.data_ptr<float>(), padded_rows, H, topk,
                  num_tokens);
            }
          }
        });
    const int64_t total = num_tokens * H;
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "moe_sum_reduce_cast_cuda", [&] {
          if constexpr (!std::is_same_v<scalar_t, double>) {
            CastFloatToScalarKernel<scalar_t>
                <<<NumBlocks(total), kThreadsPerBlock, 0, stream>>>(acc.data_ptr<float>(),
                                                                    y.data_ptr<scalar_t>(), total);
          }
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  if (sorted_token_ids.scalar_type() == at::kInt) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "moe_sum_reduce_cpu", [&] {
          MoeSumReduceCpu<scalar_t, int32_t>(x.data_ptr<scalar_t>(),
                                             topk_weights.data_ptr<float>(),
                                             sorted_token_ids.data_ptr<int32_t>(),
                                             y.data_ptr<scalar_t>(), padded_rows, H, topk,
                                             num_tokens);
        });
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "moe_sum_reduce_cpu", [&] {
          MoeSumReduceCpu<scalar_t, int64_t>(x.data_ptr<scalar_t>(),
                                             topk_weights.data_ptr<float>(),
                                             sorted_token_ids.data_ptr<int64_t>(),
                                             y.data_ptr<scalar_t>(), padded_rows, H, topk,
                                             num_tokens);
        });
  }
  return y;
}

torch::Tensor MoeTopkSum(const torch::Tensor& x, const torch::Tensor& weights) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.moe_topk_sum: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.moe_topk_sum: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.moe_topk_sum: x must be contiguous");
  TORCH_CHECK(x.dim() >= 2, "tinyops.moe_topk_sum: x must have at least 2 dimensions (..., topk, H)");
  TORCH_CHECK(weights.is_contiguous(), "tinyops.moe_topk_sum: weights must be contiguous");
  TORCH_CHECK(weights.scalar_type() == at::kFloat,
              "tinyops.moe_topk_sum: weights must be float32, got ", weights.scalar_type());
  TORCH_CHECK(weights.device() == x.device(),
              "tinyops.moe_topk_sum: weights must be on the same device as x");
  const int64_t topk = x.size(-2);
  const int64_t H = x.size(-1);
  std::vector<int64_t> expected_w_shape;
  expected_w_shape.reserve(static_cast<size_t>(x.dim()) - 1);
  for (int64_t d = 0; d < x.dim() - 1; ++d) {
    expected_w_shape.push_back(x.size(d));
  }
  TORCH_CHECK(weights.sizes().equals(expected_w_shape), "tinyops.moe_topk_sum: weights shape ",
              weights.sizes(), " must match x shape without the last dim (", expected_w_shape, ")");
  int64_t rows = 1;
  for (int64_t d = 0; d < x.dim() - 2; ++d) {
    rows *= x.size(d);
  }
  std::vector<int64_t> out_shape;
  out_shape.reserve(static_cast<size_t>(x.dim()) - 1);
  for (int64_t d = 0; d < x.dim() - 2; ++d) {
    out_shape.push_back(x.size(d));
  }
  out_shape.push_back(H);
  torch::Tensor y = torch::empty(out_shape, x.options());
  if (rows == 0 || H == 0) {
    return y;
  }

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    constexpr int64_t kMaxBlocks = 65535;
    const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "moe_topk_sum_cuda", [&] {
          LaunchMoeTopkSumCuda<scalar_t>(x.data_ptr<scalar_t>(), weights.data_ptr<float>(),
                                         y.data_ptr<scalar_t>(), rows, topk, H, blocks, stream);
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, x.scalar_type(), "moe_topk_sum_cpu", [&] {
        MoeTopkSumCpu<scalar_t>(x.data_ptr<scalar_t>(), weights.data_ptr<float>(),
                                y.data_ptr<scalar_t>(), rows, topk, H);
      });
  return y;
}

}  // namespace tinyops
