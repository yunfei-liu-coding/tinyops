// Copyright (c) 2026 tinyops contributors.
// SPDX-License-Identifier: MIT
//
// \file tinyops/ops/fused_qk_rope_kv.cu
// \brief Fused per-head QK RMSNorm + RoPE + paged KV cache append.
//
// * ``fused_qk_norm_rope_append_paged_kv_cache(q, k, v, q_weight, k_weight,
//     cos_sin_cache, positions, batch_indices, k_cache, v_cache, kv_indices,
//     kv_indptr, kv_last_page_len, eps, is_neox_style, rotary_dim, kv_layout)``
//   applies per-head RMSNorm + RoPE to ``q`` / ``k`` (same rounding semantics
//   as ``fused_qk_norm_rope``) and writes the rotated ``k`` together with the
//   raw ``v`` into a paged KV cache using the flashinfer ``append_paged_kv_cache``
//   slot mapping in a single kernel launch. Returns the rotated/normalized
//   ``q_out``; ``k_cache`` / ``v_cache`` are updated in place.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/convert.h"
#include "tinyops/ops.h"
#include "tinyops/rope_vec.h"

namespace tinyops {
namespace {

constexpr int kQkRopeThreads = 128;
constexpr int kQkRopeWarps = kQkRopeThreads / 32;

template <typename T>
__host__ __device__ __forceinline__ float RoundNorm(float v) {
  return static_cast<float>(static_cast<T>(v));
}

template <typename T>
__device__ __forceinline__ float ToFloatDev(T v) {
  return ScalarConv<T>::ToFloat(v);
}

template <typename T>
__device__ __forceinline__ T FromFloatDev(float v) {
  return ScalarConv<T>::FromFloat(v);
}

// Round an fp32 value to the kernel storage type T (__half / __nv_bfloat16 /
// float) and back to fp32, matching RoundNorm<T> on the CPU path.
template <typename T>
__device__ __forceinline__ float RoundNormDev(float v) {
  return ScalarConv<T>::ToFloat(ScalarConv<T>::FromFloat(v));
}

__device__ __forceinline__ int64_t LoadIdx(const void* p, bool is64, int64_t i) {
  if (is64) {
    return static_cast<const int64_t*>(p)[i];
  }
  return static_cast<const int32_t*>(p)[i];
}

inline int64_t ReadIdx(const void* p, bool is64, int64_t i) {
  if (is64) {
    return static_cast<const int64_t*>(p)[i];
  }
  return static_cast<const int32_t*>(p)[i];
}

struct QkRopeAppendKvParams {
  int64_t num_kv_heads;
  int64_t head_dim;
  int64_t page_size;
  int64_t page_stride;
  int64_t head_stride;
  int64_t token_stride;
  bool batch64;
  bool pos64;
  bool kv_indices64;
  bool kv_indptr64;
};

template <int kWarps>
__device__ __forceinline__ float BlockSumAll(float v, float* warp_sums) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, off);
  }
  if (lane == 0) {
    warp_sums[warp] = v;
  }
  __syncthreads();
  if (warp == 0) {
    float x = (lane < kWarps) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      x += __shfl_down_sync(0xffffffffu, x, off);
    }
    if (lane == 0) {
      warp_sums[0] = x;
    }
  }
  __syncthreads();
  return warp_sums[0];
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t>
void FusedQkNormRopeAppendKvCpu(
    const scalar_t* q, const scalar_t* k, const scalar_t* v, const scalar_t* q_weight,
    const scalar_t* k_weight, const float* cos_sin_cache, const void* positions, bool pos64,
    const void* batch_indices, bool batch64, scalar_t* q_out, scalar_t* k_cache,
    scalar_t* v_cache, const void* kv_indices, bool ki64, const void* kv_indptr, bool kp64,
    int64_t T, int64_t Hq, int64_t Hk, int64_t D, int64_t R, float eps, bool neox,
    const QkRopeAppendKvParams& p, int64_t num_pages, int64_t batch_size, int64_t kv_num_pages) {
  const int64_t half = R / 2;
  auto norm_rope_row = [&](const scalar_t* x, const scalar_t* w, const float* crow,
                           scalar_t* out) {
    float sum = 0.0f;
    for (int64_t d = 0; d < D; ++d) {
      const float xv = static_cast<float>(x[d]);
      sum += xv * xv;
    }
    const float inv = 1.0f / std::sqrt(sum / static_cast<float>(D) + eps);
    for (int64_t pp = 0; pp < half; ++pp) {
      const int64_t i1 = neox ? pp : 2 * pp;
      const int64_t i2 = neox ? pp + half : 2 * pp + 1;
      const float n1 =
          RoundNorm<scalar_t>(static_cast<float>(x[i1]) * inv * static_cast<float>(w[i1]));
      const float n2 =
          RoundNorm<scalar_t>(static_cast<float>(x[i2]) * inv * static_cast<float>(w[i2]));
      const float c = crow[pp];
      const float s = crow[half + pp];
      out[i1] = static_cast<scalar_t>(n1 * c - n2 * s);
      out[i2] = static_cast<scalar_t>(n2 * c + n1 * s);
    }
    for (int64_t d = R; d < D; ++d) {
      out[d] = static_cast<scalar_t>(
          RoundNorm<scalar_t>(static_cast<float>(x[d]) * inv * static_cast<float>(w[d])));
    }
  };
  for (int64_t t = 0; t < T; ++t) {
    const int64_t b = ReadIdx(batch_indices, batch64, t);
    const int64_t pos = ReadIdx(positions, pos64, t);
    TORCH_CHECK(b >= 0 && b < batch_size,
                "tinyops.fused_qk_norm_rope_append_paged_kv_cache: batch index ", b,
                " out of range [0, ", batch_size, ")");
    TORCH_CHECK(pos >= 0, "tinyops.fused_qk_norm_rope_append_paged_kv_cache: position ", pos,
                " must be >= 0");
    const int64_t page_offset = pos / p.page_size;
    const int64_t entry = pos - page_offset * p.page_size;
    const int64_t page_iter = ReadIdx(kv_indptr, kp64, b) + page_offset;
    TORCH_CHECK(page_iter >= 0 && page_iter < kv_num_pages,
                "tinyops.fused_qk_norm_rope_append_paged_kv_cache: page iterator ", page_iter,
                " out of range [0, ", kv_num_pages, ")");
    const int64_t phys = ReadIdx(kv_indices, ki64, page_iter);
    TORCH_CHECK(phys >= 0 && phys < num_pages,
                "tinyops.fused_qk_norm_rope_append_paged_kv_cache: physical page ", phys,
                " out of range [0, ", num_pages, ")");
    const float* crow = cos_sin_cache + pos * R;
    for (int64_t h = 0; h < Hq; ++h) {
      const int64_t base = (t * Hq + h) * D;
      norm_rope_row(q + base, q_weight, crow, q_out + base);
    }
    for (int64_t h = 0; h < Hk; ++h) {
      const int64_t src = (t * Hk + h) * D;
      const int64_t dst = phys * p.page_stride + h * p.head_stride + entry * p.token_stride;
      norm_rope_row(k + src, k_weight, crow, k_cache + dst);
      std::memcpy(v_cache + dst, v + src, static_cast<size_t>(D) * sizeof(scalar_t));
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA
// ---------------------------------------------------------------------------
template <typename T>
__global__ void FusedQkNormRopeAppendKvKernel(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
    const T* __restrict__ q_weight, const T* __restrict__ k_weight,
    const float* __restrict__ cos_sin_cache, const void* __restrict__ positions, bool pos64,
    const void* __restrict__ batch_indices, bool batch64, T* __restrict__ q_out,
    T* __restrict__ k_cache, T* __restrict__ v_cache, const void* __restrict__ kv_indices,
    bool ki64, const void* __restrict__ kv_indptr, bool kp64, const QkRopeAppendKvParams p,
    int64_t num_tokens, int64_t Hq, int64_t Hk, int64_t D, int64_t R, float eps, bool neox) {
  __shared__ float warp_sums[kQkRopeWarps];
  const int64_t t = blockIdx.x;
  const int64_t slot = blockIdx.y;
  if (t >= num_tokens || slot >= Hq + 2 * Hk) {
    return;
  }
  const int64_t pos = LoadIdx(positions, pos64, t);
  if (slot >= Hq + Hk) {
    // V: copy straight into the paged cache.
    const int64_t head = slot - Hq - Hk;
    const int64_t b = LoadIdx(batch_indices, batch64, t);
    const int64_t page_offset = pos / p.page_size;
    const int64_t entry = pos - page_offset * p.page_size;
    const int64_t page_iter = LoadIdx(kv_indptr, kp64, b) + page_offset;
    const int64_t phys = LoadIdx(kv_indices, ki64, page_iter);
    const int64_t dst = phys * p.page_stride + head * p.head_stride + entry * p.token_stride;
    const int64_t src = (t * Hk + head) * D;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
      v_cache[dst + d] = v[src + d];
    }
    return;
  }
  const bool is_q = slot < Hq;
  const int64_t head = is_q ? slot : slot - Hq;
  const int64_t heads = is_q ? Hq : Hk;
  const int64_t src_base = (t * heads + head) * D;
  const T* x = (is_q ? q : k) + src_base;
  const T* w = is_q ? q_weight : k_weight;
  T* out = nullptr;
  if (is_q) {
    out = q_out + src_base;
  } else {
    const int64_t b = LoadIdx(batch_indices, batch64, t);
    const int64_t page_offset = pos / p.page_size;
    const int64_t entry = pos - page_offset * p.page_size;
    const int64_t page_iter = LoadIdx(kv_indptr, kp64, b) + page_offset;
    const int64_t phys = LoadIdx(kv_indices, ki64, page_iter);
    out = k_cache + phys * p.page_stride + head * p.head_stride + entry * p.token_stride;
  }

  float sum = 0.0f;
  for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
    const float xv = ToFloatDev<T>(x[d]);
    sum += xv * xv;
  }
  sum = BlockSumAll<kQkRopeWarps>(sum, warp_sums);
  const float inv = rsqrtf(sum / static_cast<float>(D) + eps);

  const float* crow = cos_sin_cache + pos * R;
  const int64_t half = R / 2;
  for (int64_t pp = threadIdx.x; pp < half; pp += blockDim.x) {
    const int64_t i1 = neox ? pp : 2 * pp;
    const int64_t i2 = neox ? pp + half : 2 * pp + 1;
    const float n1 =
        RoundNormDev<T>(ToFloatDev<T>(x[i1]) * inv * ToFloatDev<T>(w[i1]));
    const float n2 =
        RoundNormDev<T>(ToFloatDev<T>(x[i2]) * inv * ToFloatDev<T>(w[i2]));
    const float c = crow[pp];
    const float s = crow[half + pp];
    out[i1] = FromFloatDev<T>(n1 * c - n2 * s);
    out[i2] = FromFloatDev<T>(n2 * c + n1 * s);
  }
  for (int64_t d = R + threadIdx.x; d < D; d += blockDim.x) {
    out[d] = FromFloatDev<T>(
        RoundNormDev<T>(ToFloatDev<T>(x[d]) * inv * ToFloatDev<T>(w[d])));
  }
}

// Fast path for full rotary (R == D): one warp per (token, slot) item, 128-bit
// vectorized loads/stores of pair groups, inputs cached in registers (x and w
// read once), and warp-shuffle RMS reduction (no block barrier).
template <typename T, int kGroups>
__global__ void FusedQkNormRopeAppendKvVecKernel(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
    const T* __restrict__ q_weight, const T* __restrict__ k_weight,
    const float* __restrict__ cos_sin_cache, const void* __restrict__ positions, bool pos64,
    const void* __restrict__ batch_indices, bool batch64, T* __restrict__ q_out,
    T* __restrict__ k_cache, T* __restrict__ v_cache, const void* __restrict__ kv_indices,
    bool ki64, const void* __restrict__ kv_indptr, bool kp64, const QkRopeAppendKvParams p,
    int64_t num_tokens, int64_t Hq, int64_t Hk, int64_t D, float eps, bool neox) {
  using RV = RopeVec<T>;
  constexpr int kElems = RV::kElems;
  constexpr int kWarps = 4;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t t = blockIdx.x;
  const int64_t slot = static_cast<int64_t>(blockIdx.y) * kWarps + warp;
  if (t >= num_tokens || slot >= Hq + 2 * Hk) {
    return;
  }
  const int64_t pos = LoadIdx(positions, pos64, t);

  if (slot >= Hq + Hk) {
    const int64_t head = slot - Hq - Hk;
    const int64_t b = LoadIdx(batch_indices, batch64, t);
    const int64_t page_offset = pos / p.page_size;
    const int64_t entry = pos - page_offset * p.page_size;
    const int64_t page_iter = LoadIdx(kv_indptr, kp64, b) + page_offset;
    const int64_t phys = LoadIdx(kv_indices, ki64, page_iter);
    const int64_t dst = phys * p.page_stride + head * p.head_stride + entry * p.token_stride;
    const int64_t src = (t * Hk + head) * D;
    const int64_t nvec = D / kElems;
    for (int64_t i = lane; i < nvec; i += 32) {
      RV::StoreRaw(v_cache + dst + i * kElems, RV::LoadRaw(v + src + i * kElems));
    }
    return;
  }

  const bool is_q = slot < Hq;
  const int64_t head = is_q ? slot : slot - Hq;
  const int64_t heads = is_q ? Hq : Hk;
  const int64_t src_base = (t * heads + head) * D;
  const T* x = (is_q ? q : k) + src_base;
  const T* w = is_q ? q_weight : k_weight;
  T* out;
  if (is_q) {
    out = q_out + src_base;
  } else {
    const int64_t b = LoadIdx(batch_indices, batch64, t);
    const int64_t page_offset = pos / p.page_size;
    const int64_t entry = pos - page_offset * p.page_size;
    const int64_t page_iter = LoadIdx(kv_indptr, kp64, b) + page_offset;
    const int64_t phys = LoadIdx(kv_indices, ki64, page_iter);
    out = k_cache + phys * p.page_stride + head * p.head_stride + entry * p.token_stride;
  }
  const int64_t half = D / 2;
  const int64_t ngroups = half / kElems;
  const float* crow = cos_sin_cache + pos * D;

  float x1[kGroups][kElems];
  float x2[kGroups][kElems];
  float w1[kGroups][kElems];
  float w2[kGroups][kElems];
  float c[kGroups][kElems];
  float s[kGroups][kElems];
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kGroups; ++j) {
    const int64_t g = lane + static_cast<int64_t>(j) * 32;
    if (g < ngroups) {
      LoadPairGroup<T>(x, g, half, neox, x1[j], x2[j]);
      LoadPairGroup<T>(w, g, half, neox, w1[j], w2[j]);
      LoadFloatChunk<kElems>(crow + g * kElems, c[j]);
      LoadFloatChunk<kElems>(crow + half + g * kElems, s[j]);
#pragma unroll
      for (int kk = 0; kk < kElems; ++kk) {
        sum += x1[j][kk] * x1[j][kk] + x2[j][kk] * x2[j][kk];
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
  }
  const float inv = rsqrtf(sum / static_cast<float>(D) + eps);
#pragma unroll
  for (int j = 0; j < kGroups; ++j) {
    const int64_t g = lane + static_cast<int64_t>(j) * 32;
    if (g < ngroups) {
      float o1[kElems];
      float o2[kElems];
#pragma unroll
      for (int kk = 0; kk < kElems; ++kk) {
        const float n1 = RoundNormDev<T>(x1[j][kk] * inv * w1[j][kk]);
        const float n2 = RoundNormDev<T>(x2[j][kk] * inv * w2[j][kk]);
        o1[kk] = n1 * c[j][kk] - n2 * s[j][kk];
        o2[kk] = n2 * c[j][kk] + n1 * s[j][kk];
      }
      StorePairGroup<T>(out, g, half, neox, o1, o2);
    }
  }
}

}  // namespace

torch::Tensor FusedQkNormRopeAppendPagedKvCache(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& q_weight, const torch::Tensor& k_weight,
    const torch::Tensor& cos_sin_cache, const torch::Tensor& positions,
    const torch::Tensor& batch_indices, const torch::Tensor& k_cache,
    const torch::Tensor& v_cache, const torch::Tensor& kv_indices,
    const torch::Tensor& kv_indptr, const torch::Tensor& kv_last_page_len, double eps,
    bool is_neox_style, int64_t rotary_dim, int64_t kv_layout) {
  const char* op = "tinyops.fused_qk_norm_rope_append_paged_kv_cache";
  TORCH_CHECK(q.is_cuda() || q.is_cpu(), op, ": expected a CPU or CUDA tensor, got device ",
              q.device());
  const auto dtype = q.scalar_type();
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16 ||
                  dtype == at::kDouble,
              op, ": unsupported dtype ", dtype);
  TORCH_CHECK(!(q.is_cuda() && dtype == at::kDouble), op,
              ": float64 is only supported on CPU");
  TORCH_CHECK(k.scalar_type() == dtype && v.scalar_type() == dtype, op,
              ": q / k / v must have the same dtype");
  TORCH_CHECK(k.device() == q.device() && v.device() == q.device(), op,
              ": q / k / v must be on the same device");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(), op,
              ": q / k / v must be contiguous");
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3, op,
              ": q / k / v must be 3-D (T, H, D), got dims ", q.dim(), ", ", k.dim(), " and ",
              v.dim());
  const int64_t T = q.size(0);
  const int64_t Hq = q.size(1);
  const int64_t Hk = k.size(1);
  const int64_t D = q.size(2);
  TORCH_CHECK(k.size(0) == T && v.size(0) == T, op,
              ": k / v tokens (", k.size(0), ", ", v.size(0), ") must match q tokens (", T, ")");
  TORCH_CHECK(k.sizes() == v.sizes(), op,
              ": k and v must have the same shape, got ", k.sizes(), " and ", v.sizes());
  TORCH_CHECK(k.size(2) == D, op, ": k head_dim (", k.size(2), ") must match q head_dim (", D,
              ")");
  TORCH_CHECK(Hq > 0 && Hk > 0 && D > 0, op, ": Hq / Hk / D must be positive");
  TORCH_CHECK(q_weight.is_contiguous() && k_weight.is_contiguous(), op,
              ": q_weight and k_weight must be contiguous");
  TORCH_CHECK(q_weight.dim() == 1 && q_weight.size(0) == D, op,
              ": q_weight must have shape (", D, ",), got ", q_weight.sizes());
  TORCH_CHECK(k_weight.dim() == 1 && k_weight.size(0) == D, op,
              ": k_weight must have shape (", D, ",), got ", k_weight.sizes());
  TORCH_CHECK(q_weight.scalar_type() == dtype && k_weight.scalar_type() == dtype, op,
              ": q_weight and k_weight must have q's dtype");
  TORCH_CHECK(q_weight.device() == q.device() && k_weight.device() == q.device(), op,
              ": q_weight and k_weight must be on q's device");
  TORCH_CHECK(cos_sin_cache.is_contiguous(), op, ": cos_sin_cache must be contiguous");
  TORCH_CHECK(cos_sin_cache.scalar_type() == at::kFloat, op,
              ": cos_sin_cache must be float32");
  TORCH_CHECK(cos_sin_cache.dim() == 2, op,
              ": cos_sin_cache must be 2-D (cap, rotary_dim), got ", cos_sin_cache.sizes());
  TORCH_CHECK(cos_sin_cache.device() == q.device(), op,
              ": cos_sin_cache must be on q's device");
  if (rotary_dim == 0) {
    rotary_dim = D;
  }
  TORCH_CHECK(rotary_dim > 0 && rotary_dim <= D, op,
              ": rotary_dim must be in (0, head_dim], got ", rotary_dim);
  TORCH_CHECK(rotary_dim % 2 == 0, op, ": rotary_dim must be even, got ", rotary_dim);
  TORCH_CHECK(cos_sin_cache.size(1) == rotary_dim, op,
              ": cos_sin_cache.size(1) (", cos_sin_cache.size(1), ") must equal rotary_dim (",
              rotary_dim, ")");
  TORCH_CHECK(eps >= 0.0, op, ": eps must be non-negative, got ", eps);
  for (const torch::Tensor* idx :
       {&positions, &batch_indices, &kv_indices, &kv_indptr, &kv_last_page_len}) {
    TORCH_CHECK(idx->dim() == 1, op, ": index tensors must be 1-D, got shape ", idx->sizes());
    TORCH_CHECK(idx->scalar_type() == at::kInt || idx->scalar_type() == at::kLong, op,
                ": index tensors must be int32 or int64, got ", idx->scalar_type());
    TORCH_CHECK(idx->is_contiguous(), op, ": index tensors must be contiguous");
    TORCH_CHECK(idx->device() == q.device(), op,
                ": index tensors must be on the same device as q");
  }
  TORCH_CHECK(positions.size(0) == T && batch_indices.size(0) == T, op,
              ": positions / batch_indices must have shape (", T, ",), got ", positions.sizes(),
              " and ", batch_indices.sizes());
  const int64_t batch_size = kv_last_page_len.size(0);
  TORCH_CHECK(kv_indptr.size(0) == batch_size + 1, op, ": kv_indptr must have shape (",
              batch_size + 1, ",), got ", kv_indptr.sizes());
  TORCH_CHECK(k_cache.scalar_type() == dtype && v_cache.scalar_type() == dtype, op,
              ": k_cache / v_cache must have q's dtype");
  TORCH_CHECK(k_cache.device() == q.device() && v_cache.device() == q.device(), op,
              ": k_cache / v_cache must be on the same device as q");
  TORCH_CHECK(kv_layout == 0 || kv_layout == 1, op, ": kv_layout must be 0 (NHD) or 1 (HND), got ",
              kv_layout);
  TORCH_CHECK(k_cache.dim() == 4 && v_cache.dim() == 4, op,
              ": k_cache / v_cache must be 4-D, got dims ", k_cache.dim(), " and ",
              v_cache.dim());
  TORCH_CHECK(k_cache.sizes() == v_cache.sizes(), op,
              ": k_cache and v_cache must have the same shape, got ", k_cache.sizes(), " and ",
              v_cache.sizes());
  TORCH_CHECK(k_cache.strides() == v_cache.strides(), op,
              ": k_cache and v_cache must have the same strides, got ", k_cache.strides(),
              " and ", v_cache.strides());
  TORCH_CHECK(k_cache.stride(3) == 1, op,
              ": cache last dimension must be contiguous, got stride ", k_cache.stride(3));
  const int64_t num_pages = k_cache.size(0);
  const int64_t page_size = kv_layout == 0 ? k_cache.size(1) : k_cache.size(2);
  const int64_t num_heads = kv_layout == 0 ? k_cache.size(2) : k_cache.size(1);
  const int64_t head_dim = k_cache.size(3);
  TORCH_CHECK(num_pages > 0 && page_size > 0, op, ": cache dimensions must be positive, got ",
              k_cache.sizes());
  TORCH_CHECK(num_heads == Hk && head_dim == D, op,
              ": cache must have (num_pages, ..., ", Hk, ", ", D, "), got ", k_cache.sizes());

  auto q_out = torch::empty_like(q);
  if (T == 0) {
    return q_out;
  }
  QkRopeAppendKvParams p{};
  p.num_kv_heads = Hk;
  p.head_dim = D;
  p.page_size = page_size;
  p.page_stride = k_cache.stride(0);
  p.head_stride = kv_layout == 0 ? k_cache.stride(2) : k_cache.stride(1);
  p.token_stride = kv_layout == 0 ? k_cache.stride(1) : k_cache.stride(2);
  p.batch64 = batch_indices.scalar_type() == at::kLong;
  p.pos64 = positions.scalar_type() == at::kLong;
  p.kv_indices64 = kv_indices.scalar_type() == at::kLong;
  p.kv_indptr64 = kv_indptr.scalar_type() == at::kLong;
  const float feps = static_cast<float>(eps);
  const int64_t kv_num_pages = kv_indices.size(0);
  if (q.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "fused_qk_rope_kv_cpu", [&] {
      FusedQkNormRopeAppendKvCpu<scalar_t>(
          q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(),
          q_weight.data_ptr<scalar_t>(), k_weight.data_ptr<scalar_t>(),
          cos_sin_cache.data_ptr<float>(), positions.data_ptr(), p.pos64,
          batch_indices.data_ptr(), p.batch64, q_out.data_ptr<scalar_t>(),
          k_cache.data_ptr<scalar_t>(), v_cache.data_ptr<scalar_t>(), kv_indices.data_ptr(),
          p.kv_indices64, kv_indptr.data_ptr(), p.kv_indptr64, T, Hq, Hk, D, rotary_dim, feps,
          is_neox_style, p, num_pages, batch_size, kv_num_pages);
    });
    return q_out;
  }
  const c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>(Hq + 2 * Hk));
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "fused_qk_rope_kv_cuda", [&] {
    using raw_t = typename DeviceType<scalar_t>::Type;
    using RV = RopeVec<raw_t>;
    constexpr int kElems = RV::kElems;
    const int64_t half = rotary_dim / 2;
    const int64_t ngroups = half / kElems;
    const bool fast = rotary_dim == D && half % kElems == 0 && D % 8 == 0 && ngroups >= 1 &&
                      ngroups <= 128 && IsAligned16(q.data_ptr()) && IsAligned16(k.data_ptr()) &&
                      IsAligned16(v.data_ptr()) && IsAligned16(q_weight.data_ptr()) &&
                      IsAligned16(k_weight.data_ptr()) && IsAligned16(cos_sin_cache.data_ptr()) &&
                      IsAligned16(q_out.data_ptr()) && IsAligned16(k_cache.data_ptr()) &&
                      IsAligned16(v_cache.data_ptr()) && p.page_stride % kElems == 0 &&
                      p.head_stride % kElems == 0 && p.token_stride % kElems == 0;
    if (fast) {
      const dim3 vec_grid(static_cast<unsigned int>(T),
                          static_cast<unsigned int>((Hq + 2 * Hk + 3) / 4));
      auto launch = [&](auto groups_tag) {
        constexpr int kGroups = decltype(groups_tag)::value;
        FusedQkNormRopeAppendKvVecKernel<raw_t, kGroups><<<vec_grid, 128, 0, stream>>>(
            reinterpret_cast<const raw_t*>(q.data_ptr()),
            reinterpret_cast<const raw_t*>(k.data_ptr()),
            reinterpret_cast<const raw_t*>(v.data_ptr()),
            reinterpret_cast<const raw_t*>(q_weight.data_ptr()),
            reinterpret_cast<const raw_t*>(k_weight.data_ptr()), cos_sin_cache.data_ptr<float>(),
            positions.data_ptr(), p.pos64, batch_indices.data_ptr(), p.batch64,
            reinterpret_cast<raw_t*>(q_out.data_ptr()),
            reinterpret_cast<raw_t*>(k_cache.data_ptr()),
            reinterpret_cast<raw_t*>(v_cache.data_ptr()), kv_indices.data_ptr(), p.kv_indices64,
            kv_indptr.data_ptr(), p.kv_indptr64, p, T, Hq, Hk, D, feps, is_neox_style);
      };
      if (ngroups <= 32) {
        launch(std::integral_constant<int, 1>{});
      } else if (ngroups <= 64) {
        launch(std::integral_constant<int, 2>{});
      } else {
        launch(std::integral_constant<int, 4>{});
      }
      TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
      return;
    }
    FusedQkNormRopeAppendKvKernel<raw_t><<<grid, kQkRopeThreads, 0, stream>>>(
        reinterpret_cast<const raw_t*>(q.data_ptr()),
        reinterpret_cast<const raw_t*>(k.data_ptr()),
        reinterpret_cast<const raw_t*>(v.data_ptr()),
        reinterpret_cast<const raw_t*>(q_weight.data_ptr()),
        reinterpret_cast<const raw_t*>(k_weight.data_ptr()), cos_sin_cache.data_ptr<float>(),
        positions.data_ptr(), p.pos64, batch_indices.data_ptr(), p.batch64,
        reinterpret_cast<raw_t*>(q_out.data_ptr()),
        reinterpret_cast<raw_t*>(k_cache.data_ptr()),
        reinterpret_cast<raw_t*>(v_cache.data_ptr()), kv_indices.data_ptr(), p.kv_indices64,
        kv_indptr.data_ptr(), p.kv_indptr64, p, T, Hq, Hk, D, rotary_dim, feps, is_neox_style);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  });
  return q_out;
}

}  // namespace tinyops
