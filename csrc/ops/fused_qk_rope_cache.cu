// Copyright (c) 2026 tinyops contributors.
// SPDX-License-Identifier: MIT
//
// \file tinyops/ops/fused_qk_rope_cache.cu
// \brief Fused QK RoPE + reshape_and_cache store (sglang
//        ``fused_qk_rope_reshape_and_cache`` semantics).
//
// ``fused_qk_rope_reshape_and_cache(q, k, v, key_cache, value_cache,
//     slot_mapping, positions, cos_sin, k_scale, v_scale, is_neox,
//     flash_layout, rotary_dim, offs)`` rotates the first ``rotary_dim``
// channels of every head of q (T, Hq, D) and k (T, Hk, D) with
// ``cos_sin[positions[t] (+ offs[t])]`` (fp32, either compact
// ``[cos(R/2) | sin(R/2)]`` or full duplicated ``[cos(R) | sin(R)]``), returns
// the rotated ``(q_out, k_out)`` and stores the rotated (optionally scaled) k
// together with raw (optionally scaled) v into the paged caches at the flat
// slot ``slot_mapping[t]`` (negative slots are skipped). Supports the flash
// NHD layout (num_blocks, block_size, Hk, D) and the vLLM-style non-flash
// layout key (num_blocks, Hk, D / x, block_size, x) with value either 4-D
// (num_blocks, Hk, D, block_size) or 5-D shuffle
// (num_blocks, Hk, block_size / x, D, x). Cache dtype may match q or be
// float8_e4m3fn (k_scale / v_scale divide before casting).

#include <cstdint>
#include <cstring>
#include <type_traits>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/convert.h"
#include "tinyops/ops.h"
#include "tinyops/rope_vec.h"

namespace tinyops {
namespace {

constexpr int kRopeCacheThreads = 128;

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

struct RopeCacheParams {
  int64_t num_heads;
  int64_t head_dim;
  int64_t block_size;
  bool flash_layout;
  int64_t x_size;
  bool value_shuffle;
  int64_t k_s0, k_s1, k_s2, k_s3, k_s4;
  int64_t v_s0, v_s1, v_s2, v_s3, v_s4;
  int64_t cos_cols;
  float k_scale;
  float v_scale;
  bool slot64, pos64, offs64, has_offs;
};

__host__ __device__ __forceinline__ int64_t KeyCacheOffset(const RopeCacheParams& p,
                                                           int64_t block, int64_t head,
                                                           int64_t entry, int64_t d) {
  if (p.flash_layout) {
    return block * p.k_s0 + entry * p.k_s1 + head * p.k_s2 + d;
  }
  return block * p.k_s0 + head * p.k_s1 + (d / p.x_size) * p.k_s2 + entry * p.k_s3 +
         (d % p.x_size) * p.k_s4;
}

__host__ __device__ __forceinline__ int64_t ValueCacheOffset(const RopeCacheParams& p,
                                                             int64_t block, int64_t head,
                                                             int64_t entry, int64_t d) {
  if (p.flash_layout) {
    return block * p.v_s0 + entry * p.v_s1 + head * p.v_s2 + d;
  }
  if (p.value_shuffle) {
    return block * p.v_s0 + head * p.v_s1 + (entry / p.x_size) * p.v_s2 + d * p.v_s3 +
           (entry % p.x_size) * p.v_s4;
  }
  return block * p.v_s0 + head * p.v_s1 + d * p.v_s2 + entry * p.v_s3;
}

template <typename T, typename TCache>
__device__ __forceinline__ void StoreCache(TCache* dst, T src, float scale) {
  if constexpr (std::is_same_v<T, TCache>) {
    if (scale == 1.0f) {
      *dst = src;
      return;
    }
    *dst = ScalarConv<T>::FromFloat(ScalarConv<T>::ToFloat(src) / scale);
  } else {
    *dst = c10::Float8_e4m3fn(ScalarConv<T>::ToFloat(src) / scale);
  }
}

template <typename T, typename TCache>
inline void StoreCacheHost(TCache* dst, T src, float scale) {
  if constexpr (std::is_same_v<T, TCache>) {
    if (scale == 1.0f) {
      *dst = src;
      return;
    }
    *dst = static_cast<T>(static_cast<float>(src) / scale);
  } else {
    *dst = c10::Float8_e4m3fn(static_cast<float>(src) / scale);
  }
}

template <typename T>
__device__ __forceinline__ float ToFloatDev(T v) {
  return ScalarConv<T>::ToFloat(v);
}

template <typename T>
__device__ __forceinline__ T FromFloatDev(float v) {
  return ScalarConv<T>::FromFloat(v);
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t, typename cache_t>
void FusedQkRopeReshapeCacheCpu(
    const scalar_t* q, const scalar_t* k, const scalar_t* v, cache_t* k_cache,
    cache_t* v_cache, const float* cos_sin, const void* slot_mapping, const void* positions,
    const void* offs, scalar_t* q_out, scalar_t* k_out, const RopeCacheParams& p,
    int64_t T, int64_t Hq, int64_t Hk, int64_t D, int64_t R, bool neox, int64_t cap,
    int64_t num_blocks) {
  const int64_t half = R / 2;
  const bool compact = p.cos_cols == R;
  for (int64_t t = 0; t < T; ++t) {
    const int64_t pos_raw = ReadIdx(positions, p.pos64, t);
    const int64_t pos = pos_raw + (p.has_offs ? ReadIdx(offs, p.offs64, t) : 0);
    TORCH_CHECK(pos >= 0 && pos < cap,
                "tinyops.fused_qk_rope_reshape_and_cache: position ", pos,
                " out of range [0, ", cap, ")");
    const int64_t slot = ReadIdx(slot_mapping, p.slot64, t);
    int64_t block = 0, entry = 0;
    const bool store_kv = slot >= 0;
    if (store_kv) {
      block = slot / p.block_size;
      entry = slot - block * p.block_size;
      TORCH_CHECK(block >= 0 && block < num_blocks,
                  "tinyops.fused_qk_rope_reshape_and_cache: slot ", slot,
                  " out of range [0, ", num_blocks * p.block_size, ")");
    }
    const float* crow = cos_sin + pos * p.cos_cols;
    auto rotate = [&](const scalar_t* x, scalar_t* out) {
      for (int64_t pp = 0; pp < half; ++pp) {
        const int64_t i1 = neox ? pp : 2 * pp;
        const int64_t i2 = neox ? pp + half : 2 * pp + 1;
        const float x1 = static_cast<float>(x[i1]);
        const float x2 = static_cast<float>(x[i2]);
        const float c1 = compact ? crow[pp] : crow[i1];
        const float s1 = compact ? crow[half + pp] : crow[R + i1];
        const float c2 = compact ? crow[pp] : crow[i2];
        const float s2 = compact ? crow[half + pp] : crow[R + i2];
        out[i1] = static_cast<scalar_t>(x1 * c1 - x2 * s1);
        out[i2] = static_cast<scalar_t>(x2 * c2 + x1 * s2);
      }
      for (int64_t d = R; d < D; ++d) {
        out[d] = x[d];
      }
    };
    for (int64_t h = 0; h < Hq; ++h) {
      const int64_t base = (t * Hq + h) * D;
      rotate(q + base, q_out + base);
    }
    for (int64_t h = 0; h < Hk; ++h) {
      const int64_t base = (t * Hk + h) * D;
      rotate(k + base, k_out + base);
      if (!store_kv) {
        continue;
      }
      for (int64_t d = 0; d < D; ++d) {
        const int64_t off = KeyCacheOffset(p, block, h, entry, d);
        StoreCacheHost<scalar_t, cache_t>(k_cache + off, k_out[base + d], p.k_scale);
        const int64_t voff = ValueCacheOffset(p, block, h, entry, d);
        StoreCacheHost<scalar_t, cache_t>(v_cache + voff, v[base + d], p.v_scale);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA
// ---------------------------------------------------------------------------
template <typename T, typename TCache>
__global__ void FusedQkRopeReshapeCacheKernel(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
    TCache* __restrict__ k_cache, TCache* __restrict__ v_cache,
    const float* __restrict__ cos_sin, const void* __restrict__ slot_mapping,
    const void* __restrict__ positions, const void* __restrict__ offs,
    T* __restrict__ q_out, T* __restrict__ k_out, const RopeCacheParams p,
    int64_t num_tokens, int64_t Hq, int64_t Hk, int64_t D, int64_t R, bool neox) {
  const int64_t t = blockIdx.x;
  const int64_t slot_id = blockIdx.y;
  if (t >= num_tokens || slot_id >= Hq + 2 * Hk) {
    return;
  }
  if (slot_id >= Hq + Hk) {
    const int64_t head = slot_id - Hq - Hk;
    const int64_t slot = LoadIdx(slot_mapping, p.slot64, t);
    if (slot < 0) {
      return;
    }
    const int64_t block = slot / p.block_size;
    const int64_t entry = slot - block * p.block_size;
    const int64_t src = (t * Hk + head) * D;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
      const int64_t off = ValueCacheOffset(p, block, head, entry, d);
      StoreCache<T, TCache>(v_cache + off, v[src + d], p.v_scale);
    }
    return;
  }
  const bool is_q = slot_id < Hq;
  const int64_t head = is_q ? slot_id : slot_id - Hq;
  const int64_t heads = is_q ? Hq : Hk;
  const int64_t base = (t * heads + head) * D;
  const T* x = (is_q ? q : k) + base;
  T* out = (is_q ? q_out : k_out) + base;
  int64_t block = 0, entry = 0;
  bool store_kv = false;
  if (!is_q) {
    const int64_t slot = LoadIdx(slot_mapping, p.slot64, t);
    if (slot >= 0) {
      block = slot / p.block_size;
      entry = slot - block * p.block_size;
      store_kv = true;
    }
  }
  int64_t pos = LoadIdx(positions, p.pos64, t);
  if (p.has_offs) {
    pos += LoadIdx(offs, p.offs64, t);
  }
  const float* crow = cos_sin + pos * p.cos_cols;
  const bool compact = p.cos_cols == R;
  const int64_t half = R / 2;
  for (int64_t pp = threadIdx.x; pp < half; pp += blockDim.x) {
    const int64_t i1 = neox ? pp : 2 * pp;
    const int64_t i2 = neox ? pp + half : 2 * pp + 1;
    const float x1 = ToFloatDev<T>(x[i1]);
    const float x2 = ToFloatDev<T>(x[i2]);
    const float c1 = compact ? crow[pp] : crow[i1];
    const float s1 = compact ? crow[half + pp] : crow[R + i1];
    const float c2 = compact ? crow[pp] : crow[i2];
    const float s2 = compact ? crow[half + pp] : crow[R + i2];
    const T o1 = FromFloatDev<T>(x1 * c1 - x2 * s1);
    const T o2 = FromFloatDev<T>(x2 * c2 + x1 * s2);
    out[i1] = o1;
    out[i2] = o2;
    if (!is_q && store_kv) {
      const int64_t off1 = KeyCacheOffset(p, block, head, entry, i1);
      const int64_t off2 = KeyCacheOffset(p, block, head, entry, i2);
      StoreCache<T, TCache>(k_cache + off1, o1, p.k_scale);
      StoreCache<T, TCache>(k_cache + off2, o2, p.k_scale);
    }
  }
  for (int64_t d = R + threadIdx.x; d < D; d += blockDim.x) {
    out[d] = x[d];
    if (!is_q && store_kv) {
      const int64_t off = KeyCacheOffset(p, block, head, entry, d);
      StoreCache<T, TCache>(k_cache + off, x[d], p.k_scale);
    }
  }
}

// Fast path for full rotary (R == D) with compact cos/sin: one warp per
// (token, slot) item, 128-bit vectorized pair-group rotate and output store.
// Cache stores stay layout-aware/scalar because the key cache layout is opaque.
template <typename T, typename TCache, int kGroups>
__global__ void FusedQkRopeReshapeCacheVecKernel(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
    TCache* __restrict__ k_cache, TCache* __restrict__ v_cache,
    const float* __restrict__ cos_sin, const void* __restrict__ slot_mapping,
    const void* __restrict__ positions, const void* __restrict__ offs,
    T* __restrict__ q_out, T* __restrict__ k_out, const RopeCacheParams p,
    int64_t num_tokens, int64_t Hq, int64_t Hk, int64_t D, bool neox) {
  using RV = RopeVec<T>;
  constexpr int kElems = RV::kElems;
  constexpr int kWarps = 4;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t t = blockIdx.x;
  const int64_t slot_id = static_cast<int64_t>(blockIdx.y) * kWarps + warp;
  if (t >= num_tokens || slot_id >= Hq + 2 * Hk) {
    return;
  }

  if (slot_id >= Hq + Hk) {
    const int64_t head = slot_id - Hq - Hk;
    const int64_t slot = LoadIdx(slot_mapping, p.slot64, t);
    if (slot < 0) {
      return;
    }
    const int64_t block = slot / p.block_size;
    const int64_t entry = slot - block * p.block_size;
    const int64_t src = (t * Hk + head) * D;
    for (int64_t d = lane; d < D; d += 32) {
      const int64_t off = ValueCacheOffset(p, block, head, entry, d);
      StoreCache<T, TCache>(v_cache + off, v[src + d], p.v_scale);
    }
    return;
  }

  const bool is_q = slot_id < Hq;
  const int64_t head = is_q ? slot_id : slot_id - Hq;
  const int64_t heads = is_q ? Hq : Hk;
  const int64_t base = (t * heads + head) * D;
  const T* x = (is_q ? q : k) + base;
  T* out = (is_q ? q_out : k_out) + base;
  int64_t block = 0, entry = 0;
  bool store_kv = false;
  if (!is_q) {
    const int64_t slot = LoadIdx(slot_mapping, p.slot64, t);
    if (slot >= 0) {
      block = slot / p.block_size;
      entry = slot - block * p.block_size;
      store_kv = true;
    }
  }
  int64_t pos = LoadIdx(positions, p.pos64, t);
  if (p.has_offs) {
    pos += LoadIdx(offs, p.offs64, t);
  }
  const float* crow = cos_sin + pos * D;
  const int64_t half = D / 2;
  const int64_t ngroups = half / kElems;
#pragma unroll
  for (int j = 0; j < kGroups; ++j) {
    const int64_t g = lane + static_cast<int64_t>(j) * 32;
    if (g < ngroups) {
      float x1[kElems];
      float x2[kElems];
      float c[kElems];
      float s[kElems];
      float o1[kElems];
      float o2[kElems];
      LoadPairGroup<T>(x, g, half, neox, x1, x2);
      LoadFloatChunk<kElems>(crow + g * kElems, c);
      LoadFloatChunk<kElems>(crow + half + g * kElems, s);
#pragma unroll
      for (int kk = 0; kk < kElems; ++kk) {
        o1[kk] = x1[kk] * c[kk] - x2[kk] * s[kk];
        o2[kk] = x2[kk] * c[kk] + x1[kk] * s[kk];
      }
      StorePairGroup<T>(out, g, half, neox, o1, o2);
      if (!is_q && store_kv) {
        const int64_t pp = g * kElems;
#pragma unroll
        for (int kk = 0; kk < kElems; ++kk) {
          const int64_t i1 = neox ? pp + kk : 2 * (pp + kk);
          const int64_t i2 = neox ? pp + kk + half : 2 * (pp + kk) + 1;
          const int64_t off1 = KeyCacheOffset(p, block, head, entry, i1);
          const int64_t off2 = KeyCacheOffset(p, block, head, entry, i2);
          StoreCache<T, TCache>(k_cache + off1, FromFloatDev<T>(o1[kk]), p.k_scale);
          StoreCache<T, TCache>(k_cache + off2, FromFloatDev<T>(o2[kk]), p.k_scale);
        }
      }
    }
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> FusedQkRopeReshapeAndCache(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& key_cache, const torch::Tensor& value_cache,
    const torch::Tensor& slot_mapping, const torch::Tensor& positions,
    const torch::Tensor& cos_sin, double k_scale, double v_scale, bool is_neox,
    bool flash_layout, int64_t rotary_dim, const std::optional<torch::Tensor>& offs) {
  const char* op = "tinyops.fused_qk_rope_reshape_and_cache";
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
  TORCH_CHECK(cos_sin.is_contiguous(), op, ": cos_sin must be contiguous");
  TORCH_CHECK(cos_sin.scalar_type() == at::kFloat, op, ": cos_sin must be float32");
  TORCH_CHECK(cos_sin.dim() == 2, op, ": cos_sin must be 2-D (cap, cols), got ",
              cos_sin.sizes());
  TORCH_CHECK(cos_sin.device() == q.device(), op, ": cos_sin must be on q's device");
  if (rotary_dim == 0) {
    rotary_dim = D;
  }
  TORCH_CHECK(rotary_dim > 0 && rotary_dim <= D, op,
              ": rotary_dim must be in (0, head_dim], got ", rotary_dim);
  TORCH_CHECK(rotary_dim % 2 == 0, op, ": rotary_dim must be even, got ", rotary_dim);
  const int64_t cols = cos_sin.size(1);
  TORCH_CHECK(cols == rotary_dim || cols == 2 * rotary_dim, op,
              ": cos_sin last dim (", cols, ") must be rotary_dim (", rotary_dim,
              ") or 2 * rotary_dim (", 2 * rotary_dim, ")");
  TORCH_CHECK(k_scale > 0.0 && v_scale > 0.0, op, ": k_scale / v_scale must be positive");
  for (const torch::Tensor* idx : {&slot_mapping, &positions}) {
    TORCH_CHECK(idx->dim() == 1 && idx->size(0) == T, op,
                ": slot_mapping / positions must have shape (", T, ",), got ", idx->sizes());
    TORCH_CHECK(idx->scalar_type() == at::kInt || idx->scalar_type() == at::kLong, op,
                ": slot_mapping / positions must be int32 or int64, got ",
                idx->scalar_type());
    TORCH_CHECK(idx->is_contiguous(), op, ": slot_mapping / positions must be contiguous");
    TORCH_CHECK(idx->device() == q.device(), op,
                ": slot_mapping / positions must be on the same device as q");
  }
  const bool has_offs = offs.has_value() && offs->defined();
  if (has_offs) {
    TORCH_CHECK(offs->dim() == 1 && offs->size(0) == T, op,
                ": offs must have shape (", T, ",), got ", offs->sizes());
    TORCH_CHECK(offs->scalar_type() == at::kInt || offs->scalar_type() == at::kLong, op,
                ": offs must be int32 or int64, got ", offs->scalar_type());
    TORCH_CHECK(offs->is_contiguous(), op, ": offs must be contiguous");
    TORCH_CHECK(offs->device() == q.device(), op, ": offs must be on the same device as q");
  }
  TORCH_CHECK(key_cache.scalar_type() == value_cache.scalar_type(), op,
              ": key_cache and value_cache must have the same dtype, got ",
              key_cache.scalar_type(), " and ", value_cache.scalar_type());
  const auto cache_dtype = key_cache.scalar_type();
  TORCH_CHECK(cache_dtype == dtype || cache_dtype == at::kFloat8_e4m3fn, op,
              ": cache dtype must match q or be float8_e4m3fn, got ", cache_dtype);
  TORCH_CHECK(key_cache.device() == q.device() && value_cache.device() == q.device(), op,
              ": key_cache / value_cache must be on the same device as q");
  RopeCacheParams p{};
  p.num_heads = Hk;
  p.head_dim = D;
  p.flash_layout = flash_layout;
  p.cos_cols = cols;
  p.k_scale = static_cast<float>(k_scale);
  p.v_scale = static_cast<float>(v_scale);
  p.slot64 = slot_mapping.scalar_type() == at::kLong;
  p.pos64 = positions.scalar_type() == at::kLong;
  p.has_offs = has_offs;
  p.offs64 = has_offs && offs->scalar_type() == at::kLong;
  const void* offs_ptr = has_offs ? offs->data_ptr() : nullptr;
  int64_t num_blocks = 0;
  int64_t block_size = 0;
  if (flash_layout) {
    TORCH_CHECK(key_cache.dim() == 4 && value_cache.dim() == 4, op,
                ": flash layout caches must be 4-D (num_blocks, block_size, Hk, D), got dims ",
                key_cache.dim(), " and ", value_cache.dim());
    TORCH_CHECK(key_cache.sizes() == value_cache.sizes(), op,
                ": key_cache and value_cache must have the same shape, got ",
                key_cache.sizes(), " and ", value_cache.sizes());
    TORCH_CHECK(key_cache.strides() == value_cache.strides(), op,
                ": key_cache and value_cache must have the same strides, got ",
                key_cache.strides(), " and ", value_cache.strides());
    TORCH_CHECK(key_cache.stride(3) == 1, op,
                ": cache last dimension must be contiguous, got stride ", key_cache.stride(3));
    num_blocks = key_cache.size(0);
    block_size = key_cache.size(1);
    TORCH_CHECK(num_blocks > 0 && block_size > 0, op, ": cache dimensions must be positive");
    TORCH_CHECK(key_cache.size(2) == Hk && key_cache.size(3) == D, op,
                ": key_cache must have shape (num_blocks, block_size, ", Hk, ", ", D,
                "), got ", key_cache.sizes());
    p.block_size = block_size;
    p.k_s0 = key_cache.stride(0);
    p.k_s1 = key_cache.stride(1);
    p.k_s2 = key_cache.stride(2);
    p.v_s0 = value_cache.stride(0);
    p.v_s1 = value_cache.stride(1);
    p.v_s2 = value_cache.stride(2);
  } else {
    TORCH_CHECK(key_cache.dim() == 5, op,
                ": non-flash key_cache must be 5-D (num_blocks, Hk, D / x, block_size, x), got ",
                key_cache.sizes());
    TORCH_CHECK(key_cache.stride(4) == 1, op,
                ": non-flash key_cache last dimension must be contiguous, got stride ",
                key_cache.stride(4));
    num_blocks = key_cache.size(0);
    const int64_t x_size = key_cache.size(4);
    block_size = key_cache.size(3);
    TORCH_CHECK(num_blocks > 0 && block_size > 0 && x_size > 0, op,
                ": cache dimensions must be positive, got ", key_cache.sizes());
    TORCH_CHECK(key_cache.size(1) == Hk && key_cache.size(2) * x_size == D, op,
                ": non-flash key_cache must have shape (num_blocks, ", Hk, ", D / x, ",
                block_size, ", x), got ", key_cache.sizes());
    p.x_size = x_size;
    p.block_size = block_size;
    p.k_s0 = key_cache.stride(0);
    p.k_s1 = key_cache.stride(1);
    p.k_s2 = key_cache.stride(2);
    p.k_s3 = key_cache.stride(3);
    p.k_s4 = key_cache.stride(4);
    TORCH_CHECK(value_cache.dim() == 4 || value_cache.dim() == 5, op,
                ": non-flash value_cache must be 4-D or 5-D, got ", value_cache.sizes());
    p.v_s0 = value_cache.stride(0);
    p.v_s1 = value_cache.stride(1);
    if (value_cache.dim() == 4) {
      p.value_shuffle = false;
      TORCH_CHECK(value_cache.size(0) == num_blocks && value_cache.size(1) == Hk &&
                      value_cache.size(2) == D && value_cache.size(3) == block_size,
                  op, ": non-flash value_cache must have shape (", num_blocks, ", ", Hk,
                  ", ", D, ", ", block_size, "), got ", value_cache.sizes());
      TORCH_CHECK(value_cache.stride(3) == 1, op,
                  ": non-flash value_cache last dimension must be contiguous, got stride ",
                  value_cache.stride(3));
      p.v_s2 = value_cache.stride(2);
      p.v_s3 = value_cache.stride(3);
    } else {
      p.value_shuffle = true;
      TORCH_CHECK(value_cache.size(0) == num_blocks && value_cache.size(1) == Hk &&
                      value_cache.size(2) * x_size == block_size &&
                      value_cache.size(3) == D && value_cache.size(4) == x_size,
                  op, ": shuffle value_cache must have shape (", num_blocks, ", ", Hk,
                  ", ", block_size / x_size, ", ", D, ", ", x_size, "), got ",
                  value_cache.sizes());
      TORCH_CHECK(value_cache.stride(4) == 1, op,
                  ": shuffle value_cache last dimension must be contiguous, got stride ",
                  value_cache.stride(4));
      p.v_s2 = value_cache.stride(2);
      p.v_s3 = value_cache.stride(3);
      p.v_s4 = value_cache.stride(4);
    }
  }
  auto q_out = torch::empty_like(q);
  auto k_out = torch::empty_like(k);
  if (T == 0) {
    return {q_out, k_out};
  }
  const int64_t cap = cos_sin.size(0);
  if (q.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "fused_qk_rope_cache_cpu",
                                    [&] {
                                      if (cache_dtype == at::kFloat8_e4m3fn) {
                                        FusedQkRopeReshapeCacheCpu<scalar_t, c10::Float8_e4m3fn>(
                                            q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(),
                                            v.data_ptr<scalar_t>(),
                                            key_cache.data_ptr<c10::Float8_e4m3fn>(),
                                            value_cache.data_ptr<c10::Float8_e4m3fn>(),
                                            cos_sin.data_ptr<float>(), slot_mapping.data_ptr(),
                                            positions.data_ptr(), offs_ptr,
                                            q_out.data_ptr<scalar_t>(),
                                            k_out.data_ptr<scalar_t>(), p, T, Hq, Hk, D,
                                            rotary_dim, is_neox, cap, num_blocks);
                                      } else {
                                        FusedQkRopeReshapeCacheCpu<scalar_t, scalar_t>(
                                            q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(),
                                            v.data_ptr<scalar_t>(), key_cache.data_ptr<scalar_t>(),
                                            value_cache.data_ptr<scalar_t>(),
                                            cos_sin.data_ptr<float>(), slot_mapping.data_ptr(),
                                            positions.data_ptr(), offs_ptr,
                                            q_out.data_ptr<scalar_t>(),
                                            k_out.data_ptr<scalar_t>(), p, T, Hq, Hk, D,
                                            rotary_dim, is_neox, cap, num_blocks);
                                      }
                                    });
    return {q_out, k_out};
  }
  const c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>(Hq + 2 * Hk));
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "fused_qk_rope_cache_cuda",
                                  [&] {
    using raw_t = typename DeviceType<scalar_t>::Type;
    using RV = RopeVec<raw_t>;
    constexpr int kElems = RV::kElems;
    const int64_t half = rotary_dim / 2;
    const int64_t ngroups = half / kElems;
    const bool fast = rotary_dim == D && cols == rotary_dim && half % kElems == 0 &&
                      D % 8 == 0 && ngroups >= 1 && ngroups <= 128 &&
                      IsAligned16(q.data_ptr()) && IsAligned16(k.data_ptr()) &&
                      IsAligned16(v.data_ptr()) && IsAligned16(cos_sin.data_ptr()) &&
                      IsAligned16(q_out.data_ptr()) && IsAligned16(k_out.data_ptr());
    if (fast) {
      const dim3 vec_grid(static_cast<unsigned int>(T),
                          static_cast<unsigned int>((Hq + 2 * Hk + 3) / 4));
      const auto launch = [&](auto groups_tag, auto cache_tag) {
        constexpr int kGroups = decltype(groups_tag)::value;
        using cache_t = decltype(cache_tag);
        FusedQkRopeReshapeCacheVecKernel<raw_t, cache_t, kGroups><<<vec_grid, 128, 0, stream>>>(
            reinterpret_cast<const raw_t*>(q.data_ptr()),
            reinterpret_cast<const raw_t*>(k.data_ptr()),
            reinterpret_cast<const raw_t*>(v.data_ptr()),
            reinterpret_cast<cache_t*>(key_cache.data_ptr()),
            reinterpret_cast<cache_t*>(value_cache.data_ptr()), cos_sin.data_ptr<float>(),
            slot_mapping.data_ptr(), positions.data_ptr(), offs_ptr,
            reinterpret_cast<raw_t*>(q_out.data_ptr()),
            reinterpret_cast<raw_t*>(k_out.data_ptr()), p, T, Hq, Hk, D, is_neox);
      };
      auto dispatch_groups = [&](auto cache_tag) {
        if (ngroups <= 32) {
          launch(std::integral_constant<int, 1>{}, cache_tag);
        } else if (ngroups <= 64) {
          launch(std::integral_constant<int, 2>{}, cache_tag);
        } else {
          launch(std::integral_constant<int, 4>{}, cache_tag);
        }
      };
      if (cache_dtype == at::kFloat8_e4m3fn) {
        dispatch_groups(c10::Float8_e4m3fn{});
      } else {
        dispatch_groups(raw_t{});
      }
      TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
      return;
    }
    if (cache_dtype == at::kFloat8_e4m3fn) {
      FusedQkRopeReshapeCacheKernel<raw_t, c10::Float8_e4m3fn>
          <<<grid, kRopeCacheThreads, 0, stream>>>(
              reinterpret_cast<const raw_t*>(q.data_ptr()),
              reinterpret_cast<const raw_t*>(k.data_ptr()),
              reinterpret_cast<const raw_t*>(v.data_ptr()),
              reinterpret_cast<c10::Float8_e4m3fn*>(key_cache.data_ptr()),
              reinterpret_cast<c10::Float8_e4m3fn*>(value_cache.data_ptr()),
              cos_sin.data_ptr<float>(), slot_mapping.data_ptr(), positions.data_ptr(),
              offs_ptr, reinterpret_cast<raw_t*>(q_out.data_ptr()),
              reinterpret_cast<raw_t*>(k_out.data_ptr()), p, T, Hq, Hk, D, rotary_dim,
              is_neox);
    } else {
      FusedQkRopeReshapeCacheKernel<raw_t, raw_t><<<grid, kRopeCacheThreads, 0, stream>>>(
          reinterpret_cast<const raw_t*>(q.data_ptr()),
          reinterpret_cast<const raw_t*>(k.data_ptr()),
          reinterpret_cast<const raw_t*>(v.data_ptr()),
          reinterpret_cast<raw_t*>(key_cache.data_ptr()),
          reinterpret_cast<raw_t*>(value_cache.data_ptr()), cos_sin.data_ptr<float>(),
          slot_mapping.data_ptr(), positions.data_ptr(), offs_ptr,
          reinterpret_cast<raw_t*>(q_out.data_ptr()),
          reinterpret_cast<raw_t*>(k_out.data_ptr()), p, T, Hq, Hk, D, rotary_dim, is_neox);
    }
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  });
  return {q_out, k_out};
}

}  // namespace tinyops
