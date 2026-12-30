// Copyright (c) 2026 tinyops contributors.
// SPDX-License-Identifier: MIT
//
// \file tinyops/ops/rope_kvcache.cu
// \brief Fused inplace RoPE + flat KV cache store (sglang
//        ``apply_rope_inplace_with_kvcache`` semantics).
//
// ``apply_rope_inplace_with_kvcache(q, k, v, k_cache, v_cache, cos_sin_cache,
//     positions, out_loc, is_neox, rope_dim)`` rotates the first ``rope_dim``
// channels of every head of ``q`` (``(T, Hq, D)``) and ``k`` (``(T, Hk, D)``)
// in place with ``cos_sin_cache[positions[t]]`` (fp32 ``[cos(R/2) | sin(R/2)]``,
// NeoX rotate-half or GPT-J interleaved), then stores the rotated ``k`` and the
// raw ``v`` into the flat caches ``k_cache`` / ``v_cache``
// (``(cache_size, Hk * D)``) at row ``out_loc[t]``.

#include <cstdint>
#include <cstring>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <cuda_runtime.h>

#include <type_traits>

#include "tinyops/common.h"
#include "tinyops/convert.h"
#include "tinyops/ops.h"
#include "tinyops/rope_vec.h"

namespace tinyops {
namespace {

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
template <typename scalar_t>
void ApplyRopeInplaceWithKvcacheCpu(
    scalar_t* q, scalar_t* k, const scalar_t* v, scalar_t* k_cache, scalar_t* v_cache,
    const float* cos_sin_cache, const void* positions, bool pos64, const void* out_loc,
    bool loc64, int64_t T, int64_t Hq, int64_t Hk, int64_t D, int64_t R, int64_t cache_row,
    bool neox, int64_t cap, int64_t cache_size) {
  const int64_t half = R / 2;
  auto rotate_row = [&](scalar_t* row, const float* crow, scalar_t* dst) {
    for (int64_t pp = 0; pp < half; ++pp) {
      const int64_t i1 = neox ? pp : 2 * pp;
      const int64_t i2 = neox ? pp + half : 2 * pp + 1;
      const float x1 = static_cast<float>(row[i1]);
      const float x2 = static_cast<float>(row[i2]);
      const float c = crow[pp];
      const float s = crow[half + pp];
      const scalar_t o1 = static_cast<scalar_t>(x1 * c - x2 * s);
      const scalar_t o2 = static_cast<scalar_t>(x2 * c + x1 * s);
      row[i1] = o1;
      row[i2] = o2;
      if (dst != nullptr) {
        dst[i1] = o1;
        dst[i2] = o2;
      }
    }
    if (dst != nullptr) {
      for (int64_t d = R; d < D; ++d) {
        dst[d] = row[d];
      }
    }
  };
  for (int64_t t = 0; t < T; ++t) {
    const int64_t pos = ReadIdx(positions, pos64, t);
    const int64_t loc = ReadIdx(out_loc, loc64, t);
    TORCH_CHECK(pos >= 0 && pos < cap,
                "tinyops.apply_rope_inplace_with_kvcache: position ", pos,
                " out of range [0, ", cap, ")");
    TORCH_CHECK(loc >= 0 && loc < cache_size,
                "tinyops.apply_rope_inplace_with_kvcache: out_loc ", loc,
                " out of range [0, ", cache_size, ")");
    const float* crow = cos_sin_cache + pos * R;
    for (int64_t h = 0; h < Hq; ++h) {
      rotate_row(q + (t * Hq + h) * D, crow, nullptr);
    }
    for (int64_t h = 0; h < Hk; ++h) {
      const int64_t src = (t * Hk + h) * D;
      const int64_t dst = loc * cache_row + h * D;
      rotate_row(k + src, crow, k_cache + dst);
      std::memcpy(v_cache + dst, v + src, static_cast<size_t>(D) * sizeof(scalar_t));
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA
// ---------------------------------------------------------------------------
constexpr int kRopeKvThreads = 128;

template <typename T>
__global__ void ApplyRopeInplaceWithKvcacheKernel(
    T* __restrict__ q, T* __restrict__ k, const T* __restrict__ v, T* __restrict__ k_cache,
    T* __restrict__ v_cache, const float* __restrict__ cos_sin_cache,
    const void* __restrict__ positions, bool pos64, const void* __restrict__ out_loc,
    bool loc64, int64_t num_tokens, int64_t Hq, int64_t Hk, int64_t D, int64_t R,
    int64_t cache_row, bool neox) {
  const int64_t t = blockIdx.x;
  const int64_t slot = blockIdx.y;
  if (t >= num_tokens || slot >= Hq + 2 * Hk) {
    return;
  }
  if (slot >= Hq + Hk) {
    // V: copy straight into the flat cache row.
    const int64_t head = slot - Hq - Hk;
    const int64_t loc = LoadIdx(out_loc, loc64, t);
    const int64_t src = (t * Hk + head) * D;
    const int64_t dst = loc * cache_row + head * D;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
      v_cache[dst + d] = v[src + d];
    }
    return;
  }
  const bool is_q = slot < Hq;
  const int64_t head = is_q ? slot : slot - Hq;
  const int64_t heads = is_q ? Hq : Hk;
  const int64_t base = (t * heads + head) * D;
  T* row = (is_q ? q : k) + base;
  const int64_t pos = LoadIdx(positions, pos64, t);
  const float* crow = cos_sin_cache + pos * R;
  T* dst_row = nullptr;
  if (!is_q) {
    const int64_t loc = LoadIdx(out_loc, loc64, t);
    dst_row = k_cache + loc * cache_row + head * D;
  }
  const int64_t half = R / 2;
  for (int64_t pp = threadIdx.x; pp < half; pp += blockDim.x) {
    const int64_t i1 = neox ? pp : 2 * pp;
    const int64_t i2 = neox ? pp + half : 2 * pp + 1;
    const float x1 = ToFloatDev<T>(row[i1]);
    const float x2 = ToFloatDev<T>(row[i2]);
    const float c = crow[pp];
    const float s = crow[half + pp];
    const T o1 = FromFloatDev<T>(x1 * c - x2 * s);
    const T o2 = FromFloatDev<T>(x2 * c + x1 * s);
    row[i1] = o1;
    row[i2] = o2;
    if (!is_q) {
      dst_row[i1] = o1;
      dst_row[i2] = o2;
    }
  }
  if (!is_q) {
    for (int64_t d = R + threadIdx.x; d < D; d += blockDim.x) {
      dst_row[d] = row[d];
    }
  }
}

// Fast path for full rotary (R == D): one warp per (token, slot) item,
// 128-bit vectorized pair-group loads/stores and vectorized V copy.
template <typename T, int kGroups>
__global__ void ApplyRopeInplaceWithKvcacheVecKernel(
    T* __restrict__ q, T* __restrict__ k, const T* __restrict__ v, T* __restrict__ k_cache,
    T* __restrict__ v_cache, const float* __restrict__ cos_sin_cache,
    const void* __restrict__ positions, bool pos64, const void* __restrict__ out_loc,
    bool loc64, int64_t num_tokens, int64_t Hq, int64_t Hk, int64_t D, int64_t cache_row,
    bool neox) {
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

  if (slot >= Hq + Hk) {
    const int64_t head = slot - Hq - Hk;
    const int64_t loc = LoadIdx(out_loc, loc64, t);
    const int64_t src = (t * Hk + head) * D;
    const int64_t dst = loc * cache_row + head * D;
    const int64_t nvec = D / kElems;
    for (int64_t i = lane; i < nvec; i += 32) {
      RV::StoreRaw(v_cache + dst + i * kElems, RV::LoadRaw(v + src + i * kElems));
    }
    return;
  }

  const bool is_q = slot < Hq;
  const int64_t head = is_q ? slot : slot - Hq;
  const int64_t heads = is_q ? Hq : Hk;
  const int64_t base = (t * heads + head) * D;
  T* row = (is_q ? q : k) + base;
  const int64_t pos = LoadIdx(positions, pos64, t);
  const float* crow = cos_sin_cache + pos * D;
  T* dst_row = nullptr;
  if (!is_q) {
    const int64_t loc = LoadIdx(out_loc, loc64, t);
    dst_row = k_cache + loc * cache_row + head * D;
  }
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
      LoadPairGroup<T>(row, g, half, neox, x1, x2);
      LoadFloatChunk<kElems>(crow + g * kElems, c);
      LoadFloatChunk<kElems>(crow + half + g * kElems, s);
#pragma unroll
      for (int kk = 0; kk < kElems; ++kk) {
        o1[kk] = x1[kk] * c[kk] - x2[kk] * s[kk];
        o2[kk] = x2[kk] * c[kk] + x1[kk] * s[kk];
      }
      StorePairGroup<T>(row, g, half, neox, o1, o2);
      if (!is_q) {
        StorePairGroup<T>(dst_row, g, half, neox, o1, o2);
      }
    }
  }
}

}  // namespace

void ApplyRopeInplaceWithKvcache(const torch::Tensor& q, const torch::Tensor& k,
                                 const torch::Tensor& v, const torch::Tensor& k_cache,
                                 const torch::Tensor& v_cache, const torch::Tensor& cos_sin_cache,
                                 const torch::Tensor& positions, const torch::Tensor& out_loc,
                                 bool is_neox, int64_t rope_dim) {
  const char* op = "tinyops.apply_rope_inplace_with_kvcache";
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
  TORCH_CHECK(cos_sin_cache.is_contiguous(), op, ": cos_sin_cache must be contiguous");
  TORCH_CHECK(cos_sin_cache.scalar_type() == at::kFloat, op,
              ": cos_sin_cache must be float32");
  TORCH_CHECK(cos_sin_cache.dim() == 2, op,
              ": cos_sin_cache must be 2-D (cap, rope_dim), got ", cos_sin_cache.sizes());
  TORCH_CHECK(cos_sin_cache.device() == q.device(), op,
              ": cos_sin_cache must be on q's device");
  if (rope_dim == 0) {
    rope_dim = D;
  }
  TORCH_CHECK(rope_dim > 0 && rope_dim <= D, op,
              ": rope_dim must be in (0, head_dim], got ", rope_dim);
  TORCH_CHECK(rope_dim % 2 == 0, op, ": rope_dim must be even, got ", rope_dim);
  TORCH_CHECK(cos_sin_cache.size(1) == rope_dim, op,
              ": cos_sin_cache.size(1) (", cos_sin_cache.size(1), ") must equal rope_dim (",
              rope_dim, ")");
  for (const torch::Tensor* idx : {&positions, &out_loc}) {
    TORCH_CHECK(idx->dim() == 1 && idx->size(0) == T, op,
                ": positions / out_loc must have shape (", T, ",), got ", idx->sizes());
    TORCH_CHECK(idx->scalar_type() == at::kInt || idx->scalar_type() == at::kLong, op,
                ": positions / out_loc must be int32 or int64, got ", idx->scalar_type());
    TORCH_CHECK(idx->is_contiguous(), op, ": positions / out_loc must be contiguous");
    TORCH_CHECK(idx->device() == q.device(), op,
                ": positions / out_loc must be on the same device as q");
  }
  TORCH_CHECK(k_cache.scalar_type() == dtype && v_cache.scalar_type() == dtype, op,
              ": k_cache / v_cache must have q's dtype");
  TORCH_CHECK(k_cache.device() == q.device() && v_cache.device() == q.device(), op,
              ": k_cache / v_cache must be on the same device as q");
  TORCH_CHECK(k_cache.dim() == 2 && v_cache.dim() == 2, op,
              ": k_cache / v_cache must be 2-D (cache_size, Hk * D), got dims ",
              k_cache.dim(), " and ", v_cache.dim());
  const int64_t cache_row = Hk * D;
  TORCH_CHECK(k_cache.sizes() == v_cache.sizes(), op,
              ": k_cache and v_cache must have the same shape, got ", k_cache.sizes(), " and ",
              v_cache.sizes());
  TORCH_CHECK(k_cache.size(0) > 0 && k_cache.size(1) == cache_row, op,
              ": k_cache must have shape (cache_size, ", cache_row, "), got ", k_cache.sizes());
  TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), op,
              ": k_cache / v_cache must be contiguous");
  const int64_t cache_size = k_cache.size(0);
  const int64_t cap = cos_sin_cache.size(0);
  if (T == 0) {
    return;
  }
  const bool pos64 = positions.scalar_type() == at::kLong;
  const bool loc64 = out_loc.scalar_type() == at::kLong;
  if (q.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "rope_kvcache_cpu", [&] {
      ApplyRopeInplaceWithKvcacheCpu<scalar_t>(
          q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(),
          k_cache.data_ptr<scalar_t>(), v_cache.data_ptr<scalar_t>(),
          cos_sin_cache.data_ptr<float>(), positions.data_ptr(), pos64, out_loc.data_ptr(),
          loc64, T, Hq, Hk, D, rope_dim, cache_row, is_neox, cap, cache_size);
    });
    return;
  }
  const c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>(Hq + 2 * Hk));
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "rope_kvcache_cuda", [&] {
    using raw_t = typename DeviceType<scalar_t>::Type;
    using RV = RopeVec<raw_t>;
    constexpr int kElems = RV::kElems;
    const int64_t half = rope_dim / 2;
    const int64_t ngroups = half / kElems;
    const bool fast = rope_dim == D && half % kElems == 0 && D % 8 == 0 && ngroups >= 1 &&
                      ngroups <= 128 && IsAligned16(q.data_ptr()) && IsAligned16(k.data_ptr()) &&
                      IsAligned16(v.data_ptr()) && IsAligned16(k_cache.data_ptr()) &&
                      IsAligned16(v_cache.data_ptr()) && IsAligned16(cos_sin_cache.data_ptr());
    if (fast) {
      const dim3 vec_grid(static_cast<unsigned int>(T),
                          static_cast<unsigned int>((Hq + 2 * Hk + 3) / 4));
      auto launch = [&](auto groups_tag) {
        constexpr int kGroups = decltype(groups_tag)::value;
        ApplyRopeInplaceWithKvcacheVecKernel<raw_t, kGroups><<<vec_grid, 128, 0, stream>>>(
            reinterpret_cast<raw_t*>(q.data_ptr()), reinterpret_cast<raw_t*>(k.data_ptr()),
            reinterpret_cast<const raw_t*>(v.data_ptr()),
            reinterpret_cast<raw_t*>(k_cache.data_ptr()),
            reinterpret_cast<raw_t*>(v_cache.data_ptr()), cos_sin_cache.data_ptr<float>(),
            positions.data_ptr(), pos64, out_loc.data_ptr(), loc64, T, Hq, Hk, D, cache_row,
            is_neox);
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
    ApplyRopeInplaceWithKvcacheKernel<raw_t><<<grid, kRopeKvThreads, 0, stream>>>(
        reinterpret_cast<raw_t*>(q.data_ptr()), reinterpret_cast<raw_t*>(k.data_ptr()),
        reinterpret_cast<const raw_t*>(v.data_ptr()),
        reinterpret_cast<raw_t*>(k_cache.data_ptr()),
        reinterpret_cast<raw_t*>(v_cache.data_ptr()), cos_sin_cache.data_ptr<float>(),
        positions.data_ptr(), pos64, out_loc.data_ptr(), loc64, T, Hq, Hk, D, rope_dim,
        cache_row, is_neox);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  });
}

}  // namespace tinyops
