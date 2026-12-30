// Copyright (c) 2026 tinyops contributors.
// SPDX-License-Identifier: MIT
//
// \file tinyops/ops/fused_norm.cu
// \brief Fused residual-add RMSNorm and fused QK RMSNorm + RoPE.
//
// * ``fused_add_rmsnorm(x, residual, weight, eps)``:
//     s           = float(x) + float(residual)
//     residual'   = cast_T(s)
//     normed      = cast_T(s * rsqrt(mean(s^2) + eps) * float(weight))
//   matching sglang's fused_add_rmsnorm (residual is rounded to T, while the
//   norm uses the unrounded fp32 sum).
//
// * ``fused_qk_norm_rope(q, k, q_weight, k_weight, cos_sin_cache, positions,
//                        eps, is_neox_style, rotary_dim)``:
//     n = cast_T(x * rsqrt(mean(x^2) + eps) * weight)   (RMSNorm, no 1+w)
//     out = RoPE(n, cos_sin_cache[positions])           (NeoX / GPT-J)
//   matching sglang's fused_qk_norm_rope_cpu: the RMSNorm output is rounded to
//   the input dtype before RoPE, cos/sin are fp32, and the rotated outputs are
//   rounded back to the input dtype.

#include <algorithm>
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

template <typename T>
__host__ __device__ __forceinline__ float RoundNorm(float v) {
  return static_cast<float>(static_cast<T>(v));
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t>
void FusedAddRmsnormCpu(const scalar_t* x, const scalar_t* residual, const scalar_t* weight,
                        scalar_t* normed, scalar_t* res_out, int64_t rows, int64_t D, float eps) {
  std::vector<float> s(static_cast<size_t>(D));
  for (int64_t r = 0; r < rows; ++r) {
    const scalar_t* xr = x + r * D;
    const scalar_t* rr = residual + r * D;
    scalar_t* ro = res_out + r * D;
    scalar_t* nr = normed + r * D;
    float sum = 0.0f;
    for (int64_t d = 0; d < D; ++d) {
      const float v = static_cast<float>(xr[d]) + static_cast<float>(rr[d]);
      s[static_cast<size_t>(d)] = v;
      ro[d] = static_cast<scalar_t>(v);
      sum += v * v;
    }
    const float inv = 1.0f / std::sqrt(sum / static_cast<float>(D) + eps);
    for (int64_t d = 0; d < D; ++d) {
      nr[d] = static_cast<scalar_t>(s[static_cast<size_t>(d)] * inv * static_cast<float>(weight[d]));
    }
  }
}

template <typename scalar_t>
void FusedQkNormRopeCpu(const scalar_t* q, const scalar_t* k, const scalar_t* q_weight,
                        const scalar_t* k_weight, const float* cos_sin_cache, const void* positions,
                        bool pos64, scalar_t* q_out, scalar_t* k_out, int64_t num_tokens,
                        int64_t Hq, int64_t Hk, int64_t D, int64_t R, float eps, bool neox) {
  const int64_t half = R / 2;
  for (int64_t t = 0; t < num_tokens; ++t) {
    const int64_t pos = pos64 ? reinterpret_cast<const int64_t*>(positions)[t]
                              : static_cast<int64_t>(reinterpret_cast<const int32_t*>(positions)[t]);
    const float* crow = cos_sin_cache + pos * R;
    for (int64_t h = 0; h < Hq + Hk; ++h) {
      const bool is_q = h < Hq;
      const int64_t local = is_q ? h : h - Hq;
      const int64_t heads = is_q ? Hq : Hk;
      const scalar_t* x = (is_q ? q : k) + (t * heads + local) * D;
      scalar_t* out = (is_q ? q_out : k_out) + (t * heads + local) * D;
      const scalar_t* w = is_q ? q_weight : k_weight;
      float sum = 0.0f;
      for (int64_t d = 0; d < D; ++d) {
        const float v = static_cast<float>(x[d]);
        sum += v * v;
      }
      const float inv = 1.0f / std::sqrt(sum / static_cast<float>(D) + eps);
      for (int64_t p = 0; p < half; ++p) {
        const int64_t i1 = neox ? p : 2 * p;
        const int64_t i2 = neox ? p + half : 2 * p + 1;
        const float n1 = RoundNorm<scalar_t>(static_cast<float>(x[i1]) * inv * static_cast<float>(w[i1]));
        const float n2 = RoundNorm<scalar_t>(static_cast<float>(x[i2]) * inv * static_cast<float>(w[i2]));
        const float c = crow[p];
        const float s = crow[half + p];
        out[i1] = static_cast<scalar_t>(n1 * c - n2 * s);
        out[i2] = static_cast<scalar_t>(n2 * c + n1 * s);
      }
      for (int64_t d = R; d < D; ++d) {
        out[d] = static_cast<scalar_t>(
            RoundNorm<scalar_t>(static_cast<float>(x[d]) * inv * static_cast<float>(w[d])));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA
// ---------------------------------------------------------------------------

// fused_add_rmsnorm: 128-bit vectorized with register-cached fp32 residual sum
// so x / residual are read from global memory exactly once.
template <typename T, int kThreads, int kVecs>
__global__ void FusedAddRmsnormVecKernel(const T* __restrict__ x,
                                         const T* __restrict__ residual,
                                         const T* __restrict__ weight, T* __restrict__ normed,
                                         T* __restrict__ res_out, int64_t rows, int64_t D,
                                         float eps) {
  using Traits = RowVecTraits<T>;
  constexpr int kElems = Traits::kElems;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  const int64_t nvec = D / kElems;
  const typename Traits::Raw* wv = reinterpret_cast<const typename Traits::Raw*>(weight);
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(x + row * D);
    const typename Traits::Raw* rv =
        reinterpret_cast<const typename Traits::Raw*>(residual + row * D);
    typename Traits::Raw* rov = reinterpret_cast<typename Traits::Raw*>(res_out + row * D);
    typename Traits::Raw* nv = reinterpret_cast<typename Traits::Raw*>(normed + row * D);
    float cached[kVecs][kElems];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int64_t i = tid + static_cast<int64_t>(j) * kThreads;
      if (i < nvec) {
        float xf[kElems];
        float rf[kElems];
        Traits::Unpack(xv[i], xf);
        Traits::Unpack(rv[i], rf);
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          const float v = xf[k] + rf[k];
          cached[j][k] = v;
          sum += v * v;
        }
        rov[i] = Traits::Pack(cached[j]);
      }
    }
    const float total = BlockReduceSum<kThreads>(sum, shared);
    const float inv = rsqrtf(total / static_cast<float>(D) + eps);
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int64_t i = tid + static_cast<int64_t>(j) * kThreads;
      if (i < nvec) {
        float wf[kElems];
        Traits::Unpack(wv[i], wf);
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          cached[j][k] = cached[j][k] * inv * wf[k];
        }
        nv[i] = Traits::Pack(cached[j]);
      }
    }
  }
}

// Fallback for very large hidden sizes: 128-bit vectorized, two global passes.
template <typename T, int kThreads>
__global__ void FusedAddRmsnormVecPassKernel(const T* __restrict__ x,
                                             const T* __restrict__ residual,
                                             const T* __restrict__ weight, T* __restrict__ normed,
                                             T* __restrict__ res_out, int64_t rows, int64_t D,
                                             float eps) {
  using Traits = RowVecTraits<T>;
  constexpr int kElems = Traits::kElems;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  const int64_t nvec = D / kElems;
  const typename Traits::Raw* wv = reinterpret_cast<const typename Traits::Raw*>(weight);
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(x + row * D);
    const typename Traits::Raw* rv =
        reinterpret_cast<const typename Traits::Raw*>(residual + row * D);
    typename Traits::Raw* rov = reinterpret_cast<typename Traits::Raw*>(res_out + row * D);
    typename Traits::Raw* nv = reinterpret_cast<typename Traits::Raw*>(normed + row * D);
    float sum = 0.0f;
    for (int64_t i = tid; i < nvec; i += kThreads) {
      float xf[kElems];
      float rf[kElems];
      Traits::Unpack(xv[i], xf);
      Traits::Unpack(rv[i], rf);
#pragma unroll
      for (int k = 0; k < kElems; ++k) {
        xf[k] += rf[k];
        sum += xf[k] * xf[k];
      }
      rov[i] = Traits::Pack(xf);
    }
    const float total = BlockReduceSum<kThreads>(sum, shared);
    const float inv = rsqrtf(total / static_cast<float>(D) + eps);
    for (int64_t i = tid; i < nvec; i += kThreads) {
      float xf[kElems];
      float rf[kElems];
      float wf[kElems];
      Traits::Unpack(xv[i], xf);
      Traits::Unpack(rv[i], rf);
      Traits::Unpack(wv[i], wf);
#pragma unroll
      for (int k = 0; k < kElems; ++k) {
        xf[k] = (xf[k] + rf[k]) * inv * wf[k];
      }
      nv[i] = Traits::Pack(xf);
    }
  }
}

template <typename T, int kThreads>
__global__ void FusedAddRmsnormScalarKernel(const T* __restrict__ x,
                                            const T* __restrict__ residual,
                                            const T* __restrict__ weight, T* __restrict__ normed,
                                            T* __restrict__ res_out, int64_t rows, int64_t D,
                                            float eps) {
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const T* xr = x + row * D;
    const T* rr = residual + row * D;
    T* ro = res_out + row * D;
    T* nr = normed + row * D;
    float sum = 0.0f;
    for (int64_t d = tid; d < D; d += kThreads) {
      const float v = static_cast<float>(xr[d]) + static_cast<float>(rr[d]);
      ro[d] = static_cast<T>(v);
      sum += v * v;
    }
    const float total = BlockReduceSum<kThreads>(sum, shared);
    const float inv = rsqrtf(total / static_cast<float>(D) + eps);
    for (int64_t d = tid; d < D; d += kThreads) {
      const float v = static_cast<float>(xr[d]) + static_cast<float>(rr[d]);
      nr[d] = static_cast<T>(v * inv * static_cast<float>(weight[d]));
    }
  }
}

template <typename T>
void LaunchFusedAddRmsnormCuda(const T* x, const T* residual, const T* weight, T* normed,
                               T* res_out, int64_t rows, int64_t D, float eps,
                               cudaStream_t stream) {
  constexpr int64_t kMaxBlocks = 65535;
  const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
  if constexpr (!std::is_same_v<T, double>) {
    using Traits = RowVecTraits<T>;
    constexpr int kElems = Traits::kElems;
    const bool vectorized = D % kElems == 0 && IsAligned16(x) && IsAligned16(residual) &&
                            IsAligned16(weight) && IsAligned16(normed) && IsAligned16(res_out);
    if (vectorized) {
      const int64_t nvec = D / kElems;
      if (nvec <= 32) {
        FusedAddRmsnormVecKernel<T, 32, 1><<<blocks, 32, 0, stream>>>(
            x, residual, weight, normed, res_out, rows, D, eps);
      } else if (nvec <= 64) {
        FusedAddRmsnormVecKernel<T, 64, 1><<<blocks, 64, 0, stream>>>(
            x, residual, weight, normed, res_out, rows, D, eps);
      } else if (nvec <= 128) {
        FusedAddRmsnormVecKernel<T, 128, 1><<<blocks, 128, 0, stream>>>(
            x, residual, weight, normed, res_out, rows, D, eps);
      } else if (nvec <= 256) {
        FusedAddRmsnormVecKernel<T, 256, 1><<<blocks, 256, 0, stream>>>(
            x, residual, weight, normed, res_out, rows, D, eps);
      } else if (nvec <= 512) {
        FusedAddRmsnormVecKernel<T, 256, 2><<<blocks, 256, 0, stream>>>(
            x, residual, weight, normed, res_out, rows, D, eps);
      } else if (nvec <= 1024) {
        FusedAddRmsnormVecKernel<T, 256, 4><<<blocks, 256, 0, stream>>>(
            x, residual, weight, normed, res_out, rows, D, eps);
      } else if (nvec <= 2048) {
        FusedAddRmsnormVecKernel<T, 256, 8><<<blocks, 256, 0, stream>>>(
            x, residual, weight, normed, res_out, rows, D, eps);
      } else {
        FusedAddRmsnormVecPassKernel<T, 256><<<blocks, 256, 0, stream>>>(
            x, residual, weight, normed, res_out, rows, D, eps);
      }
      return;
    }
  }
  if (D <= 32) {
    FusedAddRmsnormScalarKernel<T, 32><<<blocks, 32, 0, stream>>>(
        x, residual, weight, normed, res_out, rows, D, eps);
  } else if (D <= 64) {
    FusedAddRmsnormScalarKernel<T, 64><<<blocks, 64, 0, stream>>>(
        x, residual, weight, normed, res_out, rows, D, eps);
  } else if (D <= 128) {
    FusedAddRmsnormScalarKernel<T, 128><<<blocks, 128, 0, stream>>>(
        x, residual, weight, normed, res_out, rows, D, eps);
  } else {
    FusedAddRmsnormScalarKernel<T, 256><<<blocks, 256, 0, stream>>>(
        x, residual, weight, normed, res_out, rows, D, eps);
  }
}

// fused_qk_norm_rope fast path: full rotary (R == D), one thread per rotary
// pair. Each thread caches its two input elements in registers so q/k are read
// once, and the block shrinks to the rotary pair count so no threads are idle.
template <typename T, int kThreads, int kPairs>
__global__ void FusedQkNormRopeFullKernel(const T* __restrict__ q, const T* __restrict__ k,
                                          const T* __restrict__ q_weight,
                                          const T* __restrict__ k_weight,
                                          const float* __restrict__ cos_sin_cache,
                                          const void* __restrict__ positions, bool pos64,
                                          T* __restrict__ q_out, T* __restrict__ k_out,
                                          int64_t num_tokens, int64_t Hq, int64_t Hk, int64_t D,
                                          float eps, bool neox) {
  __shared__ float shared[kThreads / 32];
  const int64_t t = blockIdx.x;
  const int64_t h = blockIdx.y;
  if (t >= num_tokens || h >= Hq + Hk) {
    return;
  }
  const bool is_q = h < Hq;
  const int64_t local = is_q ? h : h - Hq;
  const int64_t heads = is_q ? Hq : Hk;
  const int64_t base = (t * heads + local) * D;
  const T* x = (is_q ? q : k) + base;
  T* out = (is_q ? q_out : k_out) + base;
  const T* w = is_q ? q_weight : k_weight;
  const int64_t half = D / 2;
  const int tid = threadIdx.x;

  float x1[kPairs];
  float x2[kPairs];
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kPairs; ++j) {
    const int64_t p = tid + static_cast<int64_t>(j) * kThreads;
    if (p < half) {
      const int64_t i1 = neox ? p : 2 * p;
      const int64_t i2 = neox ? p + half : 2 * p + 1;
      x1[j] = static_cast<float>(x[i1]);
      x2[j] = static_cast<float>(x[i2]);
      sum += x1[j] * x1[j] + x2[j] * x2[j];
    }
  }
  const float total = BlockReduceSum<kThreads>(sum, shared);
  const float inv = rsqrtf(total / static_cast<float>(D) + eps);

  const int64_t pos = pos64 ? reinterpret_cast<const int64_t*>(positions)[t]
                            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(positions)[t]);
  const float* crow = cos_sin_cache + pos * D;
#pragma unroll
  for (int j = 0; j < kPairs; ++j) {
    const int64_t p = tid + static_cast<int64_t>(j) * kThreads;
    if (p < half) {
      const int64_t i1 = neox ? p : 2 * p;
      const int64_t i2 = neox ? p + half : 2 * p + 1;
      const float n1 = RoundNorm<T>(x1[j] * inv * static_cast<float>(w[i1]));
      const float n2 = RoundNorm<T>(x2[j] * inv * static_cast<float>(w[i2]));
      const float c = crow[p];
      const float s = crow[half + p];
      out[i1] = static_cast<T>(n1 * c - n2 * s);
      out[i2] = static_cast<T>(n2 * c + n1 * s);
    }
  }
}

// General fused_qk_norm_rope path: partial rotary (R < D) or large rotary dims.
template <typename T, int kThreads>
__global__ void FusedQkNormRopeKernel(const T* __restrict__ q, const T* __restrict__ k,
                                      const T* __restrict__ q_weight,
                                      const T* __restrict__ k_weight,
                                      const float* __restrict__ cos_sin_cache,
                                      const void* __restrict__ positions, bool pos64,
                                      T* __restrict__ q_out, T* __restrict__ k_out,
                                      int64_t num_tokens, int64_t Hq, int64_t Hk, int64_t D,
                                      int64_t R, float eps, bool neox) {
  __shared__ float shared[kThreads / 32];
  const int64_t t = blockIdx.x;
  const int64_t h = blockIdx.y;
  if (t >= num_tokens || h >= Hq + Hk) {
    return;
  }
  const bool is_q = h < Hq;
  const int64_t local = is_q ? h : h - Hq;
  const int64_t heads = is_q ? Hq : Hk;
  const int64_t base = (t * heads + local) * D;
  const T* x = (is_q ? q : k) + base;
  T* out = (is_q ? q_out : k_out) + base;
  const T* w = is_q ? q_weight : k_weight;

  float sum = 0.0f;
  for (int64_t d = threadIdx.x; d < D; d += kThreads) {
    const float v = static_cast<float>(x[d]);
    sum += v * v;
  }
  const float total = BlockReduceSum<kThreads>(sum, shared);
  const float inv = rsqrtf(total / static_cast<float>(D) + eps);

  const int64_t pos = pos64 ? reinterpret_cast<const int64_t*>(positions)[t]
                            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(positions)[t]);
  const float* crow = cos_sin_cache + pos * R;
  const int64_t half = R / 2;
  for (int64_t p = threadIdx.x; p < half; p += kThreads) {
    const int64_t i1 = neox ? p : 2 * p;
    const int64_t i2 = neox ? p + half : 2 * p + 1;
    const float n1 = RoundNorm<T>(static_cast<float>(x[i1]) * inv * static_cast<float>(w[i1]));
    const float n2 = RoundNorm<T>(static_cast<float>(x[i2]) * inv * static_cast<float>(w[i2]));
    const float c = crow[p];
    const float s = crow[half + p];
    out[i1] = static_cast<T>(n1 * c - n2 * s);
    out[i2] = static_cast<T>(n2 * c + n1 * s);
  }
  for (int64_t d = R + threadIdx.x; d < D; d += kThreads) {
    out[d] = static_cast<T>(
        RoundNorm<T>(static_cast<float>(x[d]) * inv * static_cast<float>(w[d])));
  }
}

template <typename T>
void LaunchFusedQkNormRopeCuda(const T* q, const T* k, const T* q_weight, const T* k_weight,
                               const float* cos_sin_cache, const void* positions, bool pos64,
                               T* q_out, T* k_out, int64_t Tn, int64_t Hq, int64_t Hk,
                               int64_t D, int64_t R, float eps, bool neox,
                               cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned int>(Tn), static_cast<unsigned int>(Hq + Hk));
  const int64_t half = R / 2;
  if (R == D && half <= 256 * 8) {
    if (half <= 32) {
      FusedQkNormRopeFullKernel<T, 32, 1><<<grid, 32, 0, stream>>>(
          q, k, q_weight, k_weight, cos_sin_cache, positions, pos64, q_out, k_out, Tn, Hq, Hk, D,
          eps, neox);
    } else if (half <= 64) {
      FusedQkNormRopeFullKernel<T, 64, 1><<<grid, 64, 0, stream>>>(
          q, k, q_weight, k_weight, cos_sin_cache, positions, pos64, q_out, k_out, Tn, Hq, Hk, D,
          eps, neox);
    } else if (half <= 128) {
      FusedQkNormRopeFullKernel<T, 128, 1><<<grid, 128, 0, stream>>>(
          q, k, q_weight, k_weight, cos_sin_cache, positions, pos64, q_out, k_out, Tn, Hq, Hk, D,
          eps, neox);
    } else if (half <= 256) {
      FusedQkNormRopeFullKernel<T, 256, 1><<<grid, 256, 0, stream>>>(
          q, k, q_weight, k_weight, cos_sin_cache, positions, pos64, q_out, k_out, Tn, Hq, Hk, D,
          eps, neox);
    } else if (half <= 512) {
      FusedQkNormRopeFullKernel<T, 256, 2><<<grid, 256, 0, stream>>>(
          q, k, q_weight, k_weight, cos_sin_cache, positions, pos64, q_out, k_out, Tn, Hq, Hk, D,
          eps, neox);
    } else if (half <= 1024) {
      FusedQkNormRopeFullKernel<T, 256, 4><<<grid, 256, 0, stream>>>(
          q, k, q_weight, k_weight, cos_sin_cache, positions, pos64, q_out, k_out, Tn, Hq, Hk, D,
          eps, neox);
    } else {
      FusedQkNormRopeFullKernel<T, 256, 8><<<grid, 256, 0, stream>>>(
          q, k, q_weight, k_weight, cos_sin_cache, positions, pos64, q_out, k_out, Tn, Hq, Hk, D,
          eps, neox);
    }
    return;
  }
  if (D <= 32) {
    FusedQkNormRopeKernel<T, 32><<<grid, 32, 0, stream>>>(
        q, k, q_weight, k_weight, cos_sin_cache, positions, pos64, q_out, k_out, Tn, Hq, Hk, D, R,
        eps, neox);
  } else if (D <= 64) {
    FusedQkNormRopeKernel<T, 64><<<grid, 64, 0, stream>>>(
        q, k, q_weight, k_weight, cos_sin_cache, positions, pos64, q_out, k_out, Tn, Hq, Hk, D, R,
        eps, neox);
  } else if (D <= 128) {
    FusedQkNormRopeKernel<T, 128><<<grid, 128, 0, stream>>>(
        q, k, q_weight, k_weight, cos_sin_cache, positions, pos64, q_out, k_out, Tn, Hq, Hk, D, R,
        eps, neox);
  } else {
    FusedQkNormRopeKernel<T, 256><<<grid, 256, 0, stream>>>(
        q, k, q_weight, k_weight, cos_sin_cache, positions, pos64, q_out, k_out, Tn, Hq, Hk, D, R,
        eps, neox);
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> FusedAddRmsnorm(const torch::Tensor& x,
                                                         const torch::Tensor& residual,
                                                         const torch::Tensor& weight,
                                                         double eps) {
  TORCH_CHECK(x.is_cuda() || x.is_cpu(), "tinyops.fused_add_rmsnorm: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kDouble,
              "tinyops.fused_add_rmsnorm: unsupported dtype ", x.scalar_type());
  TORCH_CHECK(x.is_contiguous(), "tinyops.fused_add_rmsnorm: x must be contiguous");
  TORCH_CHECK(residual.is_contiguous(), "tinyops.fused_add_rmsnorm: residual must be contiguous");
  TORCH_CHECK(x.dim() >= 1, "tinyops.fused_add_rmsnorm: x must have at least 1 dim");
  TORCH_CHECK(residual.sizes() == x.sizes(), "tinyops.fused_add_rmsnorm: residual shape ",
              residual.sizes(), " does not match x shape ", x.sizes());
  TORCH_CHECK(residual.scalar_type() == x.scalar_type(),
              "tinyops.fused_add_rmsnorm: residual dtype must match x dtype");
  TORCH_CHECK(residual.device() == x.device(),
              "tinyops.fused_add_rmsnorm: residual must be on the same device as x");
  const int64_t D = x.size(-1);
  TORCH_CHECK(D > 0, "tinyops.fused_add_rmsnorm: hidden size must be positive");
  TORCH_CHECK(weight.is_contiguous(), "tinyops.fused_add_rmsnorm: weight must be contiguous");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == D,
              "tinyops.fused_add_rmsnorm: weight must have shape (", D, ",), got ", weight.sizes());
  TORCH_CHECK(weight.scalar_type() == x.scalar_type(),
              "tinyops.fused_add_rmsnorm: weight dtype must match x dtype");
  TORCH_CHECK(weight.device() == x.device(),
              "tinyops.fused_add_rmsnorm: weight must be on the same device as x");
  TORCH_CHECK(eps >= 0.0, "tinyops.fused_add_rmsnorm: eps must be non-negative, got ", eps);

  auto normed = torch::empty_like(x);
  auto res_out = torch::empty_like(x);
  const int64_t rows = x.numel() / D;
  if (rows == 0) {
    return {normed, res_out};
  }
  const float feps = static_cast<float>(eps);
  if (x.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "fused_add_rmsnorm_cpu", [&] {
          FusedAddRmsnormCpu<scalar_t>(x.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
                                       weight.data_ptr<scalar_t>(), normed.data_ptr<scalar_t>(),
                                       res_out.data_ptr<scalar_t>(), rows, D, feps);
        });
  } else {
    c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "fused_add_rmsnorm_cuda", [&] {
          LaunchFusedAddRmsnormCuda<scalar_t>(
              x.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
              normed.data_ptr<scalar_t>(), res_out.data_ptr<scalar_t>(), rows, D, feps, stream);
          TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
        });
  }
  return {normed, res_out};
}

std::tuple<torch::Tensor, torch::Tensor> FusedQkNormRope(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& q_weight,
    const torch::Tensor& k_weight, const torch::Tensor& cos_sin_cache,
    const torch::Tensor& positions, double eps, bool is_neox_style, int64_t rotary_dim) {
  TORCH_CHECK(q.is_cuda() || q.is_cpu(), "tinyops.fused_qk_norm_rope: expected a CPU or CUDA tensor, got device ", q.device());
  TORCH_CHECK(q.scalar_type() == at::kFloat || q.scalar_type() == at::kHalf ||
                  q.scalar_type() == at::kBFloat16 || q.scalar_type() == at::kDouble,
              "tinyops.fused_qk_norm_rope: unsupported dtype ", q.scalar_type());
  TORCH_CHECK(q.is_contiguous(), "tinyops.fused_qk_norm_rope: q must be contiguous");
  TORCH_CHECK(k.is_contiguous(), "tinyops.fused_qk_norm_rope: k must be contiguous");
  TORCH_CHECK(q.dim() == 3, "tinyops.fused_qk_norm_rope: q must be 3-D (T, Hq, D), got ", q.sizes());
  TORCH_CHECK(k.dim() == 3, "tinyops.fused_qk_norm_rope: k must be 3-D (T, Hk, D), got ", k.sizes());
  TORCH_CHECK(k.scalar_type() == q.scalar_type(),
              "tinyops.fused_qk_norm_rope: k dtype must match q dtype");
  TORCH_CHECK(k.device() == q.device(),
              "tinyops.fused_qk_norm_rope: k must be on the same device as q");
  const int64_t T = q.size(0);
  const int64_t Hq = q.size(1);
  const int64_t Hk = k.size(1);
  const int64_t D = q.size(2);
  TORCH_CHECK(k.size(0) == T, "tinyops.fused_qk_norm_rope: k tokens (", k.size(0),
              ") must match q tokens (", T, ")");
  TORCH_CHECK(k.size(2) == D, "tinyops.fused_qk_norm_rope: k head_dim (", k.size(2),
              ") must match q head_dim (", D, ")");
  TORCH_CHECK(D > 0, "tinyops.fused_qk_norm_rope: head_dim must be positive");
  TORCH_CHECK(q_weight.is_contiguous() && k_weight.is_contiguous(),
              "tinyops.fused_qk_norm_rope: q_weight and k_weight must be contiguous");
  TORCH_CHECK(q_weight.dim() == 1 && q_weight.size(0) == D,
              "tinyops.fused_qk_norm_rope: q_weight must have shape (", D, ",), got ", q_weight.sizes());
  TORCH_CHECK(k_weight.dim() == 1 && k_weight.size(0) == D,
              "tinyops.fused_qk_norm_rope: k_weight must have shape (", D, ",), got ", k_weight.sizes());
  TORCH_CHECK(q_weight.scalar_type() == q.scalar_type() && k_weight.scalar_type() == q.scalar_type(),
              "tinyops.fused_qk_norm_rope: q_weight and k_weight must have q's dtype");
  TORCH_CHECK(q_weight.device() == q.device() && k_weight.device() == q.device(),
              "tinyops.fused_qk_norm_rope: q_weight and k_weight must be on q's device");
  TORCH_CHECK(cos_sin_cache.is_contiguous(), "tinyops.fused_qk_norm_rope: cos_sin_cache must be contiguous");
  TORCH_CHECK(cos_sin_cache.scalar_type() == at::kFloat,
              "tinyops.fused_qk_norm_rope: cos_sin_cache must be float32");
  TORCH_CHECK(cos_sin_cache.dim() == 2,
              "tinyops.fused_qk_norm_rope: cos_sin_cache must be 2-D (cap, rotary_dim), got ",
              cos_sin_cache.sizes());
  TORCH_CHECK(rotary_dim > 0 && rotary_dim <= D,
              "tinyops.fused_qk_norm_rope: rotary_dim must be in (0, head_dim], got ", rotary_dim);
  TORCH_CHECK(rotary_dim % 2 == 0,
              "tinyops.fused_qk_norm_rope: rotary_dim must be even, got ", rotary_dim);
  TORCH_CHECK(cos_sin_cache.size(1) == rotary_dim,
              "tinyops.fused_qk_norm_rope: cos_sin_cache.size(1) (", cos_sin_cache.size(1),
              ") must equal rotary_dim (", rotary_dim, ")");
  TORCH_CHECK(cos_sin_cache.device() == q.device(),
              "tinyops.fused_qk_norm_rope: cos_sin_cache must be on q's device");
  TORCH_CHECK(positions.is_contiguous(), "tinyops.fused_qk_norm_rope: positions must be contiguous");
  TORCH_CHECK(positions.dim() == 1 && positions.size(0) == T,
              "tinyops.fused_qk_norm_rope: positions must have shape (", T, ",), got ", positions.sizes());
  TORCH_CHECK(positions.scalar_type() == at::kLong || positions.scalar_type() == at::kInt,
              "tinyops.fused_qk_norm_rope: positions must be int32 or int64, got ", positions.scalar_type());
  TORCH_CHECK(positions.device() == q.device(),
              "tinyops.fused_qk_norm_rope: positions must be on q's device");
  TORCH_CHECK(eps >= 0.0, "tinyops.fused_qk_norm_rope: eps must be non-negative, got ", eps);

  auto q_out = torch::empty_like(q);
  auto k_out = torch::empty_like(k);
  if (T == 0 || (Hq + Hk) == 0) {
    return {q_out, k_out};
  }
  const float feps = static_cast<float>(eps);
  const bool pos64 = positions.scalar_type() == at::kLong;
  if (q.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, q.scalar_type(), "fused_qk_norm_rope_cpu", [&] {
          FusedQkNormRopeCpu<scalar_t>(
              q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), q_weight.data_ptr<scalar_t>(),
              k_weight.data_ptr<scalar_t>(), cos_sin_cache.data_ptr<float>(), positions.data_ptr(),
              pos64, q_out.data_ptr<scalar_t>(), k_out.data_ptr<scalar_t>(), T, Hq, Hk, D,
              rotary_dim, feps, is_neox_style);
        });
  } else {
    c10::cuda::CUDAGuard guard(q.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, q.scalar_type(), "fused_qk_norm_rope_cuda", [&] {
          LaunchFusedQkNormRopeCuda<scalar_t>(
              q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), q_weight.data_ptr<scalar_t>(),
              k_weight.data_ptr<scalar_t>(), cos_sin_cache.data_ptr<float>(), positions.data_ptr(),
              pos64, q_out.data_ptr<scalar_t>(), k_out.data_ptr<scalar_t>(), T, Hq, Hk, D,
              rotary_dim, feps, is_neox_style, stream);
          TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
        });
  }
  return {q_out, k_out};
}

}  // namespace tinyops
