// Copyright (c) 2026 tinyops contributors.
// SPDX-License-Identifier: MIT
//
// \file tinyops/ops/merge_state.cu
// \brief Merge partial attention (V, S) states (flashinfer base-2 LSE semantics).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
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

constexpr float kNegInf = -std::numeric_limits<float>::infinity();

template <typename T>
void MergeStateCpu(const T* v_a, const float* s_a, const T* v_b, const float* s_b, T* v_out,
                   float* s_out, int64_t rows, int64_t heads, int64_t dim) {
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t h = 0; h < heads; ++h) {
      const int64_t sh = r * heads + h;
      const float sa = s_a[sh];
      const float sb = s_b[sh];
      const float m = std::max(sa, sb);
      float ea = 0.0f;
      float eb = 0.0f;
      if (m > kNegInf) {
        if (sa > kNegInf) {
          ea = static_cast<float>(std::exp2(static_cast<double>(sa) - m));
        }
        if (sb > kNegInf) {
          eb = static_cast<float>(std::exp2(static_cast<double>(sb) - m));
        }
      }
      const float denom = ea + eb;
      const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
      s_out[sh] = denom > 0.0f ? m + static_cast<float>(std::log2(static_cast<double>(denom)))
                               : kNegInf;
      const int64_t base = sh * dim;
      for (int64_t d = 0; d < dim; ++d) {
        const float va = static_cast<float>(v_a[base + d]);
        const float vb = static_cast<float>(v_b[base + d]);
        v_out[base + d] = static_cast<T>((va * ea + vb * eb) * inv);
      }
    }
  }
}

template <typename T>
__global__ void MergeStateKernel(const T* __restrict__ v_a, const float* __restrict__ s_a,
                                 const T* __restrict__ v_b, const float* __restrict__ s_b,
                                 T* __restrict__ v_out, float* __restrict__ s_out,
                                 int64_t rows, int64_t heads, int64_t dim) {
  const int64_t block = static_cast<int64_t>(blockIdx.x);
  const int64_t sh = block;
  if (sh >= rows * heads) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const float sa = s_a[sh];
  const float sb = s_b[sh];
  const float m = fmaxf(sa, sb);
  float ea = 0.0f;
  float eb = 0.0f;
  if (m > kNegInf) {
    if (sa > kNegInf) {
      ea = exp2f(sa - m);
    }
    if (sb > kNegInf) {
      eb = exp2f(sb - m);
    }
  }
  const float denom = ea + eb;
  const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
  if (tid == 0) {
    s_out[sh] = denom > 0.0f ? m + log2f(denom) : kNegInf;
  }
  const int64_t base = sh * dim;
  for (int64_t d = tid; d < dim; d += blockDim.x) {
    const float va = static_cast<float>(v_a[base + d]);
    const float vb = static_cast<float>(v_b[base + d]);
    v_out[base + d] = static_cast<T>((va * ea + vb * eb) * inv);
  }
}

template <typename T>
__global__ void MergeStateInPlaceKernel(T* __restrict__ v, float* __restrict__ s,
                                        const T* __restrict__ v_other,
                                        const float* __restrict__ s_other,
                                        const void* __restrict__ mask, bool has_mask,
                                        bool mask64, bool mask_bool, int64_t rows, int64_t heads,
                                        int64_t dim) {
  const int64_t sh = static_cast<int64_t>(blockIdx.x);
  if (sh >= rows * heads) {
    return;
  }
  const int64_t r = sh / heads;
  if (has_mask) {
    const int64_t mv = mask_bool ? static_cast<const uint8_t*>(mask)[r]
                                 : (mask64 ? static_cast<const int64_t*>(mask)[r]
                                           : static_cast<const int32_t*>(mask)[r]);
    if (mv == 0) {
      return;
    }
  }
  const int tid = static_cast<int>(threadIdx.x);
  const float sa = s[sh];
  const float sb = s_other[sh];
  const float m = fmaxf(sa, sb);
  float ea = 0.0f;
  float eb = 0.0f;
  if (m > kNegInf) {
    if (sa > kNegInf) {
      ea = exp2f(sa - m);
    }
    if (sb > kNegInf) {
      eb = exp2f(sb - m);
    }
  }
  const float denom = ea + eb;
  const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
  if (tid == 0) {
    s[sh] = denom > 0.0f ? m + log2f(denom) : kNegInf;
  }
  const int64_t base = sh * dim;
  for (int64_t d = tid; d < dim; d += blockDim.x) {
    const float va = static_cast<float>(v[base + d]);
    const float vb = static_cast<float>(v_other[base + d]);
    v[base + d] = static_cast<T>((va * ea + vb * eb) * inv);
  }
}

template <typename T>
__global__ void MergeStatesKernel(const T* __restrict__ v, const float* __restrict__ s,
                                  T* __restrict__ v_out, float* __restrict__ s_out,
                                  int64_t rows, int64_t num_states, int64_t heads, int64_t dim) {
  const int64_t sh = static_cast<int64_t>(blockIdx.x);
  if (sh >= rows * heads) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t r = sh / heads;
  const int64_t h = sh % heads;
  for (int64_t d = tid; d < dim; d += blockDim.x) {
    float acc = 0.0f;
    float m = kNegInf;
    float denom = 0.0f;
    for (int64_t k = 0; k < num_states; ++k) {
      const int64_t sk = (r * num_states + k) * heads + h;
      const float s_k = s[sk];
      const float m_new = fmaxf(m, s_k);
      float ea = 0.0f;
      float eb = 0.0f;
      if (m_new > kNegInf) {
        if (m > kNegInf) {
          ea = exp2f(m - m_new);
        }
        if (s_k > kNegInf) {
          eb = exp2f(s_k - m_new);
        }
      }
      const float v_k = static_cast<float>(v[sk * dim + d]);
      acc = acc * ea + v_k * eb;
      denom = denom * ea + eb;
      m = m_new;
    }
    const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
    v_out[sh * dim + d] = static_cast<T>(acc * inv);
    if (d == tid && tid == 0) {
      s_out[sh] = denom > 0.0f ? m + log2f(denom) : kNegInf;
    }
  }
  if (dim == 0 && tid == 0) {
    s_out[sh] = kNegInf;
  }
}

// 128-bit vectorized merge kernels: the per-row weights are scalar, so the
// elementwise loop over ``dim`` is a pure streaming pass.
template <typename T, int kThreads>
__global__ void MergeStateVecKernel(const T* __restrict__ v_a, const float* __restrict__ s_a,
                                    const T* __restrict__ v_b, const float* __restrict__ s_b,
                                    T* __restrict__ v_out, float* __restrict__ s_out,
                                    int64_t rows, int64_t heads, int64_t dim) {
  using Traits = RowVecTraits<T>;
  constexpr int kElems = Traits::kElems;
  const int64_t sh = static_cast<int64_t>(blockIdx.x);
  if (sh >= rows * heads) {
    return;
  }
  const float sa = s_a[sh];
  const float sb = s_b[sh];
  const float m = fmaxf(sa, sb);
  float ea = 0.0f;
  float eb = 0.0f;
  if (m > kNegInf) {
    if (sa > kNegInf) {
      ea = exp2f(sa - m);
    }
    if (sb > kNegInf) {
      eb = exp2f(sb - m);
    }
  }
  const float denom = ea + eb;
  const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
  if (threadIdx.x == 0) {
    s_out[sh] = denom > 0.0f ? m + log2f(denom) : kNegInf;
  }
  const int64_t nvec = dim / kElems;
  const int64_t base = sh * dim;
  const typename Traits::Raw* av = reinterpret_cast<const typename Traits::Raw*>(v_a + base);
  const typename Traits::Raw* bv = reinterpret_cast<const typename Traits::Raw*>(v_b + base);
  typename Traits::Raw* ov = reinterpret_cast<typename Traits::Raw*>(v_out + base);
  for (int64_t i = threadIdx.x; i < nvec; i += kThreads) {
    float fa[kElems];
    float fb[kElems];
    Traits::Unpack(av[i], fa);
    Traits::Unpack(bv[i], fb);
#pragma unroll
    for (int k = 0; k < kElems; ++k) {
      fa[k] = (fa[k] * ea + fb[k] * eb) * inv;
    }
    ov[i] = Traits::Pack(fa);
  }
}

template <typename T, int kThreads>
__global__ void MergeStateInPlaceVecKernel(T* __restrict__ v, float* __restrict__ s,
                                           const T* __restrict__ v_other,
                                           const float* __restrict__ s_other,
                                           const void* __restrict__ mask, bool has_mask,
                                           bool mask64, bool mask_bool, int64_t rows,
                                           int64_t heads, int64_t dim) {
  using Traits = RowVecTraits<T>;
  constexpr int kElems = Traits::kElems;
  const int64_t sh = static_cast<int64_t>(blockIdx.x);
  if (sh >= rows * heads) {
    return;
  }
  const int64_t r = sh / heads;
  if (has_mask) {
    const int64_t mv = mask_bool ? static_cast<const uint8_t*>(mask)[r]
                                 : (mask64 ? static_cast<const int64_t*>(mask)[r]
                                           : static_cast<const int32_t*>(mask)[r]);
    if (mv == 0) {
      return;
    }
  }
  const float sa = s[sh];
  const float sb = s_other[sh];
  const float m = fmaxf(sa, sb);
  float ea = 0.0f;
  float eb = 0.0f;
  if (m > kNegInf) {
    if (sa > kNegInf) {
      ea = exp2f(sa - m);
    }
    if (sb > kNegInf) {
      eb = exp2f(sb - m);
    }
  }
  const float denom = ea + eb;
  const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
  if (threadIdx.x == 0) {
    s[sh] = denom > 0.0f ? m + log2f(denom) : kNegInf;
  }
  const int64_t nvec = dim / kElems;
  const int64_t base = sh * dim;
  typename Traits::Raw* av = reinterpret_cast<typename Traits::Raw*>(v + base);
  const typename Traits::Raw* bv =
      reinterpret_cast<const typename Traits::Raw*>(v_other + base);
  for (int64_t i = threadIdx.x; i < nvec; i += kThreads) {
    float fa[kElems];
    float fb[kElems];
    Traits::Unpack(av[i], fa);
    Traits::Unpack(bv[i], fb);
#pragma unroll
    for (int k = 0; k < kElems; ++k) {
      fa[k] = (fa[k] * ea + fb[k] * eb) * inv;
    }
    av[i] = Traits::Pack(fa);
  }
}

// Weights exp2(s_k - max) do not depend on ``dim``: compute them once per row
// into shared memory (sw[num_states] = 1 / denom) instead of per element.
template <typename T, int kThreads>
__global__ void MergeStatesVecKernel(const T* __restrict__ v, const float* __restrict__ s,
                                     T* __restrict__ v_out, float* __restrict__ s_out,
                                     int64_t rows, int64_t num_states, int64_t heads,
                                     int64_t dim) {
  using Traits = RowVecTraits<T>;
  constexpr int kElems = Traits::kElems;
  extern __shared__ float sw[];
  const int64_t sh = static_cast<int64_t>(blockIdx.x);
  if (sh >= rows * heads) {
    return;
  }
  const int64_t r = sh / heads;
  const int64_t h = sh % heads;
  if (threadIdx.x == 0) {
    float M = kNegInf;
    for (int64_t k = 0; k < num_states; ++k) {
      M = fmaxf(M, s[(r * num_states + k) * heads + h]);
    }
    float denom = 0.0f;
    for (int64_t k = 0; k < num_states; ++k) {
      const float s_k = s[(r * num_states + k) * heads + h];
      const float e = (s_k > kNegInf && M > kNegInf) ? exp2f(s_k - M) : 0.0f;
      sw[k] = e;
      denom += e;
    }
    sw[num_states] = denom > 0.0f ? 1.0f / denom : 0.0f;
    s_out[sh] = denom > 0.0f ? M + log2f(denom) : kNegInf;
  }
  __syncthreads();
  const float inv = sw[num_states];
  const int64_t nvec = dim / kElems;
  const int64_t base = sh * dim;
  typename Traits::Raw* ov = reinterpret_cast<typename Traits::Raw*>(v_out + base);
  for (int64_t i = threadIdx.x; i < nvec; i += kThreads) {
    float acc[kElems];
#pragma unroll
    for (int j = 0; j < kElems; ++j) {
      acc[j] = 0.0f;
    }
    for (int64_t k = 0; k < num_states; ++k) {
      const int64_t sk = (r * num_states + k) * heads + h;
      const typename Traits::Raw* vv =
          reinterpret_cast<const typename Traits::Raw*>(v + sk * dim);
      float fv[kElems];
      Traits::Unpack(vv[i], fv);
      const float w = sw[k];
#pragma unroll
      for (int j = 0; j < kElems; ++j) {
        acc[j] += w * fv[j];
      }
    }
#pragma unroll
    for (int j = 0; j < kElems; ++j) {
      acc[j] *= inv;
    }
    ov[i] = Traits::Pack(acc);
  }
}

template <typename T>
void MergeStatesCpu(const T* v, const float* s, T* v_out, float* s_out, int64_t rows,
                    int64_t num_states, int64_t heads, int64_t dim) {
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t h = 0; h < heads; ++h) {
      const int64_t sh = r * heads + h;
      for (int64_t d = 0; d < dim; ++d) {
        double acc = 0.0;
        float m = kNegInf;
        double denom = 0.0;
        for (int64_t k = 0; k < num_states; ++k) {
          const int64_t sk = (r * num_states + k) * heads + h;
          const float s_k = s[sk];
          const float m_new = std::max(m, s_k);
          double ea = 0.0;
          double eb = 0.0;
          if (m_new > kNegInf) {
            if (m > kNegInf) {
              ea = std::exp2(static_cast<double>(m) - m_new);
            }
            if (s_k > kNegInf) {
              eb = std::exp2(static_cast<double>(s_k) - m_new);
            }
          }
          const double v_k = static_cast<double>(static_cast<float>(v[sk * dim + d]));
          acc = acc * ea + v_k * eb;
          denom = denom * ea + eb;
          m = m_new;
        }
        const double inv = denom > 0.0 ? 1.0 / denom : 0.0;
        v_out[sh * dim + d] = static_cast<T>(static_cast<float>(acc * inv));
      }
      float m = kNegInf;
      double denom = 0.0;
      for (int64_t k = 0; k < num_states; ++k) {
        const int64_t sk = (r * num_states + k) * heads + h;
        const float s_k = s[sk];
        const float m_new = std::max(m, s_k);
        double ea = 0.0;
        double eb = 0.0;
        if (m_new > kNegInf) {
          if (m > kNegInf) {
            ea = std::exp2(static_cast<double>(m) - m_new);
          }
          if (s_k > kNegInf) {
            eb = std::exp2(static_cast<double>(s_k) - m_new);
          }
        }
        denom = denom * ea + eb;
        m = m_new;
      }
      s_out[sh] = denom > 0.0
                      ? m + static_cast<float>(std::log2(denom))
                      : kNegInf;
    }
  }
}

template <typename T>
void LaunchMergeStateCuda(const T* v_a, const float* s_a, const T* v_b, const float* s_b,
                          T* v_out, float* s_out, int64_t rows, int64_t heads, int64_t dim,
                          cudaStream_t stream) {
  const unsigned int blocks = static_cast<unsigned int>(rows * heads);
  if constexpr (!std::is_same_v<T, double>) {
    using Traits = RowVecTraits<T>;
    constexpr int kElems = Traits::kElems;
    const bool vec = dim % kElems == 0 && IsAligned16(v_a) && IsAligned16(v_b) &&
                     IsAligned16(v_out);
    if (vec) {
      const int64_t nvec = dim / kElems;
      if (nvec <= 32) {
        MergeStateVecKernel<T, 32><<<blocks, 32, 0, stream>>>(v_a, s_a, v_b, s_b, v_out, s_out,
                                                               rows, heads, dim);
      } else if (nvec <= 64) {
        MergeStateVecKernel<T, 64><<<blocks, 64, 0, stream>>>(v_a, s_a, v_b, s_b, v_out, s_out,
                                                               rows, heads, dim);
      } else if (nvec <= 128) {
        MergeStateVecKernel<T, 128><<<blocks, 128, 0, stream>>>(v_a, s_a, v_b, s_b, v_out, s_out,
                                                                 rows, heads, dim);
      } else {
        MergeStateVecKernel<T, 256><<<blocks, 256, 0, stream>>>(v_a, s_a, v_b, s_b, v_out, s_out,
                                                                 rows, heads, dim);
      }
      return;
    }
  }
  MergeStateKernel<T><<<blocks, 256, 0, stream>>>(v_a, s_a, v_b, s_b, v_out, s_out, rows, heads,
                                                  dim);
}

template <typename T>
void LaunchMergeStateInPlaceCuda(T* v, float* s, const T* v_other, const float* s_other,
                                 const void* mask, bool has_mask, bool mask64, bool mask_bool,
                                 int64_t rows, int64_t heads, int64_t dim,
                                 cudaStream_t stream) {
  const unsigned int blocks = static_cast<unsigned int>(rows * heads);
  if constexpr (!std::is_same_v<T, double>) {
    using Traits = RowVecTraits<T>;
    constexpr int kElems = Traits::kElems;
    const bool vec = dim % kElems == 0 && IsAligned16(v) && IsAligned16(v_other);
    if (vec) {
      const int64_t nvec = dim / kElems;
      if (nvec <= 32) {
        MergeStateInPlaceVecKernel<T, 32><<<blocks, 32, 0, stream>>>(
            v, s, v_other, s_other, mask, has_mask, mask64, mask_bool, rows, heads, dim);
      } else if (nvec <= 64) {
        MergeStateInPlaceVecKernel<T, 64><<<blocks, 64, 0, stream>>>(
            v, s, v_other, s_other, mask, has_mask, mask64, mask_bool, rows, heads, dim);
      } else if (nvec <= 128) {
        MergeStateInPlaceVecKernel<T, 128><<<blocks, 128, 0, stream>>>(
            v, s, v_other, s_other, mask, has_mask, mask64, mask_bool, rows, heads, dim);
      } else {
        MergeStateInPlaceVecKernel<T, 256><<<blocks, 256, 0, stream>>>(
            v, s, v_other, s_other, mask, has_mask, mask64, mask_bool, rows, heads, dim);
      }
      return;
    }
  }
  MergeStateInPlaceKernel<T><<<blocks, 256, 0, stream>>>(
      v, s, v_other, s_other, mask, has_mask, mask64, mask_bool, rows, heads, dim);
}

template <typename T>
void LaunchMergeStatesCuda(const T* v, const float* s, T* v_out, float* s_out, int64_t rows,
                           int64_t num_states, int64_t heads, int64_t dim, cudaStream_t stream) {
  const unsigned int blocks = static_cast<unsigned int>(rows * heads);
  if constexpr (!std::is_same_v<T, double>) {
    using Traits = RowVecTraits<T>;
    constexpr int kElems = Traits::kElems;
    const size_t smem = static_cast<size_t>(num_states + 1) * sizeof(float);
    const bool vec = dim % kElems == 0 && IsAligned16(v) && IsAligned16(v_out) &&
                     smem <= 48 * 1024;
    if (vec) {
      const int64_t nvec = dim / kElems;
      if (nvec <= 32) {
        MergeStatesVecKernel<T, 32><<<blocks, 32, smem, stream>>>(v, s, v_out, s_out, rows,
                                                                  num_states, heads, dim);
      } else if (nvec <= 64) {
        MergeStatesVecKernel<T, 64><<<blocks, 64, smem, stream>>>(v, s, v_out, s_out, rows,
                                                                  num_states, heads, dim);
      } else if (nvec <= 128) {
        MergeStatesVecKernel<T, 128><<<blocks, 128, smem, stream>>>(v, s, v_out, s_out, rows,
                                                                    num_states, heads, dim);
      } else {
        MergeStatesVecKernel<T, 256><<<blocks, 256, smem, stream>>>(v, s, v_out, s_out, rows,
                                                                    num_states, heads, dim);
      }
      return;
    }
  }
  MergeStatesKernel<T><<<blocks, 256, 0, stream>>>(v, s, v_out, s_out, rows, num_states, heads,
                                                   dim);
}

void CheckMergeInputs(const torch::Tensor& v_a, const torch::Tensor& s_a, const torch::Tensor& v_b,
                      const torch::Tensor& s_b, const char* op) {
  TORCH_CHECK(v_a.is_cpu() || v_a.is_cuda(), op, ": expected a CPU or CUDA tensor, got device ",
              v_a.device());
  TORCH_CHECK(v_a.scalar_type() == at::kFloat || v_a.scalar_type() == at::kHalf ||
                  v_a.scalar_type() == at::kBFloat16,
              op, ": v must be float32, float16 or bfloat16, got ", v_a.scalar_type());
  TORCH_CHECK(v_b.scalar_type() == v_a.scalar_type(), op,
              ": v_a and v_b must have the same dtype");
  TORCH_CHECK(s_a.scalar_type() == at::kFloat && s_b.scalar_type() == at::kFloat, op,
              ": s_a and s_b must be float32 (base-2 logsumexp)");
  TORCH_CHECK(v_a.is_contiguous() && v_b.is_contiguous(), op, ": v_a and v_b must be contiguous");
  TORCH_CHECK(s_a.is_contiguous() && s_b.is_contiguous(), op, ": s_a and s_b must be contiguous");
  TORCH_CHECK(v_a.device() == v_b.device() && v_a.device() == s_a.device() &&
                  v_a.device() == s_b.device(),
              op, ": all inputs must be on the same device");
  TORCH_CHECK(v_a.dim() == 3 && v_b.dim() == 3, op,
              ": v_a and v_b must be 3-D (S, H, D), got dims ", v_a.dim(), " and ", v_b.dim());
  TORCH_CHECK(v_a.sizes().equals(v_b.sizes()), op, ": v_a and v_b must have the same shape, got ",
              v_a.sizes(), " and ", v_b.sizes());
  TORCH_CHECK(s_a.dim() == 2 && s_b.dim() == 2, op,
              ": s_a and s_b must be 2-D (S, H), got dims ", s_a.dim(), " and ", s_b.dim());
  TORCH_CHECK(s_a.size(0) == v_a.size(0) && s_a.size(1) == v_a.size(1), op,
              ": s_a must have shape (", v_a.size(0), ", ", v_a.size(1), "), got ", s_a.sizes());
  TORCH_CHECK(s_b.sizes().equals(s_a.sizes()), op, ": s_a and s_b must have the same shape, got ",
              s_a.sizes(), " and ", s_b.sizes());
  TORCH_CHECK(v_a.size(1) > 0 && v_a.size(2) > 0, op, ": H and D must be > 0");
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> MergeState(const torch::Tensor& v_a,
                                                    const torch::Tensor& s_a,
                                                    const torch::Tensor& v_b,
                                                    const torch::Tensor& s_b) {
  const char* op = "tinyops.merge_state";
  CheckMergeInputs(v_a, s_a, v_b, s_b, op);
  const int64_t rows = v_a.size(0);
  const int64_t heads = v_a.size(1);
  const int64_t dim = v_a.size(2);
  auto v_out = torch::empty_like(v_a);
  auto s_out = torch::empty_like(s_a);
  if (rows == 0) {
    return {v_out, s_out};
  }
  const int64_t blocks = rows * heads;
  if (v_a.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, v_a.scalar_type(), "merge_state_cpu",
                                    [&] {
                                      MergeStateCpu<scalar_t>(
                                          v_a.data_ptr<scalar_t>(), s_a.data_ptr<float>(),
                                          v_b.data_ptr<scalar_t>(), s_b.data_ptr<float>(),
                                          v_out.data_ptr<scalar_t>(), s_out.data_ptr<float>(), rows,
                                          heads, dim);
                                    });
  } else {
    const c10::cuda::CUDAGuard guard(v_a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, v_a.scalar_type(),
                                    "merge_state_cuda", [&] {
                                      LaunchMergeStateCuda<scalar_t>(
                                          v_a.data_ptr<scalar_t>(), s_a.data_ptr<float>(),
                                          v_b.data_ptr<scalar_t>(), s_b.data_ptr<float>(),
                                          v_out.data_ptr<scalar_t>(), s_out.data_ptr<float>(),
                                          rows, heads, dim, stream);
                                      TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
                                    });
  }
  return {v_out, s_out};
}

void MergeStateInPlace(torch::Tensor v, torch::Tensor s, const torch::Tensor& v_other,
                       const torch::Tensor& s_other, const std::optional<torch::Tensor>& mask) {
  const char* op = "tinyops.merge_state_in_place";
  CheckMergeInputs(v, s, v_other, s_other, op);
  const int64_t rows = v.size(0);
  const int64_t heads = v.size(1);
  const int64_t dim = v.size(2);
  bool has_mask = mask.has_value() && mask->defined();
  bool mask64 = false;
  bool mask_bool = false;
  const void* mask_ptr = nullptr;
  if (has_mask) {
    const auto& m = *mask;
    TORCH_CHECK(m.is_contiguous(), op, ": mask must be contiguous");
    TORCH_CHECK(m.device() == v.device(), op, ": mask must be on the same device as v");
    TORCH_CHECK(m.dim() == 1 && m.size(0) == rows, op, ": mask must have shape (", rows, ",), got ",
                m.sizes());
    TORCH_CHECK(m.scalar_type() == at::kBool || m.scalar_type() == at::kInt ||
                    m.scalar_type() == at::kLong,
                op, ": mask must be bool, int32 or int64, got ", m.scalar_type());
    mask64 = m.scalar_type() == at::kLong;
    mask_bool = m.scalar_type() == at::kBool;
    mask_ptr = m.data_ptr();
  }
  if (rows == 0) {
    return;
  }
  const int64_t blocks = rows * heads;
  if (v.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, v.scalar_type(), "merge_state_in_place_cpu", [&] {
          using T = scalar_t;
          const T* va = v.data_ptr<T>();
          const T* vb = v_other.data_ptr<T>();
          T* vo = v.data_ptr<T>();
          float* sp = s.data_ptr<float>();
          const float* so = s_other.data_ptr<float>();
          for (int64_t r = 0; r < rows; ++r) {
            if (has_mask) {
              const int64_t mv = mask_bool ? static_cast<const uint8_t*>(mask_ptr)[r]
                                           : (mask64 ? static_cast<const int64_t*>(mask_ptr)[r]
                                                     : static_cast<const int32_t*>(mask_ptr)[r]);
              if (mv == 0) {
                continue;
              }
            }
            for (int64_t h = 0; h < heads; ++h) {
              const int64_t sh = r * heads + h;
              const float sa = sp[sh];
              const float sb = so[sh];
              const float m = std::max(sa, sb);
              float ea = 0.0f;
              float eb = 0.0f;
              if (m > kNegInf) {
                if (sa > kNegInf) {
                  ea = static_cast<float>(std::exp2(static_cast<double>(sa) - m));
                }
                if (sb > kNegInf) {
                  eb = static_cast<float>(std::exp2(static_cast<double>(sb) - m));
                }
              }
              const float denom = ea + eb;
              const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
              sp[sh] = denom > 0.0f
                           ? m + static_cast<float>(std::log2(static_cast<double>(denom)))
                           : kNegInf;
              const int64_t base = sh * dim;
              for (int64_t d = 0; d < dim; ++d) {
                vo[base + d] = static_cast<T>(
                    (static_cast<float>(va[base + d]) * ea + static_cast<float>(vb[base + d]) * eb) *
                    inv);
              }
            }
          }
        });
  } else {
    const c10::cuda::CUDAGuard guard(v.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, v.scalar_type(), "merge_state_in_place_cuda", [&] {
          LaunchMergeStateInPlaceCuda<scalar_t>(
              v.data_ptr<scalar_t>(), s.data_ptr<float>(), v_other.data_ptr<scalar_t>(),
              s_other.data_ptr<float>(), mask_ptr, has_mask, mask64, mask_bool, rows, heads, dim,
              stream);
          TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
        });
  }
}

std::tuple<torch::Tensor, torch::Tensor> MergeStates(const torch::Tensor& v,
                                                     const torch::Tensor& s) {
  const char* op = "tinyops.merge_states";
  TORCH_CHECK(v.is_cpu() || v.is_cuda(), op, ": expected a CPU or CUDA tensor, got device ",
              v.device());
  TORCH_CHECK(v.scalar_type() == at::kFloat || v.scalar_type() == at::kHalf ||
                  v.scalar_type() == at::kBFloat16,
              op, ": v must be float32, float16 or bfloat16, got ", v.scalar_type());
  TORCH_CHECK(s.scalar_type() == at::kFloat, op, ": s must be float32 (base-2 logsumexp)");
  TORCH_CHECK(v.is_contiguous() && s.is_contiguous(), op, ": v and s must be contiguous");
  TORCH_CHECK(v.device() == s.device(), op, ": v and s must be on the same device");
  TORCH_CHECK(v.dim() == 4, op, ": v must be 4-D (S, K, H, D), got dim ", v.dim());
  TORCH_CHECK(s.dim() == 3, op, ": s must be 3-D (S, K, H), got dim ", s.dim());
  const int64_t rows = v.size(0);
  const int64_t num_states = v.size(1);
  const int64_t heads = v.size(2);
  const int64_t dim = v.size(3);
  TORCH_CHECK(s.size(0) == rows && s.size(1) == num_states && s.size(2) == heads, op,
              ": s must have shape (", rows, ", ", num_states, ", ", heads, "), got ",
              s.sizes());
  TORCH_CHECK(heads > 0 && dim > 0, op, ": H and D must be > 0");
  auto v_out = torch::empty({rows, heads, dim}, v.options());
  auto s_out = torch::empty({rows, heads}, s.options());
  if (rows == 0) {
    return {v_out, s_out};
  }
  const int64_t blocks = rows * heads;
  if (v.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, v.scalar_type(), "merge_states_cpu",
                                    [&] {
                                      MergeStatesCpu<scalar_t>(
                                          v.data_ptr<scalar_t>(), s.data_ptr<float>(),
                                          v_out.data_ptr<scalar_t>(), s_out.data_ptr<float>(), rows,
                                          num_states, heads, dim);
                                    });
  } else {
    const c10::cuda::CUDAGuard guard(v.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, v.scalar_type(),
                                    "merge_states_cuda", [&] {
                                      LaunchMergeStatesCuda<scalar_t>(
                                          v.data_ptr<scalar_t>(), s.data_ptr<float>(),
                                          v_out.data_ptr<scalar_t>(), s_out.data_ptr<float>(),
                                          rows, num_states, heads, dim, stream);
                                      TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
                                    });
  }
  return {v_out, s_out};
}

}  // namespace tinyops
