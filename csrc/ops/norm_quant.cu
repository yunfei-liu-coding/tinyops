/*!
 * \file tinyops/ops/norm_quant.cu
 * \brief Fused residual-add / Gemma RMSNorm / per-token int8 quantization.
 *
 *   add_gemma_rmsnorm(x, residual, weight, eps)
 *     -> residual_out = x + residual            (rounded to x.dtype)
 *        normed       = gemma_rmsnorm(residual_out, weight, eps)
 *   gemma_rmsnorm_quant(x, weight, eps)
 *     -> (q, scale) = quantize_per_token(gemma_rmsnorm(x, weight, eps))
 *   add_gemma_rmsnorm_quant(x, residual, weight, eps)
 *     -> residual_out = x + residual, (q, scale) = quantize_per_token(normed)
 *
 * The CUDA kernels keep the residual / normalized row in shared memory when it
 * fits, so a single block per row reads x (and residual), weight once and
 * writes the outputs once.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <ATen/Dispatch.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "tinyops/activation.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

constexpr int64_t kMaxSmemBytes = 47 * 1024;

template <typename scalar_t>
__device__ __forceinline__ float RoundToDtype(float v) {
  return static_cast<float>(static_cast<scalar_t>(v));
}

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
    float v = (lane < kWarps) ? shared[lane] : 0.0f;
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

template <int kElems>
__device__ __forceinline__ void StoreInt8Vec(int8_t* dst, const int* vals) {
  if constexpr (kElems == 4) {
    const uint32_t p = static_cast<uint32_t>(static_cast<uint8_t>(vals[0])) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(vals[1])) << 8) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(vals[2])) << 16) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(vals[3])) << 24);
    *reinterpret_cast<uint32_t*>(dst) = p;
  } else if constexpr (kElems == 8) {
    const uint32_t p0 = static_cast<uint32_t>(static_cast<uint8_t>(vals[0])) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(vals[1])) << 8) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(vals[2])) << 16) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(vals[3])) << 24);
    const uint32_t p1 = static_cast<uint32_t>(static_cast<uint8_t>(vals[4])) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(vals[5])) << 8) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(vals[6])) << 16) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(vals[7])) << 24);
    *reinterpret_cast<uint2*>(dst) = make_uint2(p0, p1);
  } else {
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      dst[i] = static_cast<int8_t>(vals[i]);
    }
  }
}

template <int kElems>
__device__ __forceinline__ void StoreInt8ZeroVec(int8_t* dst) {
  if constexpr (kElems == 4) {
    *reinterpret_cast<uint32_t*>(dst) = 0u;
  } else if constexpr (kElems == 8) {
    *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
  } else {
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      dst[i] = 0;
    }
  }
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t>
void QuantizeRowCpu(const scalar_t* y, int8_t* q, float* scale, int64_t K) {
  float max_abs = 0.0f;
  for (int64_t c = 0; c < K; ++c) {
    max_abs = std::max(max_abs, std::fabs(static_cast<float>(y[c])));
  }
  const float s = max_abs / 127.0f;
  *scale = s;
  if (s == 0.0f) {
    for (int64_t c = 0; c < K; ++c) {
      q[c] = 0;
    }
  } else {
    for (int64_t c = 0; c < K; ++c) {
      const float v = static_cast<float>(y[c]) / s;
      const int iv = static_cast<int>(std::nearbyint(v));
      q[c] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
    }
  }
}

template <typename scalar_t>
void AddGemmaRmsNormCpu(const scalar_t* x, const scalar_t* residual, const scalar_t* weight,
                        scalar_t* residual_out, scalar_t* normed, int64_t rows, int64_t hidden,
                        float eps) {
  for (int64_t row = 0; row < rows; ++row) {
    const int64_t base = row * hidden;
    double sum_sq = 0.0;
    for (int64_t i = 0; i < hidden; ++i) {
      const float s = static_cast<float>(x[base + i]) + static_cast<float>(residual[base + i]);
      residual_out[base + i] = static_cast<scalar_t>(s);
      const double v = static_cast<double>(static_cast<float>(residual_out[base + i]));
      sum_sq += v * v;
    }
    const float inv_rms =
        static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(hidden) + eps));
    for (int64_t i = 0; i < hidden; ++i) {
      const float v = static_cast<float>(residual_out[base + i]);
      const float w = 1.0f + static_cast<float>(weight[i]);
      normed[base + i] = static_cast<scalar_t>(v * inv_rms * w);
    }
  }
}

template <typename scalar_t>
void GemmaRmsNormQuantCpu(const scalar_t* x, const scalar_t* weight, int8_t* q, float* scale,
                          int64_t rows, int64_t hidden, float eps) {
  std::vector<scalar_t> normed(static_cast<size_t>(hidden));
  for (int64_t row = 0; row < rows; ++row) {
    const scalar_t* xr = x + row * hidden;
    double sum_sq = 0.0;
    for (int64_t i = 0; i < hidden; ++i) {
      const double v = static_cast<double>(static_cast<float>(xr[i]));
      sum_sq += v * v;
    }
    const float inv_rms =
        static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(hidden) + eps));
    for (int64_t i = 0; i < hidden; ++i) {
      const float v = static_cast<float>(xr[i]);
      const float w = 1.0f + static_cast<float>(weight[i]);
      normed[static_cast<size_t>(i)] = static_cast<scalar_t>(v * inv_rms * w);
    }
    QuantizeRowCpu<scalar_t>(normed.data(), q + row * hidden, scale + row, hidden);
  }
}

template <typename scalar_t>
void AddGemmaRmsNormQuantCpu(const scalar_t* x, const scalar_t* residual, const scalar_t* weight,
                             scalar_t* residual_out, int8_t* q, float* scale, int64_t rows,
                             int64_t hidden, float eps) {
  std::vector<scalar_t> normed(static_cast<size_t>(hidden));
  for (int64_t row = 0; row < rows; ++row) {
    const int64_t base = row * hidden;
    double sum_sq = 0.0;
    for (int64_t i = 0; i < hidden; ++i) {
      const float s = static_cast<float>(x[base + i]) + static_cast<float>(residual[base + i]);
      residual_out[base + i] = static_cast<scalar_t>(s);
      const double v = static_cast<double>(static_cast<float>(residual_out[base + i]));
      sum_sq += v * v;
    }
    const float inv_rms =
        static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(hidden) + eps));
    for (int64_t i = 0; i < hidden; ++i) {
      const float v = static_cast<float>(residual_out[base + i]);
      const float w = 1.0f + static_cast<float>(weight[i]);
      normed[static_cast<size_t>(i)] = static_cast<scalar_t>(v * inv_rms * w);
    }
    QuantizeRowCpu<scalar_t>(normed.data(), q + base, scale + row, hidden);
  }
}

// ---------------------------------------------------------------------------
// CUDA: add + gemma_rmsnorm
// ---------------------------------------------------------------------------
template <typename scalar_t, int kThreads>
__global__ void AddGemmaRmsNormVecKernel(const scalar_t* __restrict__ x,
                                         const scalar_t* __restrict__ residual,
                                         const scalar_t* __restrict__ weight,
                                         scalar_t* __restrict__ residual_out,
                                         scalar_t* __restrict__ normed, int64_t rows,
                                         int64_t hidden, float eps, bool use_smem) {
  using Traits = RowVecTraits<scalar_t>;
  constexpr int kElems = Traits::kElems;
  using Raw = typename Traits::Raw;
  extern __shared__ char dyn_smem[];
  Raw* cache = use_smem ? reinterpret_cast<Raw*>(dyn_smem) : nullptr;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  const int64_t nvec = hidden / kElems;
  const Raw* wv = reinterpret_cast<const Raw*>(weight);
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const Raw* xv = reinterpret_cast<const Raw*>(x + row * hidden);
    const Raw* rv = reinterpret_cast<const Raw*>(residual + row * hidden);
    Raw* ov = reinterpret_cast<Raw*>(residual_out + row * hidden);
    Raw* yv = reinterpret_cast<Raw*>(normed + row * hidden);
    float sum_sq = 0.0f;
    for (int64_t i = tid; i < nvec; i += kThreads) {
      float xf[kElems];
      float rf[kElems];
      Traits::Unpack(xv[i], xf);
      Traits::Unpack(rv[i], rf);
      float sf[kElems];
#pragma unroll
      for (int k = 0; k < kElems; ++k) {
        sf[k] = RoundToDtype<scalar_t>(xf[k] + rf[k]);
        sum_sq += sf[k] * sf[k];
      }
      const Raw packed = Traits::Pack(sf);
      ov[i] = packed;
      if (cache != nullptr) {
        cache[i] = packed;
      }
    }
    const float total = BlockReduceSum<kThreads>(sum_sq, shared);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    for (int64_t i = tid; i < nvec; i += kThreads) {
      float vf[kElems];
      float wf[kElems];
      Traits::Unpack(cache != nullptr ? cache[i] : ov[i], vf);
      Traits::Unpack(wv[i], wf);
#pragma unroll
      for (int k = 0; k < kElems; ++k) {
        vf[k] = vf[k] * inv_rms * (1.0f + wf[k]);
      }
      yv[i] = Traits::Pack(vf);
    }
  }
}

template <typename scalar_t, int kThreads>
__global__ void AddGemmaRmsNormScalarKernel(const scalar_t* __restrict__ x,
                                            const scalar_t* __restrict__ residual,
                                            const scalar_t* __restrict__ weight,
                                            scalar_t* __restrict__ residual_out,
                                            scalar_t* __restrict__ normed, int64_t rows,
                                            int64_t hidden, float eps, bool use_smem) {
  extern __shared__ char dyn_smem[];
  scalar_t* cache = use_smem ? reinterpret_cast<scalar_t*>(dyn_smem) : nullptr;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t base = row * hidden;
    float sum_sq = 0.0f;
    for (int64_t i = tid; i < hidden; i += kThreads) {
      const float s =
          RoundToDtype<scalar_t>(static_cast<float>(x[base + i]) + static_cast<float>(residual[base + i]));
      const scalar_t r = static_cast<scalar_t>(s);
      residual_out[base + i] = r;
      if (cache != nullptr) {
        cache[i] = r;
      }
      sum_sq += s * s;
    }
    const float total = BlockReduceSum<kThreads>(sum_sq, shared);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    for (int64_t i = tid; i < hidden; i += kThreads) {
      const float v = static_cast<float>(cache != nullptr ? cache[i] : residual_out[base + i]);
      const float w = 1.0f + static_cast<float>(weight[i]);
      normed[base + i] = static_cast<scalar_t>(v * inv_rms * w);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: gemma_rmsnorm + per-token int8 quantize
// ---------------------------------------------------------------------------
template <typename scalar_t, int kThreads>
__global__ void GemmaRmsNormQuantVecKernel(const scalar_t* __restrict__ x,
                                           const scalar_t* __restrict__ weight,
                                           int8_t* __restrict__ q, float* __restrict__ scale,
                                           int64_t rows, int64_t hidden, float eps,
                                           bool use_smem) {
  using Traits = RowVecTraits<scalar_t>;
  constexpr int kElems = Traits::kElems;
  using Raw = typename Traits::Raw;
  extern __shared__ char dyn_smem[];
  Raw* cache = use_smem ? reinterpret_cast<Raw*>(dyn_smem) : nullptr;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  const int64_t nvec = hidden / kElems;
  const Raw* wv = reinterpret_cast<const Raw*>(weight);
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const Raw* xv = reinterpret_cast<const Raw*>(x + row * hidden);
    float sum_sq = 0.0f;
    for (int64_t i = tid; i < nvec; i += kThreads) {
      float f[kElems];
      Traits::Unpack(xv[i], f);
      if (cache != nullptr) {
        cache[i] = xv[i];
      }
#pragma unroll
      for (int k = 0; k < kElems; ++k) {
        sum_sq += f[k] * f[k];
      }
    }
    const float total = BlockReduceSum<kThreads>(sum_sq, shared);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    float max_abs = 0.0f;
    for (int64_t i = tid; i < nvec; i += kThreads) {
      float f[kElems];
      float w[kElems];
      Traits::Unpack(cache != nullptr ? cache[i] : xv[i], f);
      Traits::Unpack(wv[i], w);
      float yf[kElems];
#pragma unroll
      for (int k = 0; k < kElems; ++k) {
        yf[k] = RoundToDtype<scalar_t>(f[k] * inv_rms * (1.0f + w[k]));
        max_abs = fmaxf(max_abs, fabsf(yf[k]));
      }
      if (cache != nullptr) {
        cache[i] = Traits::Pack(yf);
      }
    }
    const float row_max = BlockReduceMax<kThreads>(max_abs, shared);
    const float s = row_max / 127.0f;
    if (tid == 0) {
      scale[row] = s;
    }
    int8_t* qr = q + row * hidden;
    if (s == 0.0f) {
      for (int64_t i = tid; i < nvec; i += kThreads) {
        StoreInt8ZeroVec<kElems>(qr + i * kElems);
      }
    } else {
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float yf[kElems];
        if (cache != nullptr) {
          Traits::Unpack(cache[i], yf);
        } else {
          float f[kElems];
          float w[kElems];
          Traits::Unpack(xv[i], f);
          Traits::Unpack(wv[i], w);
#pragma unroll
          for (int k = 0; k < kElems; ++k) {
            yf[k] = RoundToDtype<scalar_t>(f[k] * inv_rms * (1.0f + w[k]));
          }
        }
        int vals[kElems];
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          const int iv = __float2int_rn(yf[k] / s);
          vals[k] = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        }
        StoreInt8Vec<kElems>(qr + i * kElems, vals);
      }
    }
  }
}

template <typename scalar_t, int kThreads>
__global__ void GemmaRmsNormQuantScalarKernel(const scalar_t* __restrict__ x,
                                              const scalar_t* __restrict__ weight,
                                              int8_t* __restrict__ q, float* __restrict__ scale,
                                              int64_t rows, int64_t hidden, float eps,
                                              bool use_smem) {
  extern __shared__ char dyn_smem[];
  scalar_t* cache = use_smem ? reinterpret_cast<scalar_t*>(dyn_smem) : nullptr;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t base = row * hidden;
    float sum_sq = 0.0f;
    for (int64_t i = tid; i < hidden; i += kThreads) {
      const scalar_t xv = x[base + i];
      if (cache != nullptr) {
        cache[i] = xv;
      }
      const float f = static_cast<float>(xv);
      sum_sq += f * f;
    }
    const float total = BlockReduceSum<kThreads>(sum_sq, shared);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    float max_abs = 0.0f;
    for (int64_t i = tid; i < hidden; i += kThreads) {
      const float f = static_cast<float>(cache != nullptr ? cache[i] : x[base + i]);
      const float w = 1.0f + static_cast<float>(weight[i]);
      const float y = RoundToDtype<scalar_t>(f * inv_rms * w);
      if (cache != nullptr) {
        cache[i] = static_cast<scalar_t>(y);
      }
      max_abs = fmaxf(max_abs, fabsf(y));
    }
    const float row_max = BlockReduceMax<kThreads>(max_abs, shared);
    const float s = row_max / 127.0f;
    if (tid == 0) {
      scale[row] = s;
    }
    int8_t* qr = q + base;
    if (s == 0.0f) {
      for (int64_t i = tid; i < hidden; i += kThreads) {
        qr[i] = 0;
      }
    } else {
      for (int64_t i = tid; i < hidden; i += kThreads) {
        float y;
        if (cache != nullptr) {
          y = static_cast<float>(cache[i]);
        } else {
          const float f = static_cast<float>(x[base + i]);
          const float w = 1.0f + static_cast<float>(weight[i]);
          y = RoundToDtype<scalar_t>(f * inv_rms * w);
        }
        const int iv = __float2int_rn(y / s);
        qr[i] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: add + gemma_rmsnorm + per-token int8 quantize
// ---------------------------------------------------------------------------
template <typename scalar_t, int kThreads>
__global__ void AddGemmaRmsNormQuantVecKernel(const scalar_t* __restrict__ x,
                                              const scalar_t* __restrict__ residual,
                                              const scalar_t* __restrict__ weight,
                                              scalar_t* __restrict__ residual_out,
                                              int8_t* __restrict__ q, float* __restrict__ scale,
                                              int64_t rows, int64_t hidden, float eps,
                                              bool use_smem) {
  using Traits = RowVecTraits<scalar_t>;
  constexpr int kElems = Traits::kElems;
  using Raw = typename Traits::Raw;
  extern __shared__ char dyn_smem[];
  Raw* cache = use_smem ? reinterpret_cast<Raw*>(dyn_smem) : nullptr;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  const int64_t nvec = hidden / kElems;
  const Raw* wv = reinterpret_cast<const Raw*>(weight);
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const Raw* xv = reinterpret_cast<const Raw*>(x + row * hidden);
    const Raw* rv = reinterpret_cast<const Raw*>(residual + row * hidden);
    Raw* ov = reinterpret_cast<Raw*>(residual_out + row * hidden);
    float sum_sq = 0.0f;
    for (int64_t i = tid; i < nvec; i += kThreads) {
      float xf[kElems];
      float rf[kElems];
      Traits::Unpack(xv[i], xf);
      Traits::Unpack(rv[i], rf);
      float sf[kElems];
#pragma unroll
      for (int k = 0; k < kElems; ++k) {
        sf[k] = RoundToDtype<scalar_t>(xf[k] + rf[k]);
        sum_sq += sf[k] * sf[k];
      }
      const Raw packed = Traits::Pack(sf);
      ov[i] = packed;
      if (cache != nullptr) {
        cache[i] = packed;
      }
    }
    const float total = BlockReduceSum<kThreads>(sum_sq, shared);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    float max_abs = 0.0f;
    for (int64_t i = tid; i < nvec; i += kThreads) {
      float f[kElems];
      float w[kElems];
      Traits::Unpack(cache != nullptr ? cache[i] : ov[i], f);
      Traits::Unpack(wv[i], w);
      float yf[kElems];
#pragma unroll
      for (int k = 0; k < kElems; ++k) {
        yf[k] = RoundToDtype<scalar_t>(f[k] * inv_rms * (1.0f + w[k]));
        max_abs = fmaxf(max_abs, fabsf(yf[k]));
      }
      if (cache != nullptr) {
        cache[i] = Traits::Pack(yf);
      }
    }
    const float row_max = BlockReduceMax<kThreads>(max_abs, shared);
    const float s = row_max / 127.0f;
    if (tid == 0) {
      scale[row] = s;
    }
    int8_t* qr = q + row * hidden;
    if (s == 0.0f) {
      for (int64_t i = tid; i < nvec; i += kThreads) {
        StoreInt8ZeroVec<kElems>(qr + i * kElems);
      }
    } else {
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float yf[kElems];
        if (cache != nullptr) {
          Traits::Unpack(cache[i], yf);
        } else {
          float f[kElems];
          float w[kElems];
          Traits::Unpack(ov[i], f);
          Traits::Unpack(wv[i], w);
#pragma unroll
          for (int k = 0; k < kElems; ++k) {
            yf[k] = RoundToDtype<scalar_t>(f[k] * inv_rms * (1.0f + w[k]));
          }
        }
        int vals[kElems];
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          const int iv = __float2int_rn(yf[k] / s);
          vals[k] = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        }
        StoreInt8Vec<kElems>(qr + i * kElems, vals);
      }
    }
  }
}

template <typename scalar_t, int kThreads>
__global__ void AddGemmaRmsNormQuantScalarKernel(
    const scalar_t* __restrict__ x, const scalar_t* __restrict__ residual,
    const scalar_t* __restrict__ weight, scalar_t* __restrict__ residual_out,
    int8_t* __restrict__ q, float* __restrict__ scale, int64_t rows, int64_t hidden, float eps,
    bool use_smem) {
  extern __shared__ char dyn_smem[];
  scalar_t* cache = use_smem ? reinterpret_cast<scalar_t*>(dyn_smem) : nullptr;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t base = row * hidden;
    float sum_sq = 0.0f;
    for (int64_t i = tid; i < hidden; i += kThreads) {
      const float s = RoundToDtype<scalar_t>(static_cast<float>(x[base + i]) +
                                             static_cast<float>(residual[base + i]));
      const scalar_t r = static_cast<scalar_t>(s);
      residual_out[base + i] = r;
      if (cache != nullptr) {
        cache[i] = r;
      }
      sum_sq += s * s;
    }
    const float total = BlockReduceSum<kThreads>(sum_sq, shared);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    float max_abs = 0.0f;
    for (int64_t i = tid; i < hidden; i += kThreads) {
      const float f = static_cast<float>(cache != nullptr ? cache[i] : residual_out[base + i]);
      const float w = 1.0f + static_cast<float>(weight[i]);
      const float y = RoundToDtype<scalar_t>(f * inv_rms * w);
      if (cache != nullptr) {
        cache[i] = static_cast<scalar_t>(y);
      }
      max_abs = fmaxf(max_abs, fabsf(y));
    }
    const float row_max = BlockReduceMax<kThreads>(max_abs, shared);
    const float s = row_max / 127.0f;
    if (tid == 0) {
      scale[row] = s;
    }
    int8_t* qr = q + base;
    if (s == 0.0f) {
      for (int64_t i = tid; i < hidden; i += kThreads) {
        qr[i] = 0;
      }
    } else {
      for (int64_t i = tid; i < hidden; i += kThreads) {
        float y;
        if (cache != nullptr) {
          y = static_cast<float>(cache[i]);
        } else {
          const float f = static_cast<float>(residual_out[base + i]);
          const float w = 1.0f + static_cast<float>(weight[i]);
          y = RoundToDtype<scalar_t>(f * inv_rms * w);
        }
        const int iv = __float2int_rn(y / s);
        qr[i] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CPU: rmsnorm_silu_mul + per-token quantize
// ---------------------------------------------------------------------------
template <typename scalar_t>
void RmsNormSiluMulQuantCpu(const scalar_t* x, const scalar_t* gate, const scalar_t* weight,
                            int8_t* q, float* scale, int64_t rows, int64_t hidden, float eps) {
  std::vector<scalar_t> y(static_cast<size_t>(hidden));
  for (int64_t row = 0; row < rows; ++row) {
    const int64_t base = row * hidden;
    double sum_sq = 0.0;
    for (int64_t i = 0; i < hidden; ++i) {
      const double v = static_cast<double>(static_cast<float>(x[base + i]));
      sum_sq += v * v;
    }
    const float inv_rms =
        static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(hidden) + eps));
    for (int64_t i = 0; i < hidden; ++i) {
      const float v = static_cast<float>(x[base + i]);
      const float w = static_cast<float>(weight[i]);
      const float g = SiluFloat(static_cast<float>(gate[base + i]));
      y[static_cast<size_t>(i)] = static_cast<scalar_t>(v * inv_rms * w * g);
    }
    QuantizeRowCpu<scalar_t>(y.data(), q + base, scale + row, hidden);
  }
}

// ---------------------------------------------------------------------------
// CUDA: rmsnorm_silu_mul + per-token quantize
// ---------------------------------------------------------------------------
template <typename scalar_t, int kThreads>
__global__ void RmsNormSiluMulQuantVecKernel(const scalar_t* __restrict__ x,
                                             const scalar_t* __restrict__ gate,
                                             const scalar_t* __restrict__ weight,
                                             int8_t* __restrict__ q, float* __restrict__ scale,
                                             int64_t rows, int64_t hidden, float eps,
                                             bool use_smem) {
  using Traits = RowVecTraits<scalar_t>;
  constexpr int kElems = Traits::kElems;
  using Raw = typename Traits::Raw;
  extern __shared__ char dyn_smem[];
  Raw* cache = use_smem ? reinterpret_cast<Raw*>(dyn_smem) : nullptr;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  const int64_t nvec = hidden / kElems;
  const Raw* wv = reinterpret_cast<const Raw*>(weight);
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const Raw* xv = reinterpret_cast<const Raw*>(x + row * hidden);
    const Raw* gv = reinterpret_cast<const Raw*>(gate + row * hidden);
    float sum_sq = 0.0f;
    for (int64_t i = tid; i < nvec; i += kThreads) {
      float xf[kElems];
      Traits::Unpack(xv[i], xf);
#pragma unroll
      for (int k = 0; k < kElems; ++k) {
        sum_sq += xf[k] * xf[k];
      }
    }
    const float total = BlockReduceSum<kThreads>(sum_sq, shared);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    float max_abs = 0.0f;
    for (int64_t i = tid; i < nvec; i += kThreads) {
      float xf[kElems];
      float gf[kElems];
      float wf[kElems];
      Traits::Unpack(xv[i], xf);
      Traits::Unpack(gv[i], gf);
      Traits::Unpack(wv[i], wf);
      float yf[kElems];
#pragma unroll
      for (int k = 0; k < kElems; ++k) {
        yf[k] = RoundToDtype<scalar_t>(xf[k] * inv_rms * wf[k] * SiluFloat(gf[k]));
        max_abs = fmaxf(max_abs, fabsf(yf[k]));
      }
      if (cache != nullptr) {
        cache[i] = Traits::Pack(yf);
      }
    }
    const float row_max = BlockReduceMax<kThreads>(max_abs, shared);
    const float s = row_max / 127.0f;
    if (tid == 0) {
      scale[row] = s;
    }
    int8_t* qr = q + row * hidden;
    if (s == 0.0f) {
      for (int64_t i = tid; i < nvec; i += kThreads) {
        StoreInt8ZeroVec<kElems>(qr + i * kElems);
      }
    } else {
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float yf[kElems];
        if (cache != nullptr) {
          Traits::Unpack(cache[i], yf);
        } else {
          float xf[kElems];
          float gf[kElems];
          float wf[kElems];
          Traits::Unpack(xv[i], xf);
          Traits::Unpack(gv[i], gf);
          Traits::Unpack(wv[i], wf);
#pragma unroll
          for (int k = 0; k < kElems; ++k) {
            yf[k] = RoundToDtype<scalar_t>(xf[k] * inv_rms * wf[k] * SiluFloat(gf[k]));
          }
        }
        int vals[kElems];
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          const int iv = __float2int_rn(yf[k] / s);
          vals[k] = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        }
        StoreInt8Vec<kElems>(qr + i * kElems, vals);
      }
    }
  }
}

template <typename scalar_t, int kThreads>
__global__ void RmsNormSiluMulQuantScalarKernel(const scalar_t* __restrict__ x,
                                                const scalar_t* __restrict__ gate,
                                                const scalar_t* __restrict__ weight,
                                                int8_t* __restrict__ q, float* __restrict__ scale,
                                                int64_t rows, int64_t hidden, float eps,
                                                bool use_smem) {
  extern __shared__ char dyn_smem[];
  scalar_t* cache = use_smem ? reinterpret_cast<scalar_t*>(dyn_smem) : nullptr;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t base = row * hidden;
    float sum_sq = 0.0f;
    for (int64_t i = tid; i < hidden; i += kThreads) {
      const float v = static_cast<float>(x[base + i]);
      sum_sq += v * v;
    }
    const float total = BlockReduceSum<kThreads>(sum_sq, shared);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    float max_abs = 0.0f;
    for (int64_t i = tid; i < hidden; i += kThreads) {
      const float v = static_cast<float>(x[base + i]);
      const float w = static_cast<float>(weight[i]);
      const float g = SiluFloat(static_cast<float>(gate[base + i]));
      const float y = RoundToDtype<scalar_t>(v * inv_rms * w * g);
      if (cache != nullptr) {
        cache[i] = static_cast<scalar_t>(y);
      }
      max_abs = fmaxf(max_abs, fabsf(y));
    }
    const float row_max = BlockReduceMax<kThreads>(max_abs, shared);
    const float s = row_max / 127.0f;
    if (tid == 0) {
      scale[row] = s;
    }
    int8_t* qr = q + base;
    if (s == 0.0f) {
      for (int64_t i = tid; i < hidden; i += kThreads) {
        qr[i] = 0;
      }
    } else {
      for (int64_t i = tid; i < hidden; i += kThreads) {
        float y;
        if (cache != nullptr) {
          y = static_cast<float>(cache[i]);
        } else {
          const float v = static_cast<float>(x[base + i]);
          const float w = static_cast<float>(weight[i]);
          const float g = SiluFloat(static_cast<float>(gate[base + i]));
          y = RoundToDtype<scalar_t>(v * inv_rms * w * g);
        }
        const int iv = __float2int_rn(y / s);
        qr[i] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CPU: grouped gated RMSNorm + per-token quantize, x shape (T, G, D):
// norm over D per (t, g), quantization over the flattened (G * D) row per t.
// ---------------------------------------------------------------------------
template <typename scalar_t>
void RmsNormSiluMulQuantGroupedCpu(const scalar_t* x, const scalar_t* gate,
                                   const scalar_t* weight, int8_t* q, float* scale, int64_t T,
                                   int64_t G, int64_t D, float eps) {
  std::vector<scalar_t> y(static_cast<size_t>(G * D));
  for (int64_t t = 0; t < T; ++t) {
    const int64_t tbase = t * G * D;
    for (int64_t g = 0; g < G; ++g) {
      const int64_t base = tbase + g * D;
      double sum_sq = 0.0;
      for (int64_t i = 0; i < D; ++i) {
        const double v = static_cast<double>(static_cast<float>(x[base + i]));
        sum_sq += v * v;
      }
      const float inv_rms =
          static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(D) + eps));
      for (int64_t i = 0; i < D; ++i) {
        const float v = static_cast<float>(x[base + i]);
        const float w = static_cast<float>(weight[i]);
        const float gt = SiluFloat(static_cast<float>(gate[base + i]));
        y[static_cast<size_t>(g * D + i)] = static_cast<scalar_t>(v * inv_rms * w * gt);
      }
    }
    QuantizeRowCpu<scalar_t>(y.data(), q + tbase, scale + t, G * D);
  }
}

// ---------------------------------------------------------------------------
// CUDA: grouped gated RMSNorm + per-token quantize (x shape (T, G, D)).
// One block per token; each warp owns whole heads (norm over D), then the block
// reduces max|y| over all G * D elements for the per-token quantization scale.
// ---------------------------------------------------------------------------
constexpr int kGroupedNormThreads = 256;

template <typename scalar_t>
__global__ void RmsNormSiluMulQuantGroupedKernel(const scalar_t* __restrict__ x,
                                                 const scalar_t* __restrict__ gate,
                                                 const scalar_t* __restrict__ weight,
                                                 int8_t* __restrict__ q,
                                                 float* __restrict__ scale, int64_t T, int64_t G,
                                                 int64_t D, float eps, bool use_cache) {
  constexpr int kWarps = kGroupedNormThreads / 32;
  extern __shared__ char dyn_smem[];
  float* inv_rms = reinterpret_cast<float*>(dyn_smem);
  scalar_t* cache = use_cache ? reinterpret_cast<scalar_t*>(inv_rms + G) : nullptr;
  __shared__ float smax[kWarps];
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  for (int64_t t = blockIdx.x; t < T; t += gridDim.x) {
    const int64_t tbase = t * G * D;
    // Pass 1: per-head inverse RMS.
    for (int64_t g = warp; g < G; g += kWarps) {
      const scalar_t* xr = x + tbase + g * D;
      float sum_sq = 0.0f;
      for (int64_t d = lane; d < D; d += 32) {
        const float v = static_cast<float>(xr[d]);
        sum_sq += v * v;
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, offset);
      }
      const float inv = rsqrtf(__shfl_sync(0xffffffffu, sum_sq, 0) / static_cast<float>(D) + eps);
      if (lane == 0) {
        inv_rms[g] = inv;
      }
    }
    __syncthreads();
    // Pass 2: gated normed values (rounded to input dtype) and max|y|.
    float local_max = 0.0f;
    for (int64_t g = warp; g < G; g += kWarps) {
      const float inv = inv_rms[g];
      const int64_t base = tbase + g * D;
      for (int64_t d = lane; d < D; d += 32) {
        const float v = static_cast<float>(x[base + d]);
        const float w = static_cast<float>(weight[d]);
        const float gt = SiluFloat(static_cast<float>(gate[base + d]));
        const float y = RoundToDtype<scalar_t>(v * inv * w * gt);
        if (cache != nullptr) {
          cache[g * D + d] = static_cast<scalar_t>(y);
        }
        local_max = fmaxf(local_max, fabsf(y));
      }
    }
    const float row_max = BlockReduceMax<kGroupedNormThreads>(local_max, smax);
    const float s = row_max / 127.0f;
    if (tid == 0) {
      scale[t] = s;
    }
    // Pass 3: quantize (from the shared cache or by recomputing y).
    int8_t* qr = q + tbase;
    if (s == 0.0f) {
      for (int64_t i = tid; i < G * D; i += kGroupedNormThreads) {
        qr[i] = 0;
      }
    } else {
      for (int64_t g = warp; g < G; g += kWarps) {
        const float inv = inv_rms[g];
        const int64_t base = tbase + g * D;
        for (int64_t d = lane; d < D; d += 32) {
          float y;
          if (cache != nullptr) {
            y = static_cast<float>(cache[g * D + d]);
          } else {
            const float v = static_cast<float>(x[base + d]);
            const float w = static_cast<float>(weight[d]);
            const float gt = SiluFloat(static_cast<float>(gate[base + d]));
            y = RoundToDtype<scalar_t>(v * inv * w * gt);
          }
          const int iv = __float2int_rn(y / s);
          qr[g * D + d] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
        }
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// CUDA launchers
// ---------------------------------------------------------------------------
template <typename scalar_t>
void LaunchAddGemmaRmsNormCuda(const scalar_t* x, const scalar_t* residual,
                               const scalar_t* weight, scalar_t* residual_out, scalar_t* normed,
                               int64_t rows, int64_t hidden, float eps, cudaStream_t stream) {
  constexpr int kElems = RowVecTraits<scalar_t>::kElems;
  const bool vec = hidden % kElems == 0 && IsAligned16(x) && IsAligned16(residual) &&
                   IsAligned16(weight) && IsAligned16(residual_out) && IsAligned16(normed);
  const int64_t work = vec ? hidden / kElems : hidden;
  const int64_t smem_bytes = hidden * static_cast<int64_t>(sizeof(scalar_t));
  const bool use_smem = smem_bytes <= kMaxSmemBytes;
  const size_t smem = use_smem ? static_cast<size_t>(smem_bytes) : 0;
  constexpr int64_t kMaxBlocks = 65535;
  const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
  if (vec) {
    if (work <= 32) {
      AddGemmaRmsNormVecKernel<scalar_t, 32>
          <<<blocks, 32, smem, stream>>>(x, residual, weight, residual_out, normed, rows, hidden,
                                         eps, use_smem);
    } else if (work <= 64) {
      AddGemmaRmsNormVecKernel<scalar_t, 64>
          <<<blocks, 64, smem, stream>>>(x, residual, weight, residual_out, normed, rows, hidden,
                                         eps, use_smem);
    } else if (work <= 128) {
      AddGemmaRmsNormVecKernel<scalar_t, 128>
          <<<blocks, 128, smem, stream>>>(x, residual, weight, residual_out, normed, rows, hidden,
                                          eps, use_smem);
    } else {
      AddGemmaRmsNormVecKernel<scalar_t, 256>
          <<<blocks, 256, smem, stream>>>(x, residual, weight, residual_out, normed, rows, hidden,
                                          eps, use_smem);
    }
  } else {
    if (work <= 32) {
      AddGemmaRmsNormScalarKernel<scalar_t, 32>
          <<<blocks, 32, smem, stream>>>(x, residual, weight, residual_out, normed, rows, hidden,
                                         eps, use_smem);
    } else if (work <= 64) {
      AddGemmaRmsNormScalarKernel<scalar_t, 64>
          <<<blocks, 64, smem, stream>>>(x, residual, weight, residual_out, normed, rows, hidden,
                                         eps, use_smem);
    } else if (work <= 128) {
      AddGemmaRmsNormScalarKernel<scalar_t, 128>
          <<<blocks, 128, smem, stream>>>(x, residual, weight, residual_out, normed, rows, hidden,
                                          eps, use_smem);
    } else {
      AddGemmaRmsNormScalarKernel<scalar_t, 256>
          <<<blocks, 256, smem, stream>>>(x, residual, weight, residual_out, normed, rows, hidden,
                                          eps, use_smem);
    }
  }
}

template <typename scalar_t>
void LaunchRmsNormSiluMulQuantCuda(const scalar_t* x, const scalar_t* gate,
                                   const scalar_t* weight, int8_t* q, float* scale, int64_t rows,
                                   int64_t hidden, float eps, cudaStream_t stream) {
  constexpr int kElems = RowVecTraits<scalar_t>::kElems;
  const bool vec = hidden % kElems == 0 && IsAligned16(x) && IsAligned16(gate) &&
                   IsAligned16(weight) && IsAligned16(q);
  const int64_t work = vec ? hidden / kElems : hidden;
  const int64_t smem_bytes = hidden * static_cast<int64_t>(sizeof(scalar_t));
  const bool use_smem = smem_bytes <= kMaxSmemBytes;
  const size_t smem = use_smem ? static_cast<size_t>(smem_bytes) : 0;
  constexpr int64_t kMaxBlocks = 65535;
  const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
  if (vec) {
    if (work <= 32) {
      RmsNormSiluMulQuantVecKernel<scalar_t, 32>
          <<<blocks, 32, smem, stream>>>(x, gate, weight, q, scale, rows, hidden, eps, use_smem);
    } else if (work <= 64) {
      RmsNormSiluMulQuantVecKernel<scalar_t, 64>
          <<<blocks, 64, smem, stream>>>(x, gate, weight, q, scale, rows, hidden, eps, use_smem);
    } else if (work <= 128) {
      RmsNormSiluMulQuantVecKernel<scalar_t, 128>
          <<<blocks, 128, smem, stream>>>(x, gate, weight, q, scale, rows, hidden, eps, use_smem);
    } else {
      RmsNormSiluMulQuantVecKernel<scalar_t, 256>
          <<<blocks, 256, smem, stream>>>(x, gate, weight, q, scale, rows, hidden, eps, use_smem);
    }
  } else {
    if (work <= 32) {
      RmsNormSiluMulQuantScalarKernel<scalar_t, 32>
          <<<blocks, 32, smem, stream>>>(x, gate, weight, q, scale, rows, hidden, eps, use_smem);
    } else if (work <= 64) {
      RmsNormSiluMulQuantScalarKernel<scalar_t, 64>
          <<<blocks, 64, smem, stream>>>(x, gate, weight, q, scale, rows, hidden, eps, use_smem);
    } else if (work <= 128) {
      RmsNormSiluMulQuantScalarKernel<scalar_t, 128>
          <<<blocks, 128, smem, stream>>>(x, gate, weight, q, scale, rows, hidden, eps, use_smem);
    } else {
      RmsNormSiluMulQuantScalarKernel<scalar_t, 256>
          <<<blocks, 256, smem, stream>>>(x, gate, weight, q, scale, rows, hidden, eps, use_smem);
    }
  }
}

template <typename scalar_t>
void LaunchRmsNormSiluMulQuantGroupedCuda(const scalar_t* x, const scalar_t* gate,
                                          const scalar_t* weight, int8_t* q, float* scale,
                                          int64_t T, int64_t G, int64_t D, float eps,
                                          cudaStream_t stream) {
  const int64_t inv_bytes = G * static_cast<int64_t>(sizeof(float));
  TORCH_CHECK(inv_bytes <= kMaxSmemBytes, "tinyops.rmsnorm_silu_mul_quant: group count ", G,
              " is too large for the grouped kernel");
  const int64_t cache_bytes = G * D * static_cast<int64_t>(sizeof(scalar_t));
  const bool use_cache = inv_bytes + cache_bytes <= kMaxSmemBytes;
  const size_t smem = static_cast<size_t>(inv_bytes + (use_cache ? cache_bytes : 0));
  constexpr int64_t kMaxBlocks = 65535;
  const unsigned int blocks = static_cast<unsigned int>(T < kMaxBlocks ? T : kMaxBlocks);
  RmsNormSiluMulQuantGroupedKernel<scalar_t><<<blocks, kGroupedNormThreads, smem, stream>>>(
      x, gate, weight, q, scale, T, G, D, eps, use_cache);
}

template <typename scalar_t>
void LaunchGemmaRmsNormQuantCuda(const scalar_t* x, const scalar_t* weight, int8_t* q,
                                 float* scale, int64_t rows, int64_t hidden, float eps,
                                 cudaStream_t stream) {
  constexpr int kElems = RowVecTraits<scalar_t>::kElems;
  const bool vec = hidden % kElems == 0 && IsAligned16(x) && IsAligned16(weight) && IsAligned16(q);
  const int64_t work = vec ? hidden / kElems : hidden;
  const int64_t smem_bytes = hidden * static_cast<int64_t>(sizeof(scalar_t));
  const bool use_smem = smem_bytes <= kMaxSmemBytes;
  const size_t smem = use_smem ? static_cast<size_t>(smem_bytes) : 0;
  constexpr int64_t kMaxBlocks = 65535;
  const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
  if (vec) {
    if (work <= 32) {
      GemmaRmsNormQuantVecKernel<scalar_t, 32>
          <<<blocks, 32, smem, stream>>>(x, weight, q, scale, rows, hidden, eps, use_smem);
    } else if (work <= 64) {
      GemmaRmsNormQuantVecKernel<scalar_t, 64>
          <<<blocks, 64, smem, stream>>>(x, weight, q, scale, rows, hidden, eps, use_smem);
    } else if (work <= 128) {
      GemmaRmsNormQuantVecKernel<scalar_t, 128>
          <<<blocks, 128, smem, stream>>>(x, weight, q, scale, rows, hidden, eps, use_smem);
    } else {
      GemmaRmsNormQuantVecKernel<scalar_t, 256>
          <<<blocks, 256, smem, stream>>>(x, weight, q, scale, rows, hidden, eps, use_smem);
    }
  } else {
    if (work <= 32) {
      GemmaRmsNormQuantScalarKernel<scalar_t, 32>
          <<<blocks, 32, smem, stream>>>(x, weight, q, scale, rows, hidden, eps, use_smem);
    } else if (work <= 64) {
      GemmaRmsNormQuantScalarKernel<scalar_t, 64>
          <<<blocks, 64, smem, stream>>>(x, weight, q, scale, rows, hidden, eps, use_smem);
    } else if (work <= 128) {
      GemmaRmsNormQuantScalarKernel<scalar_t, 128>
          <<<blocks, 128, smem, stream>>>(x, weight, q, scale, rows, hidden, eps, use_smem);
    } else {
      GemmaRmsNormQuantScalarKernel<scalar_t, 256>
          <<<blocks, 256, smem, stream>>>(x, weight, q, scale, rows, hidden, eps, use_smem);
    }
  }
}

template <typename scalar_t>
void LaunchAddGemmaRmsNormQuantCuda(const scalar_t* x, const scalar_t* residual,
                                    const scalar_t* weight, scalar_t* residual_out, int8_t* q,
                                    float* scale, int64_t rows, int64_t hidden, float eps,
                                    cudaStream_t stream) {
  constexpr int kElems = RowVecTraits<scalar_t>::kElems;
  const bool vec = hidden % kElems == 0 && IsAligned16(x) && IsAligned16(residual) &&
                   IsAligned16(weight) && IsAligned16(residual_out) && IsAligned16(q);
  const int64_t work = vec ? hidden / kElems : hidden;
  const int64_t smem_bytes = hidden * static_cast<int64_t>(sizeof(scalar_t));
  const bool use_smem = smem_bytes <= kMaxSmemBytes;
  const size_t smem = use_smem ? static_cast<size_t>(smem_bytes) : 0;
  constexpr int64_t kMaxBlocks = 65535;
  const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
  if (vec) {
    if (work <= 32) {
      AddGemmaRmsNormQuantVecKernel<scalar_t, 32>
          <<<blocks, 32, smem, stream>>>(x, residual, weight, residual_out, q, scale, rows, hidden,
                                         eps, use_smem);
    } else if (work <= 64) {
      AddGemmaRmsNormQuantVecKernel<scalar_t, 64>
          <<<blocks, 64, smem, stream>>>(x, residual, weight, residual_out, q, scale, rows, hidden,
                                         eps, use_smem);
    } else if (work <= 128) {
      AddGemmaRmsNormQuantVecKernel<scalar_t, 128>
          <<<blocks, 128, smem, stream>>>(x, residual, weight, residual_out, q, scale, rows,
                                          hidden, eps, use_smem);
    } else {
      AddGemmaRmsNormQuantVecKernel<scalar_t, 256>
          <<<blocks, 256, smem, stream>>>(x, residual, weight, residual_out, q, scale, rows,
                                          hidden, eps, use_smem);
    }
  } else {
    if (work <= 32) {
      AddGemmaRmsNormQuantScalarKernel<scalar_t, 32>
          <<<blocks, 32, smem, stream>>>(x, residual, weight, residual_out, q, scale, rows, hidden,
                                         eps, use_smem);
    } else if (work <= 64) {
      AddGemmaRmsNormQuantScalarKernel<scalar_t, 64>
          <<<blocks, 64, smem, stream>>>(x, residual, weight, residual_out, q, scale, rows, hidden,
                                         eps, use_smem);
    } else if (work <= 128) {
      AddGemmaRmsNormQuantScalarKernel<scalar_t, 128>
          <<<blocks, 128, smem, stream>>>(x, residual, weight, residual_out, q, scale, rows,
                                          hidden, eps, use_smem);
    } else {
      AddGemmaRmsNormQuantScalarKernel<scalar_t, 256>
          <<<blocks, 256, smem, stream>>>(x, residual, weight, residual_out, q, scale, rows,
                                          hidden, eps, use_smem);
    }
  }
}

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------
void CheckNormInputs(const torch::Tensor& x, const torch::Tensor& weight, double eps,
                     const char* op) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(), op, ": expected a CPU or CUDA tensor, got device ",
              x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              op, ": unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), op, ": x must be contiguous");
  TORCH_CHECK(x.dim() >= 1, op, ": x must have at least 1 dimension");
  TORCH_CHECK(weight.is_contiguous(), op, ": weight must be contiguous");
  TORCH_CHECK(weight.dim() == 1, op, ": weight must be 1-D");
  TORCH_CHECK(weight.device() == x.device(), op, ": weight must be on the same device as x");
  TORCH_CHECK(weight.scalar_type() == x.scalar_type(),
              op, ": weight must have the same dtype as x");
  TORCH_CHECK(eps >= 0.0, op, ": eps must be non-negative, got ", eps);
  TORCH_CHECK(x.size(-1) > 0, op, ": normalized dimension must be > 0");
  TORCH_CHECK(weight.numel() == x.size(-1), op, ": weight size ", weight.numel(),
              " does not match hidden size ", x.size(-1));
}

void CheckResidual(const torch::Tensor& x, const torch::Tensor& residual, const char* op) {
  TORCH_CHECK(residual.is_cpu() || residual.is_cuda(), op,
              ": expected a CPU or CUDA residual tensor, got device ", residual.device());
  TORCH_CHECK(residual.device() == x.device(), op,
              ": residual must be on the same device as x");
  TORCH_CHECK(residual.scalar_type() == x.scalar_type(), op,
              ": residual must have the same dtype as x");
  TORCH_CHECK(residual.is_contiguous(), op, ": residual must be contiguous");
  TORCH_CHECK(residual.sizes().equals(x.sizes()), op, ": residual must have the same shape as x, got ",
              residual.sizes(), " vs ", x.sizes());
}

std::vector<int64_t> RowScaleShape(const torch::Tensor& x) {
  return std::vector<int64_t>(x.sizes().begin(), x.sizes().end() - 1);
}

int64_t NumRows(const torch::Tensor& x) {
  int64_t rows = 1;
  for (int64_t d = 0; d + 1 < x.dim(); ++d) {
    rows *= x.size(d);
  }
  return rows;
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> AddGemmaRmsNorm(const torch::Tensor& x,
                                                         const torch::Tensor& residual,
                                                         const torch::Tensor& weight, double eps,
                                                         bool inplace) {
  const char* op = "tinyops.add_gemma_rmsnorm";
  CheckNormInputs(x, weight, eps, op);
  CheckResidual(x, residual, op);
  const int64_t hidden = x.size(-1);
  const int64_t rows = NumRows(x);
  torch::Tensor residual_out = inplace ? residual : torch::empty_like(x);
  torch::Tensor normed = torch::empty_like(x);
  if (rows == 0) {
    return std::make_tuple(residual_out, normed);
  }
  const float eps_f = static_cast<float>(eps);
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                    "add_gemma_rmsnorm_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        LaunchAddGemmaRmsNormCuda<scalar_t>(
                                            x.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
                                            weight.data_ptr<scalar_t>(),
                                            residual_out.data_ptr<scalar_t>(),
                                            normed.data_ptr<scalar_t>(), rows, hidden, eps_f,
                                            stream);
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return std::make_tuple(residual_out, normed);
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                  "add_gemma_rmsnorm_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      AddGemmaRmsNormCpu<scalar_t>(
                                          x.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
                                          weight.data_ptr<scalar_t>(),
                                          residual_out.data_ptr<scalar_t>(),
                                          normed.data_ptr<scalar_t>(), rows, hidden, eps_f);
                                    }
                                  });
  return std::make_tuple(residual_out, normed);
}

std::tuple<torch::Tensor, torch::Tensor> GemmaRmsNormQuant(const torch::Tensor& x,
                                                           const torch::Tensor& weight,
                                                           double eps) {
  const char* op = "tinyops.gemma_rmsnorm_quant";
  CheckNormInputs(x, weight, eps, op);
  const int64_t hidden = x.size(-1);
  const int64_t rows = NumRows(x);
  torch::Tensor q = torch::empty(x.sizes(), x.options().dtype(at::kChar));
  torch::Tensor scale = torch::empty(RowScaleShape(x), x.options().dtype(at::kFloat));
  if (rows == 0) {
    return std::make_tuple(q, scale);
  }
  const float eps_f = static_cast<float>(eps);
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                    "gemma_rmsnorm_quant_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        LaunchGemmaRmsNormQuantCuda<scalar_t>(
                                            x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                            q.data_ptr<int8_t>(), scale.data_ptr<float>(), rows,
                                            hidden, eps_f, stream);
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return std::make_tuple(q, scale);
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                  "gemma_rmsnorm_quant_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      GemmaRmsNormQuantCpu<scalar_t>(
                                          x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                          q.data_ptr<int8_t>(), scale.data_ptr<float>(), rows,
                                          hidden, eps_f);
                                    }
                                  });
  return std::make_tuple(q, scale);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> AddGemmaRmsNormQuant(
    const torch::Tensor& x, const torch::Tensor& residual, const torch::Tensor& weight, double eps,
    bool inplace) {
  const char* op = "tinyops.add_gemma_rmsnorm_quant";
  CheckNormInputs(x, weight, eps, op);
  CheckResidual(x, residual, op);
  const int64_t hidden = x.size(-1);
  const int64_t rows = NumRows(x);
  torch::Tensor residual_out = inplace ? residual : torch::empty_like(x);
  torch::Tensor q = torch::empty(x.sizes(), x.options().dtype(at::kChar));
  torch::Tensor scale = torch::empty(RowScaleShape(x), x.options().dtype(at::kFloat));
  if (rows == 0) {
    return std::make_tuple(residual_out, q, scale);
  }
  const float eps_f = static_cast<float>(eps);
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                    "add_gemma_rmsnorm_quant_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        LaunchAddGemmaRmsNormQuantCuda<scalar_t>(
                                            x.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
                                            weight.data_ptr<scalar_t>(),
                                            residual_out.data_ptr<scalar_t>(), q.data_ptr<int8_t>(),
                                            scale.data_ptr<float>(), rows, hidden, eps_f, stream);
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return std::make_tuple(residual_out, q, scale);
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                  "add_gemma_rmsnorm_quant_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      AddGemmaRmsNormQuantCpu<scalar_t>(
                                          x.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
                                          weight.data_ptr<scalar_t>(),
                                          residual_out.data_ptr<scalar_t>(), q.data_ptr<int8_t>(),
                                          scale.data_ptr<float>(), rows, hidden, eps_f);
                                    }
                                  });
  return std::make_tuple(residual_out, q, scale);
}

std::tuple<torch::Tensor, torch::Tensor> RmsNormSiluMulQuant(const torch::Tensor& x,
                                                             const torch::Tensor& gate,
                                                             const torch::Tensor& weight,
                                                             double eps) {
  const char* op = "tinyops.rmsnorm_silu_mul_quant";
  CheckNormInputs(x, weight, eps, op);
  TORCH_CHECK(gate.device() == x.device(), op, ": gate must be on the same device as x");
  TORCH_CHECK(gate.scalar_type() == x.scalar_type(), op, ": gate must have the same dtype as x");
  TORCH_CHECK(gate.is_contiguous(), op, ": gate must be contiguous");
  TORCH_CHECK(gate.sizes().equals(x.sizes()), op, ": gate must have the same shape as x, got ",
              gate.sizes(), " vs ", x.sizes());
  const int64_t hidden = x.size(-1);
  const bool grouped = x.dim() == 3;
  // 2-D (and other non-3-D) inputs quantize per row of the flattened leading dims;
  // 3-D (T, G, D) inputs normalize each D row per group and quantize per token
  // across the flattened (G * D) row.
  const int64_t rows = grouped ? x.size(0) : NumRows(x);
  const int64_t groups = grouped ? x.size(1) : 1;
  std::vector<int64_t> scale_shape;
  if (grouped) {
    scale_shape.push_back(x.size(0));
  } else {
    scale_shape.assign(x.sizes().begin(), x.sizes().end() - 1);
  }
  torch::Tensor q = torch::empty(x.sizes(), x.options().dtype(at::kChar));
  torch::Tensor scale = torch::empty(scale_shape, x.options().dtype(at::kFloat));
  if (rows == 0) {
    return std::make_tuple(q, scale);
  }
  const float eps_f = static_cast<float>(eps);
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                    "rmsnorm_silu_mul_quant_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        if (grouped) {
                                          LaunchRmsNormSiluMulQuantGroupedCuda<scalar_t>(
                                              x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(),
                                              weight.data_ptr<scalar_t>(), q.data_ptr<int8_t>(),
                                              scale.data_ptr<float>(), rows, groups, hidden, eps_f,
                                              stream);
                                        } else {
                                          LaunchRmsNormSiluMulQuantCuda<scalar_t>(
                                              x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(),
                                              weight.data_ptr<scalar_t>(), q.data_ptr<int8_t>(),
                                              scale.data_ptr<float>(), rows, hidden, eps_f,
                                              stream);
                                        }
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return std::make_tuple(q, scale);
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                  "rmsnorm_silu_mul_quant_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      if (grouped) {
                                        RmsNormSiluMulQuantGroupedCpu<scalar_t>(
                                            x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(),
                                            weight.data_ptr<scalar_t>(), q.data_ptr<int8_t>(),
                                            scale.data_ptr<float>(), rows, groups, hidden, eps_f);
                                      } else {
                                        RmsNormSiluMulQuantCpu<scalar_t>(
                                            x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(),
                                            weight.data_ptr<scalar_t>(), q.data_ptr<int8_t>(),
                                            scale.data_ptr<float>(), rows, hidden, eps_f);
                                      }
                                    }
                                  });
  return std::make_tuple(q, scale);
}

}  // namespace tinyops
