/*!
 * \file tinyops/ops/quantize.cu
 * \brief W8A8 int8 quantization primitives and fused activation + quantization.
 *
 * Symmetric per-row int8 quantization: for each row (last-dim token / channel):
 *   scale = max_abs / 127
 *   q     = clamp(round_half_to_even(x / scale), -127, 127)   (0 when scale == 0)
 * The row dimension is the flattened leading dimensions of x (per-token for
 * activations, per-channel for weights). Dequantization multiplies back by the
 * fp32 scale; silu_and_mul_quant fuses SwiGLU with per-token quantization.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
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

constexpr int kQuantThreads = 256;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------
template <typename scalar_t>
__host__ __device__ __forceinline__ float SiluMulQuantValue(float gate, float up) {
  // Deterministic SiLU keeps the GPU activation bitwise identical to the CPU
  // expert path (see SiluMulQuantValueDet in tinyops/activation.h).
  return SiluMulQuantValueDet<scalar_t>(gate, up);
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
__device__ __forceinline__ void LoadInt8Vec(const int8_t* src, int* out) {
  if constexpr (kElems == 4) {
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(src);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out[i] = static_cast<int>(static_cast<int8_t>((raw >> (8 * i)) & 0xFFu));
    }
  } else if constexpr (kElems == 8) {
    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const uint32_t r[2] = {raw.x, raw.y};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      out[i] = static_cast<int>(static_cast<int8_t>((r[i >> 2] >> (8 * (i & 3))) & 0xFFu));
    }
  } else {
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      out[i] = static_cast<int>(src[i]);
    }
  }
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
void QuantizeRowsCpu(const scalar_t* x, int8_t* q, float* scale, int64_t rows, int64_t K) {
  for (int64_t row = 0; row < rows; ++row) {
    const scalar_t* xr = x + row * K;
    float max_abs = 0.0f;
    for (int64_t c = 0; c < K; ++c) {
      max_abs = std::max(max_abs, std::fabs(static_cast<float>(xr[c])));
    }
    const float s = max_abs / 127.0f;
    scale[row] = s;
    int8_t* qr = q + row * K;
    if (s == 0.0f) {
      for (int64_t c = 0; c < K; ++c) {
        qr[c] = 0;
      }
    } else {
      for (int64_t c = 0; c < K; ++c) {
        const float v = static_cast<float>(xr[c]) / s;
        const int iv = static_cast<int>(std::nearbyint(v));
        qr[c] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
      }
    }
  }
}

template <typename scalar_t>
void SiluAndMulQuantCpu(const scalar_t* gate, const scalar_t* up, int8_t* q, float* scale,
                        int64_t rows, int64_t K) {
  std::vector<float> tmp(static_cast<size_t>(K));
  for (int64_t row = 0; row < rows; ++row) {
    const scalar_t* gr = gate + row * K;
    const scalar_t* ur = up + row * K;
    float max_abs = 0.0f;
    for (int64_t c = 0; c < K; ++c) {
      const float y = SiluMulQuantValue<scalar_t>(static_cast<float>(gr[c]),
                                                  static_cast<float>(ur[c]));
      tmp[static_cast<size_t>(c)] = y;
      max_abs = std::max(max_abs, std::fabs(y));
    }
    const float s = max_abs / 127.0f;
    scale[row] = s;
    int8_t* qr = q + row * K;
    if (s == 0.0f) {
      for (int64_t c = 0; c < K; ++c) {
        qr[c] = 0;
      }
    } else {
      for (int64_t c = 0; c < K; ++c) {
        const int iv = static_cast<int>(std::nearbyint(tmp[static_cast<size_t>(c)] / s));
        qr[c] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
      }
    }
  }
}

template <typename out_t>
void DequantizeCpu(const int8_t* q, const float* scale, out_t* out, int64_t rows, int64_t K,
                   bool scalar_scale) {
  for (int64_t row = 0; row < rows; ++row) {
    const float s = scalar_scale ? scale[0] : scale[row];
    const int8_t* qr = q + row * K;
    out_t* orow = out + row * K;
    for (int64_t c = 0; c < K; ++c) {
      orow[c] = static_cast<out_t>(static_cast<float>(qr[c]) * s);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: quantize per row (raw input)
// ---------------------------------------------------------------------------
template <typename scalar_t, int kThreads>
__global__ void QuantizeRowKernel(const scalar_t* __restrict__ x, int8_t* __restrict__ q,
                                  float* __restrict__ scale, int64_t rows, int64_t K) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int tid = threadIdx.x;
  const scalar_t* xr = x + row * K;
  float max_abs = 0.0f;
  for (int64_t c = tid; c < K; c += kThreads) {
    max_abs = fmaxf(max_abs, fabsf(static_cast<float>(xr[c])));
  }
  __shared__ float smem[kThreads / 32];
  const float row_max = BlockReduceMax<kThreads>(max_abs, smem);
  const float s = row_max / 127.0f;
  if (tid == 0) {
    scale[row] = s;
  }
  int8_t* qr = q + row * K;
  if (s == 0.0f) {
    for (int64_t c = tid; c < K; c += kThreads) {
      qr[c] = 0;
    }
  } else {
    for (int64_t c = tid; c < K; c += kThreads) {
      const float v = static_cast<float>(xr[c]) / s;
      const int iv = __float2int_rn(v);
      qr[c] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
    }
  }
}

template <typename scalar_t, int kThreads>
__global__ void QuantizeRowVecKernel(const scalar_t* __restrict__ x, int8_t* __restrict__ q,
                                     float* __restrict__ scale, int64_t rows, int64_t K) {
  using Traits = RowVecTraits<scalar_t>;
  constexpr int kElems = Traits::kElems;
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int tid = threadIdx.x;
  const int64_t nvec = K / kElems;
  const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(x + row * K);
  float max_abs = 0.0f;
  for (int64_t i = tid; i < nvec; i += kThreads) {
    float f[kElems];
    Traits::Unpack(xv[i], f);
#pragma unroll
    for (int j = 0; j < kElems; ++j) {
      max_abs = fmaxf(max_abs, fabsf(f[j]));
    }
  }
  __shared__ float smem[kThreads / 32];
  const float row_max = BlockReduceMax<kThreads>(max_abs, smem);
  const float s = row_max / 127.0f;
  if (tid == 0) {
    scale[row] = s;
  }
  int8_t* qr = q + row * K;
  if (s == 0.0f) {
    for (int64_t i = tid; i < nvec; i += kThreads) {
      StoreInt8ZeroVec<kElems>(qr + i * kElems);
    }
  } else {
    for (int64_t i = tid; i < nvec; i += kThreads) {
      float f[kElems];
      Traits::Unpack(xv[i], f);
      int vals[kElems];
#pragma unroll
      for (int j = 0; j < kElems; ++j) {
        const int iv = __float2int_rn(f[j] / s);
        vals[j] = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
      }
      StoreInt8Vec<kElems>(qr + i * kElems, vals);
    }
  }
}

template <typename scalar_t>
void LaunchQuantizeRowsCuda(const scalar_t* x, int8_t* q, float* scale, int64_t rows, int64_t K,
                            cudaStream_t stream) {
  if (rows == 0) {
    return;
  }
  if (K == 0) {
    TINYOPS_CHECK_CUDA_ERROR(cudaMemsetAsync(scale, 0, static_cast<size_t>(rows) * sizeof(float),
                                             stream));
    return;
  }
  constexpr int kElems = RowVecTraits<scalar_t>::kElems;
  const bool vec = (K % kElems == 0) && IsAligned16(x) && IsAligned16(q);
  const unsigned int blocks = static_cast<unsigned int>(rows);
  if (vec) {
    QuantizeRowVecKernel<scalar_t, kQuantThreads>
        <<<blocks, kQuantThreads, 0, stream>>>(x, q, scale, rows, K);
  } else {
    QuantizeRowKernel<scalar_t, kQuantThreads>
        <<<blocks, kQuantThreads, 0, stream>>>(x, q, scale, rows, K);
  }
}

// ---------------------------------------------------------------------------
// CUDA: fused silu_and_mul + per-token quantize
// ---------------------------------------------------------------------------
template <typename scalar_t, int kThreads>
__global__ void SiluAndMulQuantKernel(const scalar_t* __restrict__ gate,
                                      const scalar_t* __restrict__ up, int8_t* __restrict__ q,
                                      float* __restrict__ scale, int64_t rows, int64_t K) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int tid = threadIdx.x;
  const scalar_t* gr = gate + row * K;
  const scalar_t* ur = up + row * K;
  float max_abs = 0.0f;
  for (int64_t c = tid; c < K; c += kThreads) {
    const float y = SiluMulQuantValue<scalar_t>(static_cast<float>(gr[c]),
                                                static_cast<float>(ur[c]));
    max_abs = fmaxf(max_abs, fabsf(y));
  }
  __shared__ float smem[kThreads / 32];
  const float row_max = BlockReduceMax<kThreads>(max_abs, smem);
  const float s = row_max / 127.0f;
  if (tid == 0) {
    scale[row] = s;
  }
  int8_t* qr = q + row * K;
  if (s == 0.0f) {
    for (int64_t c = tid; c < K; c += kThreads) {
      qr[c] = 0;
    }
  } else {
    for (int64_t c = tid; c < K; c += kThreads) {
      const float y = SiluMulQuantValue<scalar_t>(static_cast<float>(gr[c]),
                                                  static_cast<float>(ur[c]));
      const int iv = __float2int_rn(y / s);
      qr[c] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
    }
  }
}

template <typename scalar_t, int kThreads>
__global__ void SiluAndMulQuantVecKernel(const scalar_t* __restrict__ gate,
                                         const scalar_t* __restrict__ up,
                                         int8_t* __restrict__ q, float* __restrict__ scale,
                                         int64_t rows, int64_t K) {
  using Traits = RowVecTraits<scalar_t>;
  constexpr int kElems = Traits::kElems;
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int tid = threadIdx.x;
  const int64_t nvec = K / kElems;
  const typename Traits::Raw* gv =
      reinterpret_cast<const typename Traits::Raw*>(gate + row * K);
  const typename Traits::Raw* uv = reinterpret_cast<const typename Traits::Raw*>(up + row * K);
  float max_abs = 0.0f;
  for (int64_t i = tid; i < nvec; i += kThreads) {
    float g[kElems];
    float u[kElems];
    Traits::Unpack(gv[i], g);
    Traits::Unpack(uv[i], u);
#pragma unroll
    for (int j = 0; j < kElems; ++j) {
      max_abs = fmaxf(max_abs, fabsf(SiluMulQuantValue<scalar_t>(g[j], u[j])));
    }
  }
  __shared__ float smem[kThreads / 32];
  const float row_max = BlockReduceMax<kThreads>(max_abs, smem);
  const float s = row_max / 127.0f;
  if (tid == 0) {
    scale[row] = s;
  }
  int8_t* qr = q + row * K;
  if (s == 0.0f) {
    for (int64_t i = tid; i < nvec; i += kThreads) {
      StoreInt8ZeroVec<kElems>(qr + i * kElems);
    }
  } else {
    for (int64_t i = tid; i < nvec; i += kThreads) {
      float g[kElems];
      float u[kElems];
      Traits::Unpack(gv[i], g);
      Traits::Unpack(uv[i], u);
      int vals[kElems];
#pragma unroll
      for (int j = 0; j < kElems; ++j) {
        const int iv = __float2int_rn(SiluMulQuantValue<scalar_t>(g[j], u[j]) / s);
        vals[j] = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
      }
      StoreInt8Vec<kElems>(qr + i * kElems, vals);
    }
  }
}

template <typename scalar_t>
void LaunchSiluAndMulQuantCuda(const scalar_t* gate, const scalar_t* up, int8_t* q, float* scale,
                               int64_t rows, int64_t K, cudaStream_t stream) {
  if (rows == 0) {
    return;
  }
  if (K == 0) {
    TINYOPS_CHECK_CUDA_ERROR(cudaMemsetAsync(scale, 0, static_cast<size_t>(rows) * sizeof(float),
                                             stream));
    return;
  }
  constexpr int kElems = RowVecTraits<scalar_t>::kElems;
  const bool vec = (K % kElems == 0) && IsAligned16(gate) && IsAligned16(up) && IsAligned16(q);
  const unsigned int blocks = static_cast<unsigned int>(rows);
  if (vec) {
    SiluAndMulQuantVecKernel<scalar_t, kQuantThreads>
        <<<blocks, kQuantThreads, 0, stream>>>(gate, up, q, scale, rows, K);
  } else {
    SiluAndMulQuantKernel<scalar_t, kQuantThreads>
        <<<blocks, kQuantThreads, 0, stream>>>(gate, up, q, scale, rows, K);
  }
}

// ---------------------------------------------------------------------------
// Fused sigmoid_gate_mul + per-token quantize
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__ float SigmoidGateFloat(float x) {
#ifdef __CUDA_ARCH__
  return 1.0f / (1.0f + __expf(-x));
#else
  return 1.0f / (1.0f + std::exp(-x));
#endif
}

template <typename scalar_t>
__host__ __device__ __forceinline__ float SigmoidMulQuantValue(float x, float gate) {
  // Match sigmoid_gate_mul's rounding: y = x * sigmoid(gate) rounded to input dtype.
  return static_cast<float>(static_cast<scalar_t>(x * SigmoidGateFloat(gate)));
}

template <typename scalar_t>
void SigmoidGateMulQuantCpu(const scalar_t* x, const scalar_t* gate, int8_t* q, float* scale,
                            int64_t rows, int64_t K) {
  std::vector<float> tmp(static_cast<size_t>(K));
  for (int64_t row = 0; row < rows; ++row) {
    const scalar_t* xr = x + row * K;
    const scalar_t* gr = gate + row * K;
    float max_abs = 0.0f;
    for (int64_t c = 0; c < K; ++c) {
      const float y = SigmoidMulQuantValue<scalar_t>(static_cast<float>(xr[c]),
                                                     static_cast<float>(gr[c]));
      tmp[static_cast<size_t>(c)] = y;
      max_abs = std::max(max_abs, std::fabs(y));
    }
    const float s = max_abs / 127.0f;
    scale[row] = s;
    int8_t* qr = q + row * K;
    if (s == 0.0f) {
      for (int64_t c = 0; c < K; ++c) {
        qr[c] = 0;
      }
    } else {
      for (int64_t c = 0; c < K; ++c) {
        const int iv = static_cast<int>(std::nearbyint(tmp[static_cast<size_t>(c)] / s));
        qr[c] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
      }
    }
  }
}

template <typename scalar_t, int kThreads>
__global__ void SigmoidGateMulQuantKernel(const scalar_t* __restrict__ x,
                                          const scalar_t* __restrict__ gate,
                                          int8_t* __restrict__ q, float* __restrict__ scale,
                                          int64_t rows, int64_t K) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int tid = threadIdx.x;
  const scalar_t* xr = x + row * K;
  const scalar_t* gr = gate + row * K;
  float max_abs = 0.0f;
  for (int64_t c = tid; c < K; c += kThreads) {
    const float y = SigmoidMulQuantValue<scalar_t>(static_cast<float>(xr[c]),
                                                   static_cast<float>(gr[c]));
    max_abs = fmaxf(max_abs, fabsf(y));
  }
  __shared__ float smem[kThreads / 32];
  const float row_max = BlockReduceMax<kThreads>(max_abs, smem);
  const float s = row_max / 127.0f;
  if (tid == 0) {
    scale[row] = s;
  }
  int8_t* qr = q + row * K;
  if (s == 0.0f) {
    for (int64_t c = tid; c < K; c += kThreads) {
      qr[c] = 0;
    }
  } else {
    for (int64_t c = tid; c < K; c += kThreads) {
      const float y = SigmoidMulQuantValue<scalar_t>(static_cast<float>(xr[c]),
                                                     static_cast<float>(gr[c]));
      const int iv = __float2int_rn(y / s);
      qr[c] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
    }
  }
}

template <typename scalar_t, int kThreads>
__global__ void SigmoidGateMulQuantVecKernel(const scalar_t* __restrict__ x,
                                             const scalar_t* __restrict__ gate,
                                             int8_t* __restrict__ q, float* __restrict__ scale,
                                             int64_t rows, int64_t K) {
  using Traits = RowVecTraits<scalar_t>;
  constexpr int kElems = Traits::kElems;
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int tid = threadIdx.x;
  const int64_t nvec = K / kElems;
  const typename Traits::Raw* xv =
      reinterpret_cast<const typename Traits::Raw*>(x + row * K);
  const typename Traits::Raw* gv =
      reinterpret_cast<const typename Traits::Raw*>(gate + row * K);
  __shared__ float smem[kThreads / 32];
  if (nvec <= kThreads) {
    // Single pass: keep the gated values in registers across the max reduction.
    float y[kElems];
#pragma unroll
    for (int j = 0; j < kElems; ++j) {
      y[j] = 0.0f;
    }
    float max_abs = 0.0f;
    if (tid < nvec) {
      float xf[kElems];
      float gf[kElems];
      Traits::Unpack(xv[tid], xf);
      Traits::Unpack(gv[tid], gf);
#pragma unroll
      for (int j = 0; j < kElems; ++j) {
        y[j] = SigmoidMulQuantValue<scalar_t>(xf[j], gf[j]);
        max_abs = fmaxf(max_abs, fabsf(y[j]));
      }
    }
    const float row_max = BlockReduceMax<kThreads>(max_abs, smem);
    const float s = row_max / 127.0f;
    if (tid == 0) {
      scale[row] = s;
    }
    if (tid < nvec) {
      int8_t* qr = q + row * K;
      int vals[kElems];
#pragma unroll
      for (int j = 0; j < kElems; ++j) {
        const int iv = s == 0.0f ? 0 : __float2int_rn(y[j] / s);
        vals[j] = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
      }
      StoreInt8Vec<kElems>(qr + tid * kElems, vals);
    }
    return;
  }
  float max_abs = 0.0f;
  for (int64_t i = tid; i < nvec; i += kThreads) {
    float xf[kElems];
    float gf[kElems];
    Traits::Unpack(xv[i], xf);
    Traits::Unpack(gv[i], gf);
#pragma unroll
    for (int j = 0; j < kElems; ++j) {
      max_abs = fmaxf(max_abs, fabsf(SigmoidMulQuantValue<scalar_t>(xf[j], gf[j])));
    }
  }
  const float row_max = BlockReduceMax<kThreads>(max_abs, smem);
  const float s = row_max / 127.0f;
  if (tid == 0) {
    scale[row] = s;
  }
  int8_t* qr = q + row * K;
  if (s == 0.0f) {
    for (int64_t i = tid; i < nvec; i += kThreads) {
      StoreInt8ZeroVec<kElems>(qr + i * kElems);
    }
  } else {
    for (int64_t i = tid; i < nvec; i += kThreads) {
      float xf[kElems];
      float gf[kElems];
      Traits::Unpack(xv[i], xf);
      Traits::Unpack(gv[i], gf);
      int vals[kElems];
#pragma unroll
      for (int j = 0; j < kElems; ++j) {
        const int iv = __float2int_rn(SigmoidMulQuantValue<scalar_t>(xf[j], gf[j]) / s);
        vals[j] = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
      }
      StoreInt8Vec<kElems>(qr + i * kElems, vals);
    }
  }
}

template <typename scalar_t>
void LaunchSigmoidGateMulQuantCuda(const scalar_t* x, const scalar_t* gate, int8_t* q,
                                   float* scale, int64_t rows, int64_t K, cudaStream_t stream) {
  if (rows == 0) {
    return;
  }
  if (K == 0) {
    TINYOPS_CHECK_CUDA_ERROR(cudaMemsetAsync(scale, 0, static_cast<size_t>(rows) * sizeof(float),
                                             stream));
    return;
  }
  constexpr int kElems = RowVecTraits<scalar_t>::kElems;
  const bool vec = (K % kElems == 0) && IsAligned16(x) && IsAligned16(gate) && IsAligned16(q);
  const unsigned int blocks = static_cast<unsigned int>(rows);
  if (vec) {
    SigmoidGateMulQuantVecKernel<scalar_t, kQuantThreads>
        <<<blocks, kQuantThreads, 0, stream>>>(x, gate, q, scale, rows, K);
  } else {
    SigmoidGateMulQuantKernel<scalar_t, kQuantThreads>
        <<<blocks, kQuantThreads, 0, stream>>>(x, gate, q, scale, rows, K);
  }
}

// ---------------------------------------------------------------------------
// CUDA: dequantize
// ---------------------------------------------------------------------------
template <typename out_t>
__global__ void DequantizeKernel(const int8_t* __restrict__ q, const float* __restrict__ scale,
                                 out_t* __restrict__ out, int64_t K, int64_t total,
                                 bool scalar_scale) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t row = idx / K;
    const int64_t c = idx - row * K;
    const float s = scalar_scale ? scale[0] : scale[row];
    out[idx] = static_cast<out_t>(static_cast<float>(q[idx]) * s);
  }
}

template <typename out_t, int kElems>
__global__ void DequantizeVecKernel(const int8_t* __restrict__ q, const float* __restrict__ scale,
                                    out_t* __restrict__ out, int64_t nvec, int64_t total,
                                    bool scalar_scale) {
  using Traits = RowVecTraits<out_t>;
  const int64_t K = nvec * kElems;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t row = idx / nvec;
    const int64_t col = (idx - row * nvec) * kElems;
    const float s = scalar_scale ? scale[0] : scale[row];
    int vals[kElems];
    LoadInt8Vec<kElems>(q + row * K + col, vals);
    float f[kElems];
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      f[i] = static_cast<float>(vals[i]) * s;
    }
    *reinterpret_cast<typename Traits::Raw*>(out + row * K + col) = Traits::Pack(f);
  }
}

template <typename out_t>
void LaunchDequantizeCuda(const int8_t* q, const float* scale, out_t* out, int64_t rows,
                          int64_t K, bool scalar_scale, cudaStream_t stream) {
  if (rows == 0 || K == 0) {
    return;
  }
  constexpr int kElems = RowVecTraits<out_t>::kElems;
  const bool vec = (K % kElems == 0) && IsAligned16(q) && IsAligned16(out);
  if (vec) {
    const int64_t nvec = K / kElems;
    const int64_t total = rows * nvec;
    DequantizeVecKernel<out_t, kElems><<<NumBlocks(total), kQuantThreads, 0, stream>>>(
        q, scale, out, nvec, total, scalar_scale);
  } else {
    const int64_t total = rows * K;
    DequantizeKernel<out_t><<<NumBlocks(total), kQuantThreads, 0, stream>>>(q, scale, out, K,
                                                                            total, scalar_scale);
  }
}

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------
void CheckFloatInput(const torch::Tensor& x, const char* op, const char* name) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(), op, ": expected a CPU or CUDA tensor, got device ",
              x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              op, ": unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), op, ": ", name, " must be contiguous");
  TORCH_CHECK(x.dim() >= 1, op, ": ", name, " must have at least 1 dimension, got ", x.sizes());
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> QuantizePerToken(const torch::Tensor& x) {
  CheckFloatInput(x, "tinyops.quantize_per_token", "x");
  const int64_t dim = x.dim();
  const int64_t K = x.size(dim - 1);
  std::vector<int64_t> scale_shape(x.sizes().begin(), x.sizes().end() - 1);
  int64_t rows = 1;
  for (int64_t d = 0; d + 1 < dim; ++d) {
    rows *= x.size(d);
  }
  torch::Tensor q = torch::empty(x.sizes(), x.options().dtype(at::kChar));
  torch::Tensor scale = torch::empty(scale_shape, x.options().dtype(at::kFloat));
  if (rows == 0) {
    return std::make_tuple(q, scale);
  }
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                    "quantize_per_token_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        LaunchQuantizeRowsCuda<scalar_t>(
                                            x.data_ptr<scalar_t>(), q.data_ptr<int8_t>(),
                                            scale.data_ptr<float>(), rows, K, stream);
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return std::make_tuple(q, scale);
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                  "quantize_per_token_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      QuantizeRowsCpu<scalar_t>(x.data_ptr<scalar_t>(),
                                                                q.data_ptr<int8_t>(),
                                                                scale.data_ptr<float>(), rows, K);
                                    }
                                  });
  return std::make_tuple(q, scale);
}

std::tuple<torch::Tensor, torch::Tensor> QuantizePerChannel(const torch::Tensor& w) {
  CheckFloatInput(w, "tinyops.quantize_per_channel", "w");
  TORCH_CHECK(w.dim() == 2, "tinyops.quantize_per_channel: w must be 2-D (N, K), got ",
              w.sizes());
  const int64_t N = w.size(0);
  const int64_t K = w.size(1);
  torch::Tensor q = torch::empty(w.sizes(), w.options().dtype(at::kChar));
  torch::Tensor scale = torch::empty({N}, w.options().dtype(at::kFloat));
  if (N == 0) {
    return std::make_tuple(q, scale);
  }
  if (w.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(w.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, w.scalar_type(),
                                    "quantize_per_channel_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        LaunchQuantizeRowsCuda<scalar_t>(
                                            w.data_ptr<scalar_t>(), q.data_ptr<int8_t>(),
                                            scale.data_ptr<float>(), N, K, stream);
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return std::make_tuple(q, scale);
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, w.scalar_type(),
                                  "quantize_per_channel_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      QuantizeRowsCpu<scalar_t>(w.data_ptr<scalar_t>(),
                                                                q.data_ptr<int8_t>(),
                                                                scale.data_ptr<float>(), N, K);
                                    }
                                  });
  return std::make_tuple(q, scale);
}

torch::Tensor Dequantize(const torch::Tensor& q, const torch::Tensor& scale,
                         const std::optional<at::ScalarType>& out_dtype) {
  TORCH_CHECK(q.is_cpu() || q.is_cuda(), "tinyops.dequantize: expected a CPU or CUDA tensor, "
              "got device ", q.device());
  TORCH_CHECK(q.scalar_type() == at::kChar, "tinyops.dequantize: q must be int8, got ",
              q.scalar_type());
  TORCH_CHECK(q.is_contiguous(), "tinyops.dequantize: q must be contiguous");
  TORCH_CHECK(q.dim() >= 1, "tinyops.dequantize: q must have at least 1 dimension, got ",
              q.sizes());
  TORCH_CHECK(scale.device() == q.device(),
              "tinyops.dequantize: scale must be on the same device as q");
  TORCH_CHECK(scale.scalar_type() == at::kFloat, "tinyops.dequantize: scale must be float32, got ",
              scale.scalar_type());
  TORCH_CHECK(scale.is_contiguous(), "tinyops.dequantize: scale must be contiguous");
  const at::ScalarType out_st = out_dtype.value_or(at::kFloat);
  TORCH_CHECK(out_st == at::kFloat || out_st == at::kHalf || out_st == at::kBFloat16,
              "tinyops.dequantize: out_dtype must be float32, float16 or bfloat16, got ", out_st);

  const int64_t dim = q.dim();
  const int64_t K = q.size(dim - 1);
  std::vector<int64_t> row_shape(q.sizes().begin(), q.sizes().end() - 1);
  const bool per_row = scale.sizes().equals(row_shape);
  TORCH_CHECK(per_row || scale.numel() == 1,
              "tinyops.dequantize: scale must have shape ", row_shape, " (per-row) or be a "
              "scalar, got ", scale.sizes());
  const bool scalar_scale = !per_row;
  int64_t rows = 1;
  for (int64_t d = 0; d + 1 < dim; ++d) {
    rows *= q.size(d);
  }

  torch::Tensor out = torch::empty(q.sizes(), q.options().dtype(out_st));
  if (rows == 0 || K == 0) {
    return out;
  }
  if (q.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_st, "dequantize_cuda", [&] {
      if constexpr (!std::is_same_v<scalar_t, double>) {
        LaunchDequantizeCuda<scalar_t>(q.data_ptr<int8_t>(), scale.data_ptr<float>(),
                                       out.data_ptr<scalar_t>(), rows, K, scalar_scale, stream);
      }
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_st, "dequantize_cpu", [&] {
    if constexpr (!std::is_same_v<scalar_t, double>) {
      DequantizeCpu<scalar_t>(q.data_ptr<int8_t>(), scale.data_ptr<float>(),
                              out.data_ptr<scalar_t>(), rows, K, scalar_scale);
    }
  });
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> SiluAndMulQuant(const torch::Tensor& gate,
                                                         const torch::Tensor& up) {
  CheckFloatInput(gate, "tinyops.silu_and_mul_quant", "gate");
  CheckFloatInput(up, "tinyops.silu_and_mul_quant", "up");
  TORCH_CHECK(up.device() == gate.device(),
              "tinyops.silu_and_mul_quant: gate and up must be on the same device, got ",
              gate.device(), " and ", up.device());
  TORCH_CHECK(up.scalar_type() == gate.scalar_type(),
              "tinyops.silu_and_mul_quant: gate and up must have the same dtype, got ",
              gate.scalar_type(), " and ", up.scalar_type());
  TORCH_CHECK(gate.sizes().equals(up.sizes()),
              "tinyops.silu_and_mul_quant: gate and up must have the same shape, got ",
              gate.sizes(), " and ", up.sizes());

  const int64_t dim = gate.dim();
  const int64_t K = gate.size(dim - 1);
  std::vector<int64_t> scale_shape(gate.sizes().begin(), gate.sizes().end() - 1);
  int64_t rows = 1;
  for (int64_t d = 0; d + 1 < dim; ++d) {
    rows *= gate.size(d);
  }
  torch::Tensor q = torch::empty(gate.sizes(), gate.options().dtype(at::kChar));
  torch::Tensor scale = torch::empty(scale_shape, gate.options().dtype(at::kFloat));
  if (rows == 0) {
    return std::make_tuple(q, scale);
  }
  if (gate.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(gate.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, gate.scalar_type(),
                                    "silu_and_mul_quant_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        LaunchSiluAndMulQuantCuda<scalar_t>(
                                            gate.data_ptr<scalar_t>(), up.data_ptr<scalar_t>(),
                                            q.data_ptr<int8_t>(), scale.data_ptr<float>(), rows, K,
                                            stream);
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return std::make_tuple(q, scale);
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, gate.scalar_type(),
                                  "silu_and_mul_quant_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      SiluAndMulQuantCpu<scalar_t>(
                                          gate.data_ptr<scalar_t>(), up.data_ptr<scalar_t>(),
                                          q.data_ptr<int8_t>(), scale.data_ptr<float>(), rows, K);
                                    }
                                  });
  return std::make_tuple(q, scale);
}

std::tuple<torch::Tensor, torch::Tensor> SigmoidGateMulQuant(const torch::Tensor& x,
                                                             const torch::Tensor& gate) {
  CheckFloatInput(x, "tinyops.sigmoid_gate_mul_quant", "x");
  CheckFloatInput(gate, "tinyops.sigmoid_gate_mul_quant", "gate");
  TORCH_CHECK(gate.device() == x.device(),
              "tinyops.sigmoid_gate_mul_quant: x and gate must be on the same device, got ",
              x.device(), " and ", gate.device());
  TORCH_CHECK(gate.scalar_type() == x.scalar_type(),
              "tinyops.sigmoid_gate_mul_quant: x and gate must have the same dtype, got ",
              x.scalar_type(), " and ", gate.scalar_type());
  TORCH_CHECK(gate.sizes().equals(x.sizes()),
              "tinyops.sigmoid_gate_mul_quant: x and gate must have the same shape, got ",
              x.sizes(), " and ", gate.sizes());
  TORCH_CHECK(x.dim() >= 1,
              "tinyops.sigmoid_gate_mul_quant: x must have at least 1 dimension");

  const int64_t dim = x.dim();
  const int64_t K = x.size(dim - 1);
  std::vector<int64_t> scale_shape(x.sizes().begin(), x.sizes().end() - 1);
  int64_t rows = 1;
  for (int64_t d = 0; d + 1 < dim; ++d) {
    rows *= x.size(d);
  }
  torch::Tensor q = torch::empty(x.sizes(), x.options().dtype(at::kChar));
  torch::Tensor scale = torch::empty(scale_shape, x.options().dtype(at::kFloat));
  if (rows == 0) {
    return std::make_tuple(q, scale);
  }
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                    "sigmoid_gate_mul_quant_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        LaunchSigmoidGateMulQuantCuda<scalar_t>(
                                            x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(),
                                            q.data_ptr<int8_t>(), scale.data_ptr<float>(), rows, K,
                                            stream);
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return std::make_tuple(q, scale);
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                  "sigmoid_gate_mul_quant_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      SigmoidGateMulQuantCpu<scalar_t>(
                                          x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(),
                                          q.data_ptr<int8_t>(), scale.data_ptr<float>(), rows, K);
                                    }
                                  });
  return std::make_tuple(q, scale);
}

}  // namespace tinyops
