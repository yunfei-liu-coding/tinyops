/*!
 * \file tinyops/ops/awq.cu
 * \brief AWQ int4 format layer: nibble pack / unpack (AWQ order), AWQ weight
 *        quantization, AWQ dequantization, and symmetric per-token per-group
 *        int8 activation quantization (W4A8 helper).
 *
 * AWQ layout (matching AutoAWQ / vLLM / sglang):
 *   qweight  int32  (K, N / 8)      8 output columns n packed per int32
 *   scales   T      (K / G, N)      per-group per-output-channel scale
 *   qzeros   int32  (K / G, N / 8)  zero points (0..15) in the same nibble order
 * Nibble order: output column c (0..7) lives in nibble (c & 1) * 4 + (c >> 1).
 * Dequantization: w[k, n] = (q[k, n] - zp[k / G, n]) * scale[k / G, n].
 *
 * Weight quantization (w is (N, K), per group g of G input channels and output
 * channel n, computed in fp32, scale rounded to w's dtype before use):
 *   asymmetric: scale = max(max - min, 1e-5) / 15, zp = clamp(rint(-min / scale), 0, 15)
 *   symmetric : scale = max(max(|min|, |max|), 1e-8) / 7, zp = 8
 *   q = clamp(rint(w / scale) + zp, 0, 15)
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

#include "tinyops/awq.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

constexpr int kThreads = 128;

// ---------------------------------------------------------------------------
// Scalar conversions and 8-element vector loads / stores (device)
// ---------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void Load8AsFloat(const T* p, float out[8]) {
  using Traits = RowVecTraits<T>;
  Traits::Unpack(*reinterpret_cast<const typename Traits::Raw*>(p), out);
  if constexpr (Traits::kElems == 4) {
    Traits::Unpack(*reinterpret_cast<const typename Traits::Raw*>(p + 4), out + 4);
  }
}

template <typename T>
__device__ __forceinline__ void Store8FromFloat(T* p, const float in[8]) {
  using Traits = RowVecTraits<T>;
  *reinterpret_cast<typename Traits::Raw*>(p) = Traits::Pack(in);
  if constexpr (Traits::kElems == 4) {
    *reinterpret_cast<typename Traits::Raw*>(p + 4) = Traits::Pack(in + 4);
  }
}

// ---------------------------------------------------------------------------
// AWQ scale / zero-point helpers (host and device)
// ---------------------------------------------------------------------------
template <typename T>
inline float HostAwqScaleZp(float mn, float mx, bool symmetric, int* zp) {
  float s_raw;
  if (symmetric) {
    s_raw = std::max(std::max(std::fabs(mn), std::fabs(mx)), 1e-8f) / 7.0f;
  } else {
    s_raw = std::max(mx - mn, 1e-5f) / 15.0f;
  }
  const T s_stored = static_cast<T>(s_raw);
  const float s = static_cast<float>(s_stored);
  if (symmetric) {
    *zp = 8;
  } else {
    int z = 0;
    if (s > 0.0f) {
      z = static_cast<int>(std::nearbyint(-mn / s));
    }
    *zp = z < 0 ? 0 : (z > 15 ? 15 : z);
  }
  return s;
}

template <typename T>
__device__ __forceinline__ float DeviceAwqScaleZp(float mn, float mx, bool symmetric, int* zp) {
  float s_raw;
  if (symmetric) {
    s_raw = fmaxf(fmaxf(fabsf(mn), fabsf(mx)), 1e-8f) / 7.0f;
  } else {
    s_raw = fmaxf(mx - mn, 1e-5f) / 15.0f;
  }
  const T s_stored = static_cast<T>(s_raw);
  const float s = static_cast<float>(s_stored);
  if (symmetric) {
    *zp = 8;
  } else {
    int z = 0;
    if (s > 0.0f) {
      z = __float2int_rn(-mn / s);
    }
    *zp = z < 0 ? 0 : (z > 15 ? 15 : z);
  }
  return s;
}

inline int HostQuantizeVal(float v, float s, int zp) {
  if (s == 0.0f) {
    return zp;
  }
  const int q = static_cast<int>(std::nearbyint(v / s)) + zp;
  return q < 0 ? 0 : (q > 15 ? 15 : q);
}

__device__ __forceinline__ int DeviceQuantizeVal(float v, float s, int zp) {
  if (s == 0.0f) {
    return zp;
  }
  const int q = __float2int_rn(v / s) + zp;
  return q < 0 ? 0 : (q > 15 ? 15 : q);
}

// ---------------------------------------------------------------------------
// pack_int4 / unpack_int4
// ---------------------------------------------------------------------------
void PackInt4Cpu(const int8_t* x, int32_t* out, int64_t total, bool is_signed) {
  for (int64_t idx = 0; idx < total; ++idx) {
    int v[8];
    for (int c = 0; c < 8; ++c) {
      const int byte = is_signed
                           ? static_cast<int>(x[idx * 8 + c])
                           : static_cast<int>(
                                 reinterpret_cast<const uint8_t*>(x)[idx * 8 + c]);
      v[c] = byte & 0xF;
    }
    out[idx] = AwqPack8(v);
  }
}

__global__ void PackInt4Kernel(const int8_t* __restrict__ x, int32_t* __restrict__ out,
                               int64_t total) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const uint2 raw = *reinterpret_cast<const uint2*>(x + idx * 8);
    int v[8];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      v[c] = static_cast<int>((raw.x >> (8 * c)) & 0xFu);
      v[c + 4] = static_cast<int>((raw.y >> (8 * c)) & 0xFu);
    }
    out[idx] = AwqPack8(v);
  }
}

void UnpackInt4Cpu(const int32_t* packed, int8_t* out, int64_t total) {
  for (int64_t idx = 0; idx < total; ++idx) {
    const int32_t p = packed[idx];
    for (int c = 0; c < 8; ++c) {
      out[idx * 8 + c] = static_cast<int8_t>(AwqGetNibble(p, c));
    }
  }
}

__global__ void UnpackInt4Kernel(const int32_t* __restrict__ packed, int8_t* __restrict__ out,
                                 int64_t total) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int32_t p = packed[idx];
    uint32_t lo = 0;
    uint32_t hi = 0;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      lo |= static_cast<uint32_t>(AwqGetNibble(p, c)) << (8 * c);
      hi |= static_cast<uint32_t>(AwqGetNibble(p, c + 4)) << (8 * c);
    }
    *reinterpret_cast<uint2*>(out + idx * 8) = make_uint2(lo, hi);
  }
}

// ---------------------------------------------------------------------------
// quantize_awq_weight
// ---------------------------------------------------------------------------
template <typename T>
void QuantizeAwqWeightCpu(const T* w, int32_t* qweight, T* scales, int32_t* qzeros, int64_t N,
                          int64_t K, int64_t G, int64_t groups, bool symmetric) {
  const int64_t J = N / 8;
  std::vector<float> sc(static_cast<size_t>(N));
  std::vector<int> zp(static_cast<size_t>(N));
  for (int64_t g = 0; g < groups; ++g) {
    for (int64_t n = 0; n < N; ++n) {
      const T* row = w + n * K + g * G;
      float mn = static_cast<float>(row[0]);
      float mx = mn;
      for (int64_t kk = 1; kk < G; ++kk) {
        const float v = static_cast<float>(row[kk]);
        mn = std::min(mn, v);
        mx = std::max(mx, v);
      }
      int z = 0;
      const float s = HostAwqScaleZp<T>(mn, mx, symmetric, &z);
      sc[static_cast<size_t>(n)] = s;
      zp[static_cast<size_t>(n)] = z;
      scales[g * N + n] = static_cast<T>(s);
    }
    for (int64_t j = 0; j < J; ++j) {
      int z[8];
      for (int c = 0; c < 8; ++c) {
        z[c] = zp[static_cast<size_t>(8 * j + c)];
      }
      qzeros[g * J + j] = AwqPack8(z);
    }
    for (int64_t kk = 0; kk < G; ++kk) {
      const int64_t k = g * G + kk;
      for (int64_t j = 0; j < J; ++j) {
        int q[8];
        for (int c = 0; c < 8; ++c) {
          const int64_t n = 8 * j + c;
          const float v = static_cast<float>(w[n * K + k]);
          q[c] = HostQuantizeVal(v, sc[static_cast<size_t>(n)], zp[static_cast<size_t>(n)]);
        }
        qweight[k * J + j] = AwqPack8(q);
      }
    }
  }
}

template <typename T>
__global__ void QuantizeAwqWeightKernel(const T* __restrict__ w, int32_t* __restrict__ qweight,
                                        T* __restrict__ scales, int32_t* __restrict__ qzeros,
                                        int64_t N, int64_t K, int64_t G, int64_t J,
                                        bool symmetric) {
  const int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t g = blockIdx.y;
  if (j >= J) {
    return;
  }
  float sc[8];
  int zp[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const int64_t n = 8 * j + c;
    const T* row = w + n * K + g * G;
    float mn = static_cast<float>(row[0]);
    float mx = mn;
    for (int64_t kk = 1; kk < G; ++kk) {
      const float v = static_cast<float>(row[kk]);
      mn = fminf(mn, v);
      mx = fmaxf(mx, v);
    }
    int z = 0;
    const float s = DeviceAwqScaleZp<T>(mn, mx, symmetric, &z);
    sc[c] = s;
    zp[c] = z;
  }
  Store8FromFloat<T>(scales + g * N + j * 8, sc);
  qzeros[g * J + j] = AwqPack8(zp);
  const int64_t k_base = g * G;
  for (int64_t kk = 0; kk < G; ++kk) {
    const int64_t k = k_base + kk;
    int q[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const float v = static_cast<float>(w[(8 * j + c) * K + k]);
      q[c] = DeviceQuantizeVal(v, sc[c], zp[c]);
    }
    qweight[k * J + j] = AwqPack8(q);
  }
}

// ---------------------------------------------------------------------------
// awq_dequantize
// ---------------------------------------------------------------------------
template <typename T>
void AwqDequantizeCpu(const int32_t* qweight, const T* scales, const int32_t* qzeros, T* out,
                      int64_t K, int64_t J, int64_t G) {
  const int64_t N = J * 8;
  for (int64_t k = 0; k < K; ++k) {
    const int64_t g = k / G;
    for (int64_t j = 0; j < J; ++j) {
      const int32_t qw = qweight[k * J + j];
      const int32_t zp = qzeros[g * J + j];
      for (int c = 0; c < 8; ++c) {
        const int64_t n = 8 * j + c;
        const int q = AwqGetNibble(qw, c);
        const int z = AwqGetNibble(zp, c);
        const float v = static_cast<float>(q - z) * static_cast<float>(scales[g * N + n]);
        out[k * N + n] = static_cast<T>(v);
      }
    }
  }
}

template <typename T>
__global__ void AwqDequantizeKernel(const int32_t* __restrict__ qweight,
                                    const T* __restrict__ scales,
                                    const int32_t* __restrict__ qzeros, T* __restrict__ out,
                                    int64_t K, int64_t J, int64_t G) {
  const int64_t total = K * J;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t N = J * 8;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t k = idx / J;
    const int64_t j = idx - k * J;
    const int64_t g = k / G;
    const int32_t qw = qweight[idx];
    const int32_t zp = qzeros[g * J + j];
    float s[8];
    Load8AsFloat<T>(scales + g * N + j * 8, s);
    float v[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int q = AwqGetNibble(qw, c);
      const int z = AwqGetNibble(zp, c);
      v[c] = static_cast<float>(q - z) * s[c];
    }
    Store8FromFloat<T>(out + k * N + j * 8, v);
  }
}

// ---------------------------------------------------------------------------
// quantize_per_token_group_int8
// ---------------------------------------------------------------------------
template <typename T>
void QuantizeTokenGroupCpu(const T* x, int8_t* q, float* scale, int64_t M, int64_t K, int64_t G,
                           int64_t groups) {
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t g = 0; g < groups; ++g) {
      const T* xr = x + m * K + g * G;
      float max_abs = 0.0f;
      for (int64_t kk = 0; kk < G; ++kk) {
        max_abs = std::max(max_abs, std::fabs(static_cast<float>(xr[kk])));
      }
      const float s = max_abs / 127.0f;
      scale[m * groups + g] = s;
      int8_t* qr = q + m * K + g * G;
      if (s == 0.0f) {
        for (int64_t kk = 0; kk < G; ++kk) {
          qr[kk] = 0;
        }
      } else {
        for (int64_t kk = 0; kk < G; ++kk) {
          const int iv = static_cast<int>(std::nearbyint(static_cast<float>(xr[kk]) / s));
          qr[kk] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
        }
      }
    }
  }
}

template <typename T>
__global__ void QuantizeTokenGroupKernel(const T* __restrict__ x, int8_t* __restrict__ q,
                                         float* __restrict__ scale, int64_t M, int64_t K,
                                         int64_t G, int64_t groups) {
  const int64_t warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int64_t m = warp / groups;
  if (m >= M) {
    return;
  }
  const int64_t g = warp - m * groups;
  const int lane = threadIdx.x & 31;
  const T* xr = x + m * K + g * G;
  float max_abs = 0.0f;
  for (int64_t kk = lane; kk < G; kk += 32) {
    max_abs = fmaxf(max_abs, fabsf(static_cast<float>(xr[kk])));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, offset));
  }
  const float s = max_abs / 127.0f;
  if (lane == 0) {
    scale[m * groups + g] = s;
  }
  int8_t* qr = q + m * K + g * G;
  if (s == 0.0f) {
    for (int64_t kk = lane; kk < G; kk += 32) {
      qr[kk] = 0;
    }
  } else {
    for (int64_t kk = lane; kk < G; kk += 32) {
      const int iv = __float2int_rn(static_cast<float>(xr[kk]) / s);
      qr[kk] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA launchers
// ---------------------------------------------------------------------------
template <typename T>
void LaunchQuantizeAwqWeightCuda(const T* w, int32_t* qweight, T* scales, int32_t* qzeros,
                                 int64_t N, int64_t K, int64_t G, int64_t groups,
                                 bool symmetric, cudaStream_t stream) {
  const int64_t J = N / 8;
  const dim3 grid(static_cast<unsigned int>(CeilDiv(J, kThreads)),
                  static_cast<unsigned int>(groups));
  QuantizeAwqWeightKernel<T><<<grid, kThreads, 0, stream>>>(w, qweight, scales, qzeros, N, K, G,
                                                            J, symmetric);
}

template <typename T>
void LaunchAwqDequantizeCuda(const int32_t* qweight, const T* scales, const int32_t* qzeros,
                             T* out, int64_t K, int64_t J, int64_t G, cudaStream_t stream) {
  const int64_t total = K * J;
  AwqDequantizeKernel<T><<<NumBlocks(total), kThreads, 0, stream>>>(qweight, scales, qzeros, out,
                                                                    K, J, G);
}

template <typename T>
void LaunchQuantizeTokenGroupCuda(const T* x, int8_t* q, float* scale, int64_t M, int64_t K,
                                  int64_t G, int64_t groups, cudaStream_t stream) {
  const int64_t warps = M * groups;
  const unsigned int blocks = static_cast<unsigned int>(CeilDiv(warps, 4));
  QuantizeTokenGroupKernel<T><<<blocks, kThreads, 0, stream>>>(x, q, scale, M, K, G, groups);
}

}  // namespace

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------
torch::Tensor PackInt4(const torch::Tensor& x) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.pack_int4: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.scalar_type() == at::kChar || x.scalar_type() == at::kByte,
              "tinyops.pack_int4: x must be int8 or uint8, got ", x.scalar_type());
  TORCH_CHECK(x.is_contiguous(), "tinyops.pack_int4: x must be contiguous");
  TORCH_CHECK(x.dim() >= 1, "tinyops.pack_int4: x must have at least 1 dimension, got ",
              x.sizes());
  const int64_t K = x.size(x.dim() - 1);
  TORCH_CHECK(K % 8 == 0, "tinyops.pack_int4: last dim must be a multiple of 8, got ", K);
  std::vector<int64_t> out_shape(x.sizes().begin(), x.sizes().end() - 1);
  out_shape.push_back(K / 8);
  torch::Tensor out = torch::empty(out_shape, x.options().dtype(at::kInt));
  const int64_t total = out.numel();
  if (total == 0) {
    return out;
  }
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    PackInt4Kernel<<<NumBlocks(total), kThreads, 0, stream>>>(
        static_cast<const int8_t*>(x.data_ptr()), out.data_ptr<int32_t>(), total);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }
  PackInt4Cpu(static_cast<const int8_t*>(x.data_ptr()), out.data_ptr<int32_t>(), total,
              x.scalar_type() == at::kChar);
  return out;
}

torch::Tensor UnpackInt4(const torch::Tensor& packed) {
  TORCH_CHECK(packed.is_cpu() || packed.is_cuda(),
              "tinyops.unpack_int4: expected a CPU or CUDA tensor, got device ",
              packed.device());
  TORCH_CHECK(packed.scalar_type() == at::kInt, "tinyops.unpack_int4: packed must be int32, got ",
              packed.scalar_type());
  TORCH_CHECK(packed.is_contiguous(), "tinyops.unpack_int4: packed must be contiguous");
  TORCH_CHECK(packed.dim() >= 1, "tinyops.unpack_int4: packed must have at least 1 dimension, got ",
              packed.sizes());
  std::vector<int64_t> out_shape(packed.sizes().begin(), packed.sizes().end() - 1);
  out_shape.push_back(packed.size(packed.dim() - 1) * 8);
  torch::Tensor out = torch::empty(out_shape, packed.options().dtype(at::kChar));
  const int64_t total = packed.numel();
  if (total == 0) {
    return out;
  }
  if (packed.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(packed.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    UnpackInt4Kernel<<<NumBlocks(total), kThreads, 0, stream>>>(
        packed.data_ptr<int32_t>(), out.data_ptr<int8_t>(), total);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }
  UnpackInt4Cpu(packed.data_ptr<int32_t>(), out.data_ptr<int8_t>(), total);
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> QuantizeAwqWeight(const torch::Tensor& w,
                                                                          int64_t group_size,
                                                                          bool symmetric) {
  TORCH_CHECK(w.is_cpu() || w.is_cuda(),
              "tinyops.quantize_awq_weight: expected a CPU or CUDA tensor, got device ",
              w.device());
  TORCH_CHECK(w.scalar_type() == at::kFloat || w.scalar_type() == at::kHalf ||
                  w.scalar_type() == at::kBFloat16,
              "tinyops.quantize_awq_weight: unsupported dtype ", w.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(w.is_contiguous(), "tinyops.quantize_awq_weight: w must be contiguous");
  TORCH_CHECK(w.dim() == 2, "tinyops.quantize_awq_weight: w must be 2-D (N, K), got ",
              w.sizes());
  TORCH_CHECK(group_size > 0, "tinyops.quantize_awq_weight: group_size must be positive, got ",
              group_size);
  const int64_t N = w.size(0);
  const int64_t K = w.size(1);
  TORCH_CHECK(N % 8 == 0, "tinyops.quantize_awq_weight: N must be a multiple of 8, got ", N);
  TORCH_CHECK(K % group_size == 0, "tinyops.quantize_awq_weight: K (", K,
              ") must be divisible by group_size (", group_size, ")");
  const int64_t groups = K / group_size;
  const int64_t J = N / 8;
  torch::Tensor qweight = torch::empty({K, J}, w.options().dtype(at::kInt));
  torch::Tensor scales = torch::empty({groups, N}, w.options());
  torch::Tensor qzeros = torch::empty({groups, J}, w.options().dtype(at::kInt));
  if (N == 0 || K == 0) {
    return std::make_tuple(qweight, scales, qzeros);
  }
  if (w.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(w.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, w.scalar_type(),
                                    "quantize_awq_weight_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        LaunchQuantizeAwqWeightCuda<scalar_t>(
                                            w.data_ptr<scalar_t>(), qweight.data_ptr<int32_t>(),
                                            scales.data_ptr<scalar_t>(),
                                            qzeros.data_ptr<int32_t>(), N, K, group_size, groups,
                                            symmetric, stream);
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return std::make_tuple(qweight, scales, qzeros);
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, w.scalar_type(),
                                  "quantize_awq_weight_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      QuantizeAwqWeightCpu<scalar_t>(
                                          w.data_ptr<scalar_t>(), qweight.data_ptr<int32_t>(),
                                          scales.data_ptr<scalar_t>(), qzeros.data_ptr<int32_t>(),
                                          N, K, group_size, groups, symmetric);
                                    }
                                  });
  return std::make_tuple(qweight, scales, qzeros);
}

torch::Tensor AwqDequantize(const torch::Tensor& qweight, const torch::Tensor& scales,
                            const torch::Tensor& qzeros) {
  TORCH_CHECK(qweight.is_cpu() || qweight.is_cuda(),
              "tinyops.awq_dequantize: expected a CPU or CUDA tensor, got device ",
              qweight.device());
  TORCH_CHECK(qweight.scalar_type() == at::kInt, "tinyops.awq_dequantize: qweight must be int32, "
              "got ", qweight.scalar_type());
  TORCH_CHECK(qweight.is_contiguous(), "tinyops.awq_dequantize: qweight must be contiguous");
  TORCH_CHECK(qweight.dim() == 2, "tinyops.awq_dequantize: qweight must be 2-D (K, N/8), got ",
              qweight.sizes());
  TORCH_CHECK(scales.device() == qweight.device() && qzeros.device() == qweight.device(),
              "tinyops.awq_dequantize: scales and qzeros must be on the same device as qweight");
  TORCH_CHECK(scales.scalar_type() == at::kFloat || scales.scalar_type() == at::kHalf ||
                  scales.scalar_type() == at::kBFloat16,
              "tinyops.awq_dequantize: scales must be float32, float16 or bfloat16, got ",
              scales.scalar_type());
  TORCH_CHECK(scales.is_contiguous() && qzeros.is_contiguous(),
              "tinyops.awq_dequantize: scales and qzeros must be contiguous");
  TORCH_CHECK(scales.dim() == 2, "tinyops.awq_dequantize: scales must be 2-D (K/G, N), got ",
              scales.sizes());
  TORCH_CHECK(qzeros.scalar_type() == at::kInt, "tinyops.awq_dequantize: qzeros must be int32, "
              "got ", qzeros.scalar_type());
  TORCH_CHECK(qzeros.dim() == 2, "tinyops.awq_dequantize: qzeros must be 2-D (K/G, N/8), got ",
              qzeros.sizes());
  const int64_t K = qweight.size(0);
  const int64_t J = qweight.size(1);
  const int64_t N = J * 8;
  TORCH_CHECK(scales.size(1) == N, "tinyops.awq_dequantize: scales N dim (", scales.size(1),
              ") must equal qweight columns * 8 (", N, ")");
  TORCH_CHECK(qzeros.size(0) == scales.size(0) && qzeros.size(1) == J,
              "tinyops.awq_dequantize: qzeros must have shape (", scales.size(0), ", ", J,
              "), got ", qzeros.sizes());
  const int64_t groups = scales.size(0);
  TORCH_CHECK(K == 0 ? groups == 0 : (groups > 0 && K % groups == 0),
              "tinyops.awq_dequantize: K (", K, ") must be divisible by the group count (",
              groups, ")");
  const int64_t G = groups > 0 ? K / groups : 1;
  torch::Tensor out = torch::empty({K, N}, scales.options());
  if (K == 0 || N == 0) {
    return out;
  }
  if (qweight.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(qweight.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, scales.scalar_type(),
                                    "awq_dequantize_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        LaunchAwqDequantizeCuda<scalar_t>(
                                            qweight.data_ptr<int32_t>(),
                                            scales.data_ptr<scalar_t>(),
                                            qzeros.data_ptr<int32_t>(), out.data_ptr<scalar_t>(),
                                            K, J, G, stream);
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, scales.scalar_type(),
                                  "awq_dequantize_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      AwqDequantizeCpu<scalar_t>(
                                          qweight.data_ptr<int32_t>(),
                                          scales.data_ptr<scalar_t>(),
                                          qzeros.data_ptr<int32_t>(), out.data_ptr<scalar_t>(), K,
                                          J, G);
                                    }
                                  });
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> QuantizePerTokenGroupInt8(const torch::Tensor& x,
                                                                   int64_t group_size) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.quantize_per_token_group_int8: expected a CPU or CUDA tensor, got device ",
              x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.quantize_per_token_group_int8: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.quantize_per_token_group_int8: x must be contiguous");
  TORCH_CHECK(x.dim() == 2, "tinyops.quantize_per_token_group_int8: x must be 2-D (M, K), got ",
              x.sizes());
  TORCH_CHECK(group_size > 0,
              "tinyops.quantize_per_token_group_int8: group_size must be positive, got ",
              group_size);
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  TORCH_CHECK(K % group_size == 0, "tinyops.quantize_per_token_group_int8: K (", K,
              ") must be divisible by group_size (", group_size, ")");
  const int64_t groups = K / group_size;
  torch::Tensor q = torch::empty(x.sizes(), x.options().dtype(at::kChar));
  torch::Tensor scale = torch::empty({M, groups}, x.options().dtype(at::kFloat));
  if (M == 0 || K == 0) {
    return std::make_tuple(q, scale);
  }
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                    "quantize_per_token_group_int8_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        LaunchQuantizeTokenGroupCuda<scalar_t>(
                                            x.data_ptr<scalar_t>(), q.data_ptr<int8_t>(),
                                            scale.data_ptr<float>(), M, K, group_size, groups,
                                            stream);
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return std::make_tuple(q, scale);
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                  "quantize_per_token_group_int8_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      QuantizeTokenGroupCpu<scalar_t>(
                                          x.data_ptr<scalar_t>(), q.data_ptr<int8_t>(),
                                          scale.data_ptr<float>(), M, K, group_size, groups);
                                    }
                                  });
  return std::make_tuple(q, scale);
}

}  // namespace tinyops
