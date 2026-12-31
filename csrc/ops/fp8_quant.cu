/*!
 * \file tinyops/ops/fp8_quant.cu
 * \brief FP8 (E4M3FN) per-token-group quantization, scaled GEMM, and MXFP8
 * (E4M3 + E8M0 block-32 scale) quantization helpers.
 *
 * The scaled GEMM uses a software dequantizing fallback (fp32 accumulation),
 * so it runs on any CUDA architecture; native FP8 Tensor Core requires SM90+.
 */
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

constexpr float kFp8Max = 448.0f;

__host__ __device__ __forceinline__ float Fp8ToFloat(c10::Float8_e4m3fn v) {
  return static_cast<float>(v);
}

__host__ __device__ __forceinline__ c10::Float8_e4m3fn FloatToFp8(float v) {
  return c10::Float8_e4m3fn(v);
}

__host__ __device__ __forceinline__ float ClampF(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

__host__ __device__ __forceinline__ float CeilPow2(float v) {
  int e = 0;
  const float m = frexpf(v, &e);
  const int exp2 = (m == 0.5f) ? (e - 1) : e;
  return ldexpf(1.0f, exp2);
}

__host__ __device__ __forceinline__ int CeilLog2(float v) {
  int e = 0;
  const float m = frexpf(v, &e);
  return (m == 0.5f) ? (e - 1) : e;
}

template <typename T>
__host__ __device__ __forceinline__ float LoadT(const T* p, int64_t i) {
  return static_cast<float>(p[i]);
}

template <typename T>
__host__ __device__ __forceinline__ void StoreT(T* p, int64_t i, float v) {
  p[i] = static_cast<T>(v);
}

// ---------------------------------------------------------------------------
// per_token_group_quant_fp8
// ---------------------------------------------------------------------------
template <typename T>
__host__ __device__ __forceinline__ void QuantGroupFp8(const T* src, c10::Float8_e4m3fn* dst,
                                                       float* scale_out, int64_t group_size,
                                                       float eps, bool scale_ue8m0) {
  float amax = 0.0f;
  for (int64_t i = 0; i < group_size; ++i) {
    const float a = fabsf(LoadT(src, i));
    amax = a > amax ? a : amax;
  }
  float scale = (amax > eps ? amax : eps) / kFp8Max;
  if (scale_ue8m0) {
    scale = CeilPow2(scale);
  }
  const float inv = 1.0f / scale;
  for (int64_t i = 0; i < group_size; ++i) {
    const float q = ClampF(LoadT(src, i) * inv, -kFp8Max, kFp8Max);
    dst[i] = FloatToFp8(q);
  }
  *scale_out = scale;
}

constexpr int kQuantThreads = 256;
constexpr int kQuantWarps = kQuantThreads / 32;

// One warp per (row, group); lanes stride over the group and reduce amax with
// warp shuffles. Coalesced across lanes for both the source loads and the fp8
// stores, and handles any group_size.
template <typename T>
__global__ void PerTokenGroupQuantFp8Kernel(const T* __restrict__ x,
                                            c10::Float8_e4m3fn* __restrict__ q,
                                            float* __restrict__ scale, int64_t total_groups,
                                            int64_t dim, int64_t group_size, float eps,
                                            bool scale_ue8m0) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kQuantWarps + warp;
  if (idx >= total_groups) {
    return;
  }
  const int64_t ng = dim / group_size;
  const int64_t row = idx / ng;
  const int64_t g = idx - row * ng;
  const int64_t base = row * dim + g * group_size;
  const T* src = x + base;
  c10::Float8_e4m3fn* dst = q + base;
  float amax = 0.0f;
  for (int64_t d = lane; d < group_size; d += 32) {
    const float a = fabsf(LoadT(src, d));
    amax = a > amax ? a : amax;
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, amax, offset);
    amax = other > amax ? other : amax;
  }
  float sc = (amax > eps ? amax : eps) / kFp8Max;
  if (scale_ue8m0) {
    sc = CeilPow2(sc);
  }
  const float inv = 1.0f / sc;
  for (int64_t d = lane; d < group_size; d += 32) {
    dst[d] = FloatToFp8(ClampF(LoadT(src, d) * inv, -kFp8Max, kFp8Max));
  }
  if (lane == 0) {
    scale[idx] = sc;
  }
}

// ---------------------------------------------------------------------------
// mxfp8_group_quant / mxfp8_dequantize
// ---------------------------------------------------------------------------
template <typename T>
__host__ __device__ __forceinline__ void QuantMxfp8Block(const T* src, c10::Float8_e4m3fn* dst,
                                                         uint8_t* scale_out) {
  float amax = 0.0f;
  for (int i = 0; i < 32; ++i) {
    const float a = fabsf(LoadT(src, i));
    amax = a > amax ? a : amax;
  }
  const float floor_amax = 1.17549435e-38f;  // 2^-126
  amax = amax > floor_amax ? amax : floor_amax;
  const int e = CeilLog2(amax / kFp8Max);
  int biased = e + 127;
  if (biased < 0) biased = 0;
  if (biased > 254) biased = 254;
  const float scale = ldexpf(1.0f, biased - 127);
  const float inv = 1.0f / scale;
  for (int i = 0; i < 32; ++i) {
    const float q = ClampF(LoadT(src, i) * inv, -kFp8Max, kFp8Max);
    dst[i] = FloatToFp8(q);
  }
  *scale_out = static_cast<uint8_t>(biased);
}

// One warp per 32-element MXFP8 block (one element per lane).
template <typename T>
__global__ void Mxfp8GroupQuantKernel(const T* __restrict__ x,
                                      c10::Float8_e4m3fn* __restrict__ q,
                                      uint8_t* __restrict__ scale, int64_t total_blocks,
                                      int64_t dim) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kQuantWarps + warp;
  if (idx >= total_blocks) {
    return;
  }
  const int64_t nb = dim / 32;
  const int64_t row = idx / nb;
  const int64_t blk = idx - row * nb;
  const int64_t base = row * dim + blk * 32;
  const float v = LoadT(x, base + lane);
  float amax = fabsf(v);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, amax, offset);
    amax = other > amax ? other : amax;
  }
  const float floor_amax = 1.17549435e-38f;  // 2^-126
  amax = amax > floor_amax ? amax : floor_amax;
  const int e = CeilLog2(amax / kFp8Max);
  int biased = e + 127;
  if (biased < 0) biased = 0;
  if (biased > 254) biased = 254;
  const float sc = ldexpf(1.0f, biased - 127);
  const float inv = 1.0f / sc;
  q[base + lane] = FloatToFp8(ClampF(v * inv, -kFp8Max, kFp8Max));
  if (lane == 0) {
    scale[idx] = static_cast<uint8_t>(biased);
  }
}

template <typename TOut>
__host__ __device__ __forceinline__ void DequantMxfp8Element(const c10::Float8_e4m3fn* q,
                                                             uint8_t sbyte, TOut* out,
                                                             int64_t idx) {
  if (sbyte == 255) {
    StoreT(out, idx, std::numeric_limits<float>::quiet_NaN());
    return;
  }
  const float v = Fp8ToFloat(q[idx]) * ldexpf(1.0f, static_cast<int>(sbyte) - 127);
  StoreT(out, idx, v);
}

template <typename TOut>
__global__ void Mxfp8DequantizeKernel(const c10::Float8_e4m3fn* __restrict__ q,
                                      const uint8_t* __restrict__ scale,
                                      TOut* __restrict__ out, int64_t total_blocks, int64_t dim) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kQuantWarps + warp;
  if (idx >= total_blocks) {
    return;
  }
  const int64_t nb = dim / 32;
  const int64_t row = idx / nb;
  const int64_t blk = idx - row * nb;
  const int64_t base = row * dim + blk * 32;
  const uint8_t sb = scale[idx];
  const int64_t elem = base + lane;
  if (sb == 255) {
    StoreT(out, elem, std::numeric_limits<float>::quiet_NaN());
  } else {
    StoreT(out, elem, Fp8ToFloat(q[elem]) * ldexpf(1.0f, static_cast<int>(sb) - 127));
  }
}

// ---------------------------------------------------------------------------
// fp8_scaled_mm
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__ float LoadScale(const float* scale, int64_t numel,
                                                    int64_t idx) {
  return numel == 1 ? scale[0] : scale[idx];
}

__global__ void Fp8ScaledMmKernel(const c10::Float8_e4m3fn* __restrict__ x_q,
                                  const float* __restrict__ x_scale, int64_t x_scale_numel,
                                  const c10::Float8_e4m3fn* __restrict__ w_q,
                                  const float* __restrict__ w_scale, int64_t w_scale_numel,
                                  const void* __restrict__ bias, int bias_code, int out_code,
                                  void* __restrict__ out, int64_t m, int64_t n, int64_t k) {
  const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t row = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (row >= m || col >= n) {
    return;
  }
  const c10::Float8_e4m3fn* xrow = x_q + row * k;
  const c10::Float8_e4m3fn* wrow = w_q + col * k;
  float acc = 0.0f;
  for (int64_t i = 0; i < k; ++i) {
    acc += Fp8ToFloat(xrow[i]) * Fp8ToFloat(wrow[i]);
  }
  const float xs = LoadScale(x_scale, x_scale_numel, row);
  const float ws = LoadScale(w_scale, w_scale_numel, col);
  float bv = 0.0f;
  if (bias != nullptr) {
    if (bias_code == 0) {
      bv = static_cast<const float*>(bias)[col];
    } else if (bias_code == 1) {
      bv = __half2float(static_cast<const __half*>(bias)[col]);
    } else {
      bv = __bfloat162float(static_cast<const __nv_bfloat16*>(bias)[col]);
    }
  }
  const float val = acc * xs * ws + bv;
  const int64_t o = row * n + col;
  if (out_code == 0) {
    static_cast<float*>(out)[o] = val;
  } else if (out_code == 1) {
    static_cast<__half*>(out)[o] = __float2half(val);
  } else {
    static_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16(val);
  }
}

template <typename T>
void PerTokenGroupQuantCpu(const T* x, c10::Float8_e4m3fn* q, float* scale, int64_t rows,
                           int64_t dim, int64_t group_size, float eps, bool scale_ue8m0) {
  const int64_t ng = dim / group_size;
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t g = 0; g < ng; ++g) {
      const int64_t base = r * dim + g * group_size;
      QuantGroupFp8(x + base, q + base, scale + (r * ng + g), group_size, eps, scale_ue8m0);
    }
  }
}

template <typename T>
void Mxfp8GroupQuantCpu(const T* x, c10::Float8_e4m3fn* q, uint8_t* scale, int64_t rows,
                        int64_t dim) {
  const int64_t nb = dim / 32;
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t b = 0; b < nb; ++b) {
      const int64_t base = r * dim + b * 32;
      QuantMxfp8Block(x + base, q + base, scale + (r * nb + b));
    }
  }
}

template <typename TOut>
void Mxfp8DequantizeCpu(const c10::Float8_e4m3fn* q, const uint8_t* scale, TOut* out,
                        int64_t rows, int64_t dim) {
  const int64_t nb = dim / 32;
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t b = 0; b < nb; ++b) {
      const uint8_t sb = scale[r * nb + b];
      const int64_t base = r * dim + b * 32;
      for (int i = 0; i < 32; ++i) {
        DequantMxfp8Element(q + r * dim, sb, out + r * dim, base - r * dim + i);
      }
    }
  }
}

template <typename TOut>
void Fp8ScaledMmCpu(const c10::Float8_e4m3fn* x_q, const float* x_scale, int64_t x_scale_numel,
                    const c10::Float8_e4m3fn* w_q, const float* w_scale, int64_t w_scale_numel,
                    const void* bias, int bias_code, int64_t m, int64_t n, int64_t k,
                    TOut* out) {
  for (int64_t row = 0; row < m; ++row) {
    for (int64_t col = 0; col < n; ++col) {
      const c10::Float8_e4m3fn* xrow = x_q + row * k;
      const c10::Float8_e4m3fn* wrow = w_q + col * k;
      float acc = 0.0f;
      for (int64_t i = 0; i < k; ++i) {
        acc += Fp8ToFloat(xrow[i]) * Fp8ToFloat(wrow[i]);
      }
      float bv = 0.0f;
      if (bias != nullptr) {
        if (bias_code == 0) {
          bv = static_cast<const float*>(bias)[col];
        } else if (bias_code == 1) {
          bv = static_cast<float>(static_cast<const at::Half*>(bias)[col]);
        } else {
          bv = static_cast<float>(static_cast<const at::BFloat16*>(bias)[col]);
        }
      }
      const float val = acc * LoadScale(x_scale, x_scale_numel, row) *
                        LoadScale(w_scale, w_scale_numel, col) + bv;
      StoreT(out, row * n + col, val);
    }
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> PerTokenGroupQuantFp8(const torch::Tensor& x,
                                                               int64_t group_size, double eps,
                                                               bool scale_ue8m0) {
  const char* op = "per_token_group_quant_fp8";
  TORCH_CHECK(x.is_cpu() || x.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  TORCH_CHECK(x.dim() >= 1, "tinyops.", op, ": x must have at least 1 dim");
  TORCH_CHECK(x.is_contiguous(), "tinyops.", op, ": x must be contiguous");
  const int64_t dim = x.size(-1);
  TORCH_CHECK(group_size > 0 && dim % group_size == 0, "tinyops.", op,
              ": last dim must be divisible by group_size, got ", dim, " / ", group_size);
  TORCH_CHECK(eps >= 0.0, "tinyops.", op, ": eps must be non-negative");
  auto q = torch::empty(x.sizes().vec(), x.options().dtype(at::kFloat8_e4m3fn));
  std::vector<int64_t> scale_shape(x.sizes().begin(), x.sizes().end());
  scale_shape.back() = dim / group_size;
  auto scale = torch::empty(scale_shape, x.options().dtype(at::kFloat));
  const int64_t rows = x.numel() / dim;
  if (rows == 0) {
    return {q, scale};
  }
  const float eps_f = static_cast<float>(eps);
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t total = rows * (dim / group_size);
    const int blocks = static_cast<int>((total + kQuantWarps - 1) / kQuantWarps);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "per_token_group_quant_fp8", [&] {
      PerTokenGroupQuantFp8Kernel<scalar_t><<<blocks, kQuantThreads, 0,
                                              at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const scalar_t*>(x.data_ptr()),
          reinterpret_cast<c10::Float8_e4m3fn*>(q.data_ptr()), scale.data_ptr<float>(), total,
          dim, group_size, eps_f, scale_ue8m0);
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "per_token_group_quant_fp8", [&] {
      PerTokenGroupQuantCpu<scalar_t>(
          reinterpret_cast<const scalar_t*>(x.data_ptr()),
          reinterpret_cast<c10::Float8_e4m3fn*>(q.data_ptr()), scale.data_ptr<float>(), rows, dim,
          group_size, eps_f, scale_ue8m0);
    });
  }
  return {q, scale};
}

std::tuple<torch::Tensor, torch::Tensor> Mxfp8GroupQuant(const torch::Tensor& x) {
  const char* op = "mxfp8_group_quant";
  TORCH_CHECK(x.is_cpu() || x.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  TORCH_CHECK(x.dim() >= 1, "tinyops.", op, ": x must have at least 1 dim");
  TORCH_CHECK(x.is_contiguous(), "tinyops.", op, ": x must be contiguous");
  const int64_t dim = x.size(-1);
  TORCH_CHECK(dim > 0 && dim % 32 == 0, "tinyops.", op,
              ": last dim must be positive and divisible by 32, got ", dim);
  auto q = torch::empty(x.sizes().vec(), x.options().dtype(at::kFloat8_e4m3fn));
  std::vector<int64_t> scale_shape(x.sizes().begin(), x.sizes().end());
  scale_shape.back() = dim / 32;
  auto scale = torch::empty(scale_shape, x.options().dtype(at::kByte));
  const int64_t rows = x.numel() / dim;
  if (rows == 0) {
    return {q, scale};
  }
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t total = rows * (dim / 32);
    const int blocks = static_cast<int>((total + kQuantWarps - 1) / kQuantWarps);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "mxfp8_group_quant", [&] {
      Mxfp8GroupQuantKernel<scalar_t><<<blocks, kQuantThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const scalar_t*>(x.data_ptr()),
          reinterpret_cast<c10::Float8_e4m3fn*>(q.data_ptr()), scale.data_ptr<uint8_t>(), total,
          dim);
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "mxfp8_group_quant", [&] {
      Mxfp8GroupQuantCpu<scalar_t>(reinterpret_cast<const scalar_t*>(x.data_ptr()),
                                   reinterpret_cast<c10::Float8_e4m3fn*>(q.data_ptr()),
                                   scale.data_ptr<uint8_t>(), rows, dim);
    });
  }
  return {q, scale};
}

torch::Tensor Mxfp8Dequantize(const torch::Tensor& q, const torch::Tensor& scale,
                              const std::optional<at::ScalarType>& out_dtype_opt) {
  const char* op = "mxfp8_dequantize";
  TORCH_CHECK(q.is_cpu() || q.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  const auto device = q.device();
  TORCH_CHECK(scale.device() == device, "tinyops.", op, ": device mismatch");
  TORCH_CHECK(q.scalar_type() == at::kFloat8_e4m3fn, "tinyops.", op,
              ": q must be float8_e4m3fn, got ", q.scalar_type());
  TORCH_CHECK(scale.scalar_type() == at::kByte, "tinyops.", op, ": scale must be uint8");
  TORCH_CHECK(q.is_contiguous() && scale.is_contiguous(), "tinyops.", op,
              ": q and scale must be contiguous");
  TORCH_CHECK(q.dim() >= 1 && q.size(-1) > 0 && q.size(-1) % 32 == 0, "tinyops.", op,
              ": q last dim must be positive and divisible by 32");
  const int64_t dim = q.size(-1);
  TORCH_CHECK(scale.dim() == q.dim() && scale.size(-1) == dim / 32, "tinyops.", op,
              ": scale must have shape q.shape[:-1] + (dim / 32,)");
  for (int64_t i = 0; i + 1 < q.dim(); ++i) {
    TORCH_CHECK(scale.size(i) == q.size(i), "tinyops.", op, ": scale shape mismatch");
  }
  const at::ScalarType out_dtype = out_dtype_opt.value_or(at::kBFloat16);
  TORCH_CHECK(out_dtype == at::kFloat || out_dtype == at::kHalf || out_dtype == at::kBFloat16,
              "tinyops.", op, ": out_dtype must be float32/float16/bfloat16");
  auto out = torch::empty(q.sizes().vec(), q.options().dtype(out_dtype));
  const int64_t rows = q.numel() / dim;
  if (rows == 0) {
    return out;
  }
  if (q.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    const int64_t total = rows * (dim / 32);
    const int blocks = static_cast<int>((total + kQuantWarps - 1) / kQuantWarps);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_dtype, "mxfp8_dequantize", [&] {
      Mxfp8DequantizeKernel<scalar_t><<<blocks, kQuantThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const c10::Float8_e4m3fn*>(q.data_ptr()), scale.data_ptr<uint8_t>(),
          reinterpret_cast<scalar_t*>(out.data_ptr()), total, dim);
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_dtype, "mxfp8_dequantize", [&] {
      Mxfp8DequantizeCpu<scalar_t>(
          reinterpret_cast<const c10::Float8_e4m3fn*>(q.data_ptr()), scale.data_ptr<uint8_t>(),
          reinterpret_cast<scalar_t*>(out.data_ptr()), rows, dim);
    });
  }
  return out;
}

torch::Tensor Fp8ScaledMm(const torch::Tensor& x_q, const torch::Tensor& x_scale,
                          const torch::Tensor& w_q, const torch::Tensor& w_scale,
                          const std::optional<torch::Tensor>& bias_opt,
                          const std::optional<at::ScalarType>& out_dtype_opt) {
  const char* op = "fp8_scaled_mm";
  TORCH_CHECK(x_q.is_cpu() || x_q.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  const auto device = x_q.device();
  TORCH_CHECK(w_q.device() == device && x_scale.device() == device && w_scale.device() == device,
              "tinyops.", op, ": device mismatch");
  TORCH_CHECK(x_q.scalar_type() == at::kFloat8_e4m3fn && w_q.scalar_type() == at::kFloat8_e4m3fn,
              "tinyops.", op, ": x_q and w_q must be float8_e4m3fn");
  TORCH_CHECK(x_scale.scalar_type() == at::kFloat && w_scale.scalar_type() == at::kFloat,
              "tinyops.", op, ": x_scale and w_scale must be float32");
  TORCH_CHECK(x_q.dim() == 2 && w_q.dim() == 2, "tinyops.", op, ": x_q and w_q must be 2-D");
  TORCH_CHECK(x_q.is_contiguous() && w_q.is_contiguous() && x_scale.is_contiguous() &&
                  w_scale.is_contiguous(),
              "tinyops.", op, ": inputs must be contiguous");
  const int64_t m = x_q.size(0);
  const int64_t k = x_q.size(1);
  const int64_t n = w_q.size(0);
  TORCH_CHECK(w_q.size(1) == k, "tinyops.", op, ": K mismatch between x_q and w_q");
  TORCH_CHECK(x_scale.numel() == 1 || x_scale.numel() == m, "tinyops.", op,
              ": x_scale must be scalar or per-row (M,)");
  TORCH_CHECK(w_scale.numel() == 1 || w_scale.numel() == n, "tinyops.", op,
              ": w_scale must be scalar or per-column (N,)");
  int bias_code = 0;
  const void* bias_ptr = nullptr;
  if (bias_opt.has_value()) {
    const auto& bias = *bias_opt;
    TORCH_CHECK(bias.device() == device && bias.dim() == 1 && bias.size(0) == n &&
                    bias.is_contiguous(),
                "tinyops.", op, ": bias must be contiguous (N,) on the same device");
    if (bias.scalar_type() == at::kFloat) {
      bias_code = 0;
    } else if (bias.scalar_type() == at::kHalf) {
      bias_code = 1;
    } else if (bias.scalar_type() == at::kBFloat16) {
      bias_code = 2;
    } else {
      TORCH_CHECK(false, "tinyops.", op, ": bias must be float32/float16/bfloat16");
    }
    bias_ptr = bias.data_ptr();
  }
  const at::ScalarType out_dtype = out_dtype_opt.value_or(at::kBFloat16);
  int out_code = 0;
  if (out_dtype == at::kFloat) {
    out_code = 0;
  } else if (out_dtype == at::kHalf) {
    out_code = 1;
  } else if (out_dtype == at::kBFloat16) {
    out_code = 2;
  } else {
    TORCH_CHECK(false, "tinyops.", op, ": out_dtype must be float32/float16/bfloat16");
  }
  auto out = torch::empty({m, n}, x_q.options().dtype(out_dtype));
  if (m == 0 || n == 0) {
    return out;
  }
  if (x_q.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    const dim3 block(16, 16);
    const dim3 grid(static_cast<unsigned int>((n + 15) / 16), static_cast<unsigned int>((m + 15) / 16));
    Fp8ScaledMmKernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const c10::Float8_e4m3fn*>(x_q.data_ptr()), x_scale.data_ptr<float>(),
        x_scale.numel(), reinterpret_cast<const c10::Float8_e4m3fn*>(w_q.data_ptr()),
        w_scale.data_ptr<float>(), w_scale.numel(), bias_ptr, bias_code, out_code, out.data_ptr(),
        m, n, k);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_dtype, "fp8_scaled_mm", [&] {
      Fp8ScaledMmCpu<scalar_t>(
          reinterpret_cast<const c10::Float8_e4m3fn*>(x_q.data_ptr()), x_scale.data_ptr<float>(),
          x_scale.numel(), reinterpret_cast<const c10::Float8_e4m3fn*>(w_q.data_ptr()),
          w_scale.data_ptr<float>(), w_scale.numel(), bias_ptr, bias_code, m, n, k,
          reinterpret_cast<scalar_t*>(out.data_ptr()));
    });
  }
  return out;
}

}  // namespace tinyops
