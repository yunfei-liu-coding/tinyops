/*!
 * \file tinyops/ops/fp4_kv.cu
 * \brief FP4 (E2M1 + per-16 E4M3FN scale) compressed-KV quantization helpers.
 *
 * Mirrors sglang kernels/ops/quantization/fp4_fake_quant.py::fake_quant_compressed_kv
 * and fp4_compressed_kv.py::dequantize_compressed_kv_fp4.
 */
#include <cmath>
#include <cstdint>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

__host__ __device__ __forceinline__ float Fp8E4M3ToFloat(uint8_t bits) {
  return c10::detail::fp8e4m3fn_to_fp32_value(bits);
}

__host__ __device__ __forceinline__ uint8_t FloatToFp8E4M3(float v) {
  return c10::detail::fp8e4m3fn_from_fp32_value(v);
}

__host__ __device__ __forceinline__ float RintEven(float x) {
#ifdef __CUDA_ARCH__
  return rintf(x);
#else
  return std::nearbyint(x);
#endif
}

__host__ __device__ __forceinline__ float RoundFp4(float x) {
  const float mag = fabsf(x);
  const float step = mag < 2.0f ? 0.5f : (mag < 4.0f ? 1.0f : 2.0f);
  const float rounded = RintEven(mag / step) * step;
  const float sign = x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f);
  return rounded * sign;
}

__host__ __device__ __forceinline__ float ClampF(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

__host__ __device__ __forceinline__ float BlockScale(float amax) {
  const float s = ClampF(amax * (1.0f / 6.0f), 1.0f / 512.0f, 448.0f);
  return Fp8E4M3ToFloat(FloatToFp8E4M3(s));
}

__host__ __device__ __forceinline__ uint8_t Fp4Code(float q) {
  const float a = fabsf(q);
  int code;
  if (a < 0.25f) {
    code = 0;
  } else if (a < 0.75f) {
    code = 1;
  } else if (a < 1.25f) {
    code = 2;
  } else if (a < 1.75f) {
    code = 3;
  } else if (a < 2.5f) {
    code = 4;
  } else if (a < 3.5f) {
    code = 5;
  } else if (a < 5.0f) {
    code = 6;
  } else {
    code = 7;
  }
  return static_cast<uint8_t>(code | (q < 0.0f ? 8 : 0));
}

__host__ __device__ __forceinline__ float Fp4CodeValue(uint8_t nib) {
  const int mag = nib & 7;
  const float v = mag == 0   ? 0.0f
                  : mag == 1 ? 0.5f
                  : mag == 2 ? 1.0f
                  : mag == 3 ? 1.5f
                  : mag == 4 ? 2.0f
                  : mag == 5 ? 3.0f
                  : mag == 6 ? 4.0f
                             : 6.0f;
  return (nib & 8) ? -v : v;
}

template <typename T>
__host__ __device__ __forceinline__ float LoadT(const T* p, int64_t i) {
  return static_cast<float>(p[i]);
}

template <typename T>
__host__ __device__ __forceinline__ void StoreT(T* p, int64_t i, float v) {
  p[i] = static_cast<T>(v);
}

template <typename T>
void FakeQuantCpu(const T* x, T* out, int64_t rows, int64_t dim) {
  const int64_t nb = dim / 16;
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t b = 0; b < nb; ++b) {
      const T* src = x + r * dim + b * 16;
      T* dst = out + r * dim + b * 16;
      float amax = 0.0f;
      for (int i = 0; i < 16; ++i) {
        amax = fmaxf(amax, fabsf(LoadT(src, i)));
      }
      const float scale = BlockScale(amax);
      for (int i = 0; i < 16; ++i) {
        const float q = RoundFp4(ClampF(LoadT(src, i) / scale, -6.0f, 6.0f));
        StoreT(dst, i, q * scale);
      }
    }
  }
}

template <typename T>
__global__ void FakeQuantKernel(const T* __restrict__ x, T* __restrict__ out, int64_t total_blocks,
                                int64_t dim) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_blocks) {
    return;
  }
  const int64_t row = idx / (dim / 16);
  const int64_t blk = idx % (dim / 16);
  const T* src = x + row * dim + blk * 16;
  T* dst = out + row * dim + blk * 16;
  float amax = 0.0f;
  for (int i = 0; i < 16; ++i) {
    amax = fmaxf(amax, fabsf(LoadT(src, i)));
  }
  const float scale = BlockScale(amax);
  for (int i = 0; i < 16; ++i) {
    const float q = RoundFp4(ClampF(LoadT(src, i) / scale, -6.0f, 6.0f));
    StoreT(dst, i, q * scale);
  }
}

template <typename T>
void QuantizeCpu(const T* x, uint8_t* codes, uint8_t* scales, int64_t rows, int64_t dim) {
  const int64_t nb = dim / 16;
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t b = 0; b < nb; ++b) {
      const T* src = x + r * dim + b * 16;
      float amax = 0.0f;
      for (int i = 0; i < 16; ++i) {
        amax = fmaxf(amax, fabsf(LoadT(src, i)));
      }
      const float scale = BlockScale(amax);
      uint8_t packed[8];
      for (int i = 0; i < 8; ++i) {
        const float q0 = RoundFp4(ClampF(LoadT(src, 2 * i) / scale, -6.0f, 6.0f));
        const float q1 = RoundFp4(ClampF(LoadT(src, 2 * i + 1) / scale, -6.0f, 6.0f));
        packed[i] = static_cast<uint8_t>((Fp4Code(q0) & 0xFu) | ((Fp4Code(q1) & 0xFu) << 4));
      }
      uint8_t* dst_codes = codes + (r * nb + b) * 8;
      for (int i = 0; i < 8; ++i) {
        dst_codes[i] = packed[i];
      }
      scales[r * nb + b] = FloatToFp8E4M3(scale);
    }
  }
}

template <typename T>
__global__ void QuantizeKernel(const T* __restrict__ x, uint8_t* __restrict__ codes,
                               uint8_t* __restrict__ scales, int64_t total_blocks, int64_t dim) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_blocks) {
    return;
  }
  const int64_t nb = dim / 16;
  const int64_t row = idx / nb;
  const int64_t blk = idx % nb;
  const T* src = x + row * dim + blk * 16;
  float amax = 0.0f;
  for (int i = 0; i < 16; ++i) {
    amax = fmaxf(amax, fabsf(LoadT(src, i)));
  }
  const float scale = BlockScale(amax);
  uint8_t* dst = codes + idx * 8;
  for (int i = 0; i < 8; ++i) {
    const float q0 = RoundFp4(ClampF(LoadT(src, 2 * i) / scale, -6.0f, 6.0f));
    const float q1 = RoundFp4(ClampF(LoadT(src, 2 * i + 1) / scale, -6.0f, 6.0f));
    dst[i] = static_cast<uint8_t>((Fp4Code(q0) & 0xFu) | ((Fp4Code(q1) & 0xFu) << 4));
  }
  scales[idx] = FloatToFp8E4M3(scale);
}

template <typename TOut>
void DequantCpu(const uint8_t* codes, const uint8_t* scales, TOut* out, int64_t rows, int64_t dim) {
  const int64_t nb = dim / 16;
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t b = 0; b < nb; ++b) {
      const float scale = Fp8E4M3ToFloat(scales[r * nb + b]);
      const uint8_t* src = codes + (r * nb + b) * 8;
      for (int i = 0; i < 8; ++i) {
        const uint8_t byte = src[i];
        const float v0 = Fp4CodeValue(byte & 0xFu) * scale;
        const float v1 = Fp4CodeValue((byte >> 4) & 0xFu) * scale;
        StoreT(out + r * dim, b * 16 + 2 * i, v0);
        StoreT(out + r * dim, b * 16 + 2 * i + 1, v1);
      }
    }
  }
}

template <typename TOut>
__global__ void DequantKernel(const uint8_t* __restrict__ codes,
                              const uint8_t* __restrict__ scales, TOut* __restrict__ out,
                              int64_t total_blocks, int64_t dim) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_blocks) {
    return;
  }
  const int64_t nb = dim / 16;
  const int64_t row = idx / nb;
  const int64_t blk = idx % nb;
  const float scale = Fp8E4M3ToFloat(scales[idx]);
  const uint8_t* src = codes + idx * 8;
  TOut* dst = out + row * dim + blk * 16;
  for (int i = 0; i < 8; ++i) {
    const uint8_t byte = src[i];
    StoreT(dst, 2 * i, Fp4CodeValue(byte & 0xFu) * scale);
    StoreT(dst, 2 * i + 1, Fp4CodeValue((byte >> 4) & 0xFu) * scale);
  }
}

}  // namespace

torch::Tensor FakeQuantCompressedKv(const torch::Tensor& x) {
  const char* op = "fake_quant_compressed_kv";
  TORCH_CHECK(x.is_cpu() || x.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  TORCH_CHECK(x.dim() >= 1, "tinyops.", op, ": x must have at least 1 dim");
  const int64_t dim = x.size(-1);
  TORCH_CHECK(dim > 0 && dim % 16 == 0, "tinyops.", op,
              ": last dim must be positive and divisible by 16, got ", dim);
  TORCH_CHECK(x.is_contiguous(), "tinyops.", op, ": x must be contiguous");
  auto out = torch::empty_like(x);
  const int64_t rows = x.numel() / dim;
  if (rows == 0) {
    return out;
  }
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t total = rows * (dim / 16);
    const int threads = 128;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "fake_quant_compressed_kv", [&] {
      FakeQuantKernel<scalar_t><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const scalar_t*>(x.data_ptr()),
          reinterpret_cast<scalar_t*>(out.data_ptr()), total, dim);
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "fake_quant_compressed_kv", [&] {
      FakeQuantCpu<scalar_t>(reinterpret_cast<const scalar_t*>(x.data_ptr()),
                             reinterpret_cast<scalar_t*>(out.data_ptr()), rows, dim);
    });
  }
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> QuantizeCompressedKvFp4(const torch::Tensor& x) {
  const char* op = "quantize_compressed_kv_fp4";
  TORCH_CHECK(x.is_cpu() || x.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  TORCH_CHECK(x.dim() >= 1, "tinyops.", op, ": x must have at least 1 dim");
  const int64_t dim = x.size(-1);
  TORCH_CHECK(dim > 0 && dim % 16 == 0, "tinyops.", op,
              ": last dim must be positive and divisible by 16, got ", dim);
  TORCH_CHECK(x.is_contiguous(), "tinyops.", op, ": x must be contiguous");
  std::vector<int64_t> code_shape(x.sizes().begin(), x.sizes().end());
  code_shape.back() = dim / 2;
  auto codes = torch::empty(code_shape, x.options().dtype(at::kByte));
  std::vector<int64_t> scale_shape(x.sizes().begin(), x.sizes().end());
  scale_shape.back() = dim / 16;
  auto scales = torch::empty(scale_shape, x.options().dtype(at::kByte));
  const int64_t rows = x.numel() / dim;
  if (rows == 0) {
    return {codes, scales};
  }
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t total = rows * (dim / 16);
    const int threads = 128;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "quantize_compressed_kv_fp4", [&] {
      QuantizeKernel<scalar_t><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const scalar_t*>(x.data_ptr()), codes.data_ptr<uint8_t>(),
          scales.data_ptr<uint8_t>(), total, dim);
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "quantize_compressed_kv_fp4", [&] {
      QuantizeCpu<scalar_t>(reinterpret_cast<const scalar_t*>(x.data_ptr()),
                            codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(), rows, dim);
    });
  }
  return {codes, scales};
}

torch::Tensor DequantCompressedKvFp4(const torch::Tensor& codes, const torch::Tensor& scales,
                                     const std::optional<at::ScalarType>& out_dtype_opt) {
  const char* op = "dequant_compressed_kv_fp4";
  TORCH_CHECK(codes.is_cpu() || codes.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  const auto device = codes.device();
  TORCH_CHECK(scales.device() == device, "tinyops.", op, ": device mismatch");
  TORCH_CHECK(codes.scalar_type() == at::kByte && scales.scalar_type() == at::kByte,
              "tinyops.", op, ": codes and scales must be uint8");
  TORCH_CHECK(codes.is_contiguous() && scales.is_contiguous(), "tinyops.", op,
              ": codes and scales must be contiguous");
  TORCH_CHECK(codes.dim() >= 1, "tinyops.", op, ": codes must have at least 1 dim");
  const int64_t code_dim = codes.size(-1);
  TORCH_CHECK(code_dim > 0 && (code_dim * 2) % 16 == 0, "tinyops.", op,
              ": codes last dim * 2 must be positive and divisible by 16");
  const int64_t dim = code_dim * 2;
  TORCH_CHECK(scales.dim() == codes.dim() && scales.size(-1) == dim / 16,
              "tinyops.", op, ": scales must have shape codes.shape[:-1] + (dim / 16,)");
  for (int64_t i = 0; i + 1 < codes.dim(); ++i) {
    TORCH_CHECK(scales.size(i) == codes.size(i), "tinyops.", op, ": scales shape mismatch");
  }
  const at::ScalarType out_dtype = out_dtype_opt.value_or(at::kBFloat16);
  TORCH_CHECK(out_dtype == at::kFloat || out_dtype == at::kHalf || out_dtype == at::kBFloat16,
              "tinyops.", op, ": out_dtype must be float32/float16/bfloat16");
  std::vector<int64_t> out_shape(codes.sizes().begin(), codes.sizes().end());
  out_shape.back() = dim;
  auto out = torch::empty(out_shape, codes.options().dtype(out_dtype));
  const int64_t rows = codes.numel() / code_dim;
  if (rows == 0) {
    return out;
  }
  if (codes.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    const int64_t total = rows * (dim / 16);
    const int threads = 128;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_dtype, "dequant_compressed_kv_fp4", [&] {
      DequantKernel<scalar_t><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
          codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(),
          reinterpret_cast<scalar_t*>(out.data_ptr()), total, dim);
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_dtype, "dequant_compressed_kv_fp4", [&] {
      DequantCpu<scalar_t>(codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(),
                           reinterpret_cast<scalar_t*>(out.data_ptr()), rows, dim);
    });
  }
  return out;
}

}  // namespace tinyops
