/*!
 * \file tinyops/ops/linear_w8a8.cu
 * \brief W8A8 int8 linear: y = (x_q @ w_q^T) dequantized with per-token x_scale
 *        and per-channel w_scale, plus optional bias.
 *
 * x_q is int8 (..., K), w_q is int8 (N, K); the dot products accumulate exactly
 * in int32 (Tensor Core mma.sync.m16n8k32 through CUTLASS when the shapes are
 * 16-byte aligned, otherwise a naive int32 kernel), and the int32 accumulator
 * is converted to fp32 once, scaled by x_scale[m] * w_scale[n] (+ bias) and
 * rounded once to the requested output dtype.
 */
#include <algorithm>
#include <climits>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include <ATen/Dispatch.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"

#if defined(__has_include)
#if __has_include(<cutlass/cutlass.h>)
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/linear_combination_clamp.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/layout/matrix.h>
#define TINYOPS_HAS_CUTLASS 1
#endif
#endif
#ifndef TINYOPS_HAS_CUTLASS
#define TINYOPS_HAS_CUTLASS 0
#endif

namespace tinyops {
namespace {

// ---------------------------------------------------------------------------
// Bias / output vector helpers (4 contiguous elements)
// ---------------------------------------------------------------------------
template <typename bias_t>
__device__ __forceinline__ void LoadBias4(const bias_t* p, float out[4]) {
  if constexpr (std::is_same_v<bias_t, float>) {
    const float4 v = *reinterpret_cast<const float4*>(p);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  } else if constexpr (std::is_same_v<bias_t, at::Half>) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
  } else {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
  }
}

template <typename out_t>
__device__ __forceinline__ void StoreOut4(out_t* p, const float v[4]) {
  if constexpr (std::is_same_v<out_t, float>) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
  } else if constexpr (std::is_same_v<out_t, at::Half>) {
    const __half2 h0 = __floats2half2_rn(v[0], v[1]);
    const __half2 h1 = __floats2half2_rn(v[2], v[3]);
    uint2 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&h0);
    raw.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(p) = raw;
  } else {
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 h1 = __floats2bfloat162_rn(v[2], v[3]);
    uint2 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&h0);
    raw.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(p) = raw;
  }
}

// ---------------------------------------------------------------------------
// CUDA: fused dequant + bias (int32 accumulator -> out dtype)
// ---------------------------------------------------------------------------
template <typename out_t, typename bias_t>
__global__ void DequantBiasKernel(const int32_t* __restrict__ acc, const float* __restrict__ xs,
                                  const float* __restrict__ ws, const bias_t* __restrict__ bias,
                                  out_t* __restrict__ y, int64_t M, int64_t N) {
  const int64_t chunks = N >> 2;
  const int64_t total = M * chunks;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t m = idx / chunks;
    const int64_t col = (idx - m * chunks) * 4;
    const int4 a = *reinterpret_cast<const int4*>(acc + m * N + col);
    const float xscale = xs[m];
    const float4 wsv = *reinterpret_cast<const float4*>(ws + col);
    float v[4] = {
        static_cast<float>(a.x) * (xscale * wsv.x),
        static_cast<float>(a.y) * (xscale * wsv.y),
        static_cast<float>(a.z) * (xscale * wsv.z),
        static_cast<float>(a.w) * (xscale * wsv.w),
    };
    if (bias != nullptr) {
      float b[4];
      LoadBias4<bias_t>(bias + col, b);
      v[0] += b[0];
      v[1] += b[1];
      v[2] += b[2];
      v[3] += b[3];
    }
    StoreOut4<out_t>(y + m * N + col, v);
  }
}

// ---------------------------------------------------------------------------
// CUDA: naive int32-accumulating fallback (odd shapes / no CUTLASS)
// ---------------------------------------------------------------------------
template <typename out_t, typename bias_t>
__global__ void LinearW8A8NaiveKernel(const int8_t* __restrict__ xq,
                                      const float* __restrict__ xs,
                                      const int8_t* __restrict__ wq,
                                      const float* __restrict__ ws,
                                      const bias_t* __restrict__ bias, out_t* __restrict__ y,
                                      int64_t M, int64_t N, int64_t K) {
  const int64_t total = M * N;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t m = idx / N;
    const int64_t n = idx - m * N;
    const int8_t* xr = xq + m * K;
    const int8_t* wr = wq + n * K;
    int32_t acc = 0;
    for (int64_t k = 0; k < K; ++k) {
      acc += static_cast<int32_t>(xr[k]) * static_cast<int32_t>(wr[k]);
    }
    float val = static_cast<float>(acc) * (xs[m] * ws[n]);
    if (bias != nullptr) {
      val += static_cast<float>(bias[n]);
    }
    y[idx] = static_cast<out_t>(val);
  }
}

// ---------------------------------------------------------------------------
// CUTLASS int8 Tensor Core GEMM (int32 accumulation, int32 output)
// ---------------------------------------------------------------------------
#if TINYOPS_HAS_CUTLASS
namespace cutlass_impl {

using EpilogueI32 =
    cutlass::epilogue::thread::LinearCombinationClamp<int32_t, 4, int32_t, int32_t>;
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;

using Int8GemmLarge = cutlass::gemm::device::Gemm<
    int8_t, cutlass::layout::RowMajor, int8_t, cutlass::layout::ColumnMajor, int32_t,
    cutlass::layout::RowMajor, int32_t, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>,
    cutlass::gemm::GemmShape<16, 8, 32>, EpilogueI32, Swizzle, 3>;

using Int8GemmSmall = cutlass::gemm::device::Gemm<
    int8_t, cutlass::layout::RowMajor, int8_t, cutlass::layout::ColumnMajor, int32_t,
    cutlass::layout::RowMajor, int32_t, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 128, 64>, cutlass::gemm::GemmShape<32, 64, 64>,
    cutlass::gemm::GemmShape<16, 8, 32>, EpilogueI32, Swizzle, 3>;

template <typename Gemm>
bool RunGemmI32(const int8_t* a, const int8_t* b, int32_t* d, int64_t M, int64_t N, int64_t K,
                cudaStream_t stream) {
  using LayoutA = typename Gemm::LayoutA;
  using LayoutB = typename Gemm::LayoutB;
  using LayoutC = typename Gemm::LayoutC;
  typename Gemm::Arguments args(
      cutlass::gemm::GemmCoord(static_cast<int>(M), static_cast<int>(N), static_cast<int>(K)),
      cutlass::TensorRef<int8_t const, LayoutA>(a, LayoutA(static_cast<int>(K))),
      cutlass::TensorRef<int8_t const, LayoutB>(b, LayoutB(static_cast<int>(K))),
      cutlass::TensorRef<int32_t const, LayoutC>(d, LayoutC(static_cast<int>(N))),
      cutlass::TensorRef<int32_t, LayoutC>(d, LayoutC(static_cast<int>(N))),
      typename Gemm::EpilogueOutputOp::Params(1, 0));
  Gemm gemm_op;
  cutlass::Status status = gemm_op.initialize(args, nullptr, stream);
  if (status != cutlass::Status::kSuccess) {
    return false;
  }
  status = gemm_op.run(stream);
  return status == cutlass::Status::kSuccess;
}

}  // namespace cutlass_impl
#endif  // TINYOPS_HAS_CUTLASS

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
inline float HostLoadBias(const void* bias, int64_t i, int bias_code) {
  if (bias_code == 0) {
    return static_cast<const float*>(bias)[i];
  }
  if (bias_code == 1) {
    return static_cast<float>(static_cast<const at::Half*>(bias)[i]);
  }
  return static_cast<float>(static_cast<const at::BFloat16*>(bias)[i]);
}

template <typename out_t>
void LinearW8A8Cpu(const int8_t* xq, const float* xs, const int8_t* wq, const float* ws,
                   const void* bias, int bias_code, out_t* y, int64_t M, int64_t N, int64_t K) {
  for (int64_t m = 0; m < M; ++m) {
    const int8_t* xr = xq + m * K;
    const float xscale = xs[m];
    for (int64_t n = 0; n < N; ++n) {
      const int8_t* wr = wq + n * K;
      int32_t acc = 0;
      for (int64_t k = 0; k < K; ++k) {
        acc += static_cast<int32_t>(xr[k]) * static_cast<int32_t>(wr[k]);
      }
      float val = static_cast<float>(acc) * (xscale * ws[n]);
      if (bias != nullptr) {
        val += HostLoadBias(bias, n, bias_code);
      }
      y[m * N + n] = static_cast<out_t>(val);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA launchers
// ---------------------------------------------------------------------------
template <typename out_t>
void LaunchFallbackCuda(const int8_t* xq, const float* xs, const int8_t* wq, const float* ws,
                        const void* bias, int bias_code, out_t* y, int64_t M, int64_t N,
                        int64_t K, cudaStream_t stream) {
  const unsigned int blocks = NumBlocks(M * N);
  if (bias == nullptr) {
    LinearW8A8NaiveKernel<out_t, float><<<blocks, kThreadsPerBlock, 0, stream>>>(
        xq, xs, wq, ws, nullptr, y, M, N, K);
  } else if (bias_code == 0) {
    LinearW8A8NaiveKernel<out_t, float><<<blocks, kThreadsPerBlock, 0, stream>>>(
        xq, xs, wq, ws, static_cast<const float*>(bias), y, M, N, K);
  } else if (bias_code == 1) {
    LinearW8A8NaiveKernel<out_t, at::Half><<<blocks, kThreadsPerBlock, 0, stream>>>(
        xq, xs, wq, ws, static_cast<const at::Half*>(bias), y, M, N, K);
  } else {
    LinearW8A8NaiveKernel<out_t, at::BFloat16><<<blocks, kThreadsPerBlock, 0, stream>>>(
        xq, xs, wq, ws, static_cast<const at::BFloat16*>(bias), y, M, N, K);
  }
}

template <typename out_t>
void LaunchDequantBiasCuda(const int32_t* acc, const float* xs, const float* ws, const void* bias,
                           int bias_code, out_t* y, int64_t M, int64_t N, cudaStream_t stream) {
  const int64_t total = M * (N >> 2);
  const unsigned int blocks = NumBlocks(total);
  if (bias == nullptr) {
    DequantBiasKernel<out_t, float><<<blocks, kThreadsPerBlock, 0, stream>>>(
        acc, xs, ws, nullptr, y, M, N);
  } else if (bias_code == 0) {
    DequantBiasKernel<out_t, float><<<blocks, kThreadsPerBlock, 0, stream>>>(
        acc, xs, ws, static_cast<const float*>(bias), y, M, N);
  } else if (bias_code == 1) {
    DequantBiasKernel<out_t, at::Half><<<blocks, kThreadsPerBlock, 0, stream>>>(
        acc, xs, ws, static_cast<const at::Half*>(bias), y, M, N);
  } else {
    DequantBiasKernel<out_t, at::BFloat16><<<blocks, kThreadsPerBlock, 0, stream>>>(
        acc, xs, ws, static_cast<const at::BFloat16*>(bias), y, M, N);
  }
}

int CachedSmCount() {
  static int sm_count = 0;
  if (sm_count == 0) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    }
    if (sm_count <= 0) {
      sm_count = 1;
    }
  }
  return sm_count;
}

template <typename out_t>
bool TryLaunchCutlassCuda(const int8_t* xq, const float* xs, const int8_t* wq, const float* ws,
                          const void* bias, int bias_code, int32_t* acc, out_t* y, int64_t M,
                          int64_t N, int64_t K, cudaStream_t stream) {
#if TINYOPS_HAS_CUTLASS
  const int64_t large_blocks = ((M + 127) / 128) * ((N + 127) / 128);
  const bool use_small = M <= 128 || large_blocks * 2 < CachedSmCount();
  const bool ok = use_small
                      ? cutlass_impl::RunGemmI32<cutlass_impl::Int8GemmSmall>(
                            xq, wq, acc, M, N, K, stream)
                      : cutlass_impl::RunGemmI32<cutlass_impl::Int8GemmLarge>(
                            xq, wq, acc, M, N, K, stream);
  if (!ok) {
    return false;
  }
  LaunchDequantBiasCuda<out_t>(acc, xs, ws, bias, bias_code, y, M, N, stream);
  return true;
#else
  (void)xq;
  (void)xs;
  (void)wq;
  (void)ws;
  (void)bias;
  (void)bias_code;
  (void)acc;
  (void)y;
  (void)M;
  (void)N;
  (void)K;
  (void)stream;
  return false;
#endif
}

template <typename out_t>
void LaunchLinearW8A8Cuda(const int8_t* xq, const float* xs, const int8_t* wq, const float* ws,
                          const void* bias, int bias_code, out_t* y, int64_t M, int64_t N,
                          int64_t K, const at::Device& device, cudaStream_t stream) {
  bool done = false;
#if TINYOPS_HAS_CUTLASS
  const bool dims_fit_int = M <= INT_MAX && N <= INT_MAX && K <= INT_MAX;
  const bool aligned = K % 16 == 0 && N % 16 == 0 && IsAligned16(xq) && IsAligned16(wq);
  if (K > 0 && dims_fit_int && aligned) {
    torch::Tensor acc =
        torch::empty({M, N}, torch::TensorOptions().dtype(at::kInt).device(device));
    done = TryLaunchCutlassCuda<out_t>(xq, xs, wq, ws, bias, bias_code,
                                       acc.data_ptr<int32_t>(), y, M, N, K, stream);
  }
#endif
  if (!done) {
    LaunchFallbackCuda<out_t>(xq, xs, wq, ws, bias, bias_code, y, M, N, K, stream);
  }
}

}  // namespace

torch::Tensor LinearW8A8(const torch::Tensor& x_q, const torch::Tensor& x_scale,
                         const torch::Tensor& w_q, const torch::Tensor& w_scale,
                         const std::optional<torch::Tensor>& bias_opt,
                         const std::optional<at::ScalarType>& out_dtype) {
  TORCH_CHECK(x_q.is_cpu() || x_q.is_cuda(),
              "tinyops.linear_w8a8: expected a CPU or CUDA tensor, got device ", x_q.device());
  TORCH_CHECK(x_q.scalar_type() == at::kChar, "tinyops.linear_w8a8: x_q must be int8, got ",
              x_q.scalar_type());
  TORCH_CHECK(x_q.is_contiguous(), "tinyops.linear_w8a8: x_q must be contiguous");
  TORCH_CHECK(x_q.dim() >= 1, "tinyops.linear_w8a8: x_q must have at least 1 dimension, got ",
              x_q.sizes());
  TORCH_CHECK(w_q.scalar_type() == at::kChar, "tinyops.linear_w8a8: w_q must be int8, got ",
              w_q.scalar_type());
  TORCH_CHECK(w_q.is_contiguous(), "tinyops.linear_w8a8: w_q must be contiguous");
  TORCH_CHECK(w_q.dim() == 2, "tinyops.linear_w8a8: w_q must be 2-D (N, K), got ", w_q.sizes());
  TORCH_CHECK(w_q.device() == x_q.device(),
              "tinyops.linear_w8a8: w_q must be on the same device as x_q");
  TORCH_CHECK(x_scale.device() == x_q.device() && w_scale.device() == x_q.device(),
              "tinyops.linear_w8a8: scales must be on the same device as x_q");
  TORCH_CHECK(x_scale.scalar_type() == at::kFloat && w_scale.scalar_type() == at::kFloat,
              "tinyops.linear_w8a8: scales must be float32");
  TORCH_CHECK(x_scale.is_contiguous() && w_scale.is_contiguous(),
              "tinyops.linear_w8a8: scales must be contiguous");

  const int64_t N = w_q.size(0);
  const int64_t K = w_q.size(1);
  TORCH_CHECK(x_q.size(-1) == K, "tinyops.linear_w8a8: x_q K dim ", x_q.size(-1),
              " must match w_q K dim ", K);
  std::vector<int64_t> row_shape(x_q.sizes().begin(), x_q.sizes().end() - 1);
  TORCH_CHECK(x_scale.sizes().equals(row_shape),
              "tinyops.linear_w8a8: x_scale must have shape ", row_shape, ", got ",
              x_scale.sizes());
  TORCH_CHECK(w_scale.dim() == 1 && w_scale.size(0) == N,
              "tinyops.linear_w8a8: w_scale must have shape (", N, ",), got ", w_scale.sizes());

  const at::ScalarType out_st = out_dtype.value_or(at::kFloat);
  TORCH_CHECK(out_st == at::kFloat || out_st == at::kHalf || out_st == at::kBFloat16,
              "tinyops.linear_w8a8: out_dtype must be float32, float16 or bfloat16, got ", out_st);

  const void* bias_ptr = nullptr;
  int bias_code = 0;
  if (bias_opt.has_value()) {
    const torch::Tensor& bias = *bias_opt;
    TORCH_CHECK(bias.dim() == 1 && bias.size(0) == N,
                "tinyops.linear_w8a8: bias must have shape (", N, ",), got ", bias.sizes());
    TORCH_CHECK(bias.device() == x_q.device(),
                "tinyops.linear_w8a8: bias must be on the same device as x_q");
    TORCH_CHECK(bias.is_contiguous(), "tinyops.linear_w8a8: bias must be contiguous");
    TORCH_CHECK(bias.scalar_type() == at::kFloat || bias.scalar_type() == at::kHalf ||
                    bias.scalar_type() == at::kBFloat16,
                "tinyops.linear_w8a8: bias dtype must be float32, float16 or bfloat16, got ",
                bias.scalar_type());
    bias_ptr = bias.data_ptr();
    bias_code = bias.scalar_type() == at::kFloat ? 0
                : (bias.scalar_type() == at::kHalf ? 1 : 2);
  }

  std::vector<int64_t> out_shape(x_q.sizes().begin(), x_q.sizes().end() - 1);
  out_shape.push_back(N);
  torch::Tensor y = torch::empty(out_shape, x_q.options().dtype(out_st));
  const int64_t M = x_scale.numel();
  if (M == 0 || N == 0) {
    return y;
  }

  if (x_q.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x_q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_st, "linear_w8a8_cuda", [&] {
      if constexpr (!std::is_same_v<scalar_t, double>) {
        LaunchLinearW8A8Cuda<scalar_t>(
            x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(),
            w_scale.data_ptr<float>(), bias_ptr, bias_code, y.data_ptr<scalar_t>(), M, N, K,
            x_q.device(), stream);
      }
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_st, "linear_w8a8_cpu", [&] {
    if constexpr (!std::is_same_v<scalar_t, double>) {
      LinearW8A8Cpu<scalar_t>(x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(),
                              w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(), bias_ptr,
                              bias_code, y.data_ptr<scalar_t>(), M, N, K);
    }
  });
  return y;
}

}  // namespace tinyops
