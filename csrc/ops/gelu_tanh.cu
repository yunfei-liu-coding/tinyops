/*!
 * \file tinyops/ops/gelu_tanh.cu
 * \brief Tanh-approximate GELU activation:
 *   y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
 */
#include <cmath>
#include <cstdint>
#include <type_traits>

#include <ATen/Dispatch.h>

#include "tinyops/activation.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t>
void GeluTanhCpu(const scalar_t* x, scalar_t* y, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    y[i] = static_cast<scalar_t>(GeluTanhFloat(static_cast<float>(x[i])));
  }
}

// ---------------------------------------------------------------------------
// CUDA: scalar fallback (unaligned pointers or tiny tensors)
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void GeluTanhKernel(const scalar_t* __restrict__ x, scalar_t* __restrict__ y,
                               int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (; idx < n; idx += stride) {
    y[idx] = static_cast<scalar_t>(GeluTanhFloat(static_cast<float>(x[idx])));
  }
}

// ---------------------------------------------------------------------------
// CUDA: 128-bit vectorized main body (float4 / 8x fp16 / 8x bf16) + scalar tail
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void GeluTanhKernelVec(const scalar_t* __restrict__ x, scalar_t* __restrict__ y,
                                  int64_t n) {
  using Traits = RowVecTraits<scalar_t>;
  const int64_t nvec = n / Traits::kElems;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(x);
  typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(y);
  for (int64_t i = tid; i < nvec; i += stride) {
    float f[Traits::kElems];
    Traits::Unpack(xv[i], f);
#pragma unroll
    for (int k = 0; k < Traits::kElems; ++k) {
      f[k] = GeluTanhFloat(f[k]);
    }
    yv[i] = Traits::Pack(f);
  }
  for (int64_t i = nvec * Traits::kElems + tid; i < n; i += stride) {
    y[i] = static_cast<scalar_t>(GeluTanhFloat(static_cast<float>(x[i])));
  }
}

template <typename scalar_t>
void LaunchGeluTanhCuda(const scalar_t* x, scalar_t* y, int64_t n, cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    if (n >= kElems && IsAligned16(x) && IsAligned16(y)) {
      GeluTanhKernelVec<scalar_t>
          <<<NumBlocks(n / kElems), kThreadsPerBlock, 0, stream>>>(x, y, n);
      return;
    }
  }
  GeluTanhKernel<scalar_t><<<NumBlocks(n), kThreadsPerBlock, 0, stream>>>(x, y, n);
}

}  // namespace

torch::Tensor GeluTanh(const torch::Tensor& x) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.gelu_tanh: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.gelu_tanh: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.gelu_tanh: x must be contiguous");

  torch::Tensor y = torch::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) {
    return y;
  }

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "gelu_tanh_cuda",
                                    [&] {
                                      LaunchGeluTanhCuda<scalar_t>(
                                          x.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), n,
                                          stream);
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "gelu_tanh_cpu", [&] {
    GeluTanhCpu<scalar_t>(x.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), n);
  });
  return y;
}

}  // namespace tinyops
