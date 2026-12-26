/*!
 * \file tinyops/ops/sigmoid_gate_mul.cu
 * \brief Sigmoid output gating: y = x * sigmoid(gate), used for the Qwen3.5
 * full-attention output gate.
 */
#include <cmath>
#include <cstdint>
#include <type_traits>

#include <ATen/Dispatch.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

__host__ __device__ __forceinline__ float SigmoidFloat(float x) {
#ifdef __CUDA_ARCH__
  return 1.0f / (1.0f + __expf(-x));
#else
  return 1.0f / (1.0f + std::exp(-x));
#endif
}

template <typename scalar_t>
__host__ __device__ __forceinline__ float SigmoidGateElement(float x, float gate) {
  return x * SigmoidFloat(gate);
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t>
void SigmoidGateMulCpu(const scalar_t* x, const scalar_t* gate, scalar_t* y, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    y[i] = static_cast<scalar_t>(SigmoidGateElement<scalar_t>(
        static_cast<float>(x[i]), static_cast<float>(gate[i])));
  }
}

// ---------------------------------------------------------------------------
// CUDA: scalar fallback (unaligned pointers or tiny tensors)
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void SigmoidGateMulKernel(const scalar_t* __restrict__ x,
                                     const scalar_t* __restrict__ gate, scalar_t* __restrict__ y,
                                     int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (; idx < n; idx += stride) {
    y[idx] = static_cast<scalar_t>(SigmoidGateElement<scalar_t>(
        static_cast<float>(x[idx]), static_cast<float>(gate[idx])));
  }
}

// ---------------------------------------------------------------------------
// CUDA: 128-bit vectorized main body (float4 / 8x fp16 / 8x bf16) + scalar tail
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void SigmoidGateMulKernelVec(const scalar_t* __restrict__ x,
                                        const scalar_t* __restrict__ gate,
                                        scalar_t* __restrict__ y, int64_t n) {
  using Traits = RowVecTraits<scalar_t>;
  const int64_t nvec = n / Traits::kElems;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(x);
  const typename Traits::Raw* gv = reinterpret_cast<const typename Traits::Raw*>(gate);
  typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(y);
  for (int64_t i = tid; i < nvec; i += stride) {
    float a[Traits::kElems];
    float g[Traits::kElems];
    Traits::Unpack(xv[i], a);
    Traits::Unpack(gv[i], g);
#pragma unroll
    for (int k = 0; k < Traits::kElems; ++k) {
      a[k] = SigmoidGateElement<scalar_t>(a[k], g[k]);
    }
    yv[i] = Traits::Pack(a);
  }
  for (int64_t i = nvec * Traits::kElems + tid; i < n; i += stride) {
    y[i] = static_cast<scalar_t>(SigmoidGateElement<scalar_t>(
        static_cast<float>(x[i]), static_cast<float>(gate[i])));
  }
}

template <typename scalar_t>
void LaunchSigmoidGateMulCuda(const scalar_t* x, const scalar_t* gate, scalar_t* y, int64_t n,
                              cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    if (n >= kElems && IsAligned16(x) && IsAligned16(gate) && IsAligned16(y)) {
      SigmoidGateMulKernelVec<scalar_t>
          <<<NumBlocks(n / kElems), kThreadsPerBlock, 0, stream>>>(x, gate, y, n);
      return;
    }
  }
  SigmoidGateMulKernel<scalar_t><<<NumBlocks(n), kThreadsPerBlock, 0, stream>>>(x, gate, y, n);
}

}  // namespace

torch::Tensor SigmoidGateMul(const torch::Tensor& x, const torch::Tensor& gate) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.sigmoid_gate_mul: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(gate.device() == x.device(),
              "tinyops.sigmoid_gate_mul: x and gate must be on the same device, got ", x.device(),
              " and ", gate.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.sigmoid_gate_mul: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(gate.scalar_type() == x.scalar_type(),
              "tinyops.sigmoid_gate_mul: x and gate must have the same dtype, got ",
              x.scalar_type(), " and ", gate.scalar_type());
  TORCH_CHECK(x.is_contiguous(), "tinyops.sigmoid_gate_mul: x must be contiguous");
  TORCH_CHECK(gate.is_contiguous(), "tinyops.sigmoid_gate_mul: gate must be contiguous");
  TORCH_CHECK(x.sizes().equals(gate.sizes()),
              "tinyops.sigmoid_gate_mul: x and gate must have the same shape, got ", x.sizes(),
              " and ", gate.sizes());

  torch::Tensor y = torch::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) {
    return y;
  }

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                    "sigmoid_gate_mul_cuda", [&] {
                                      LaunchSigmoidGateMulCuda<scalar_t>(
                                          x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(),
                                          y.data_ptr<scalar_t>(), n, stream);
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                  "sigmoid_gate_mul_cpu", [&] {
                                    SigmoidGateMulCpu<scalar_t>(
                                        x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(),
                                        y.data_ptr<scalar_t>(), n);
                                  });
  return y;
}

}  // namespace tinyops
