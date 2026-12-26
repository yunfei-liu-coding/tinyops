/*!
 * \file tinyops/ops/silu_and_mul.cu
 * \brief Separate-input SwiGLU: y = silu(gate) * up with independently
 * allocated gate / up tensors (Qwen3 / Qwen3.5 gate_proj / up_proj outputs).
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

// Mirror ``gated_activation``: round the activated gate back to the input dtype
// before multiplying by ``up``.
template <typename scalar_t>
__host__ __device__ __forceinline__ float SiluMulElement(float gate, float up) {
  const float activated = static_cast<float>(static_cast<scalar_t>(SiluFloat(gate)));
  return activated * up;
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t>
void SiluAndMulCpu(const scalar_t* gate, const scalar_t* up, scalar_t* y, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    y[i] = static_cast<scalar_t>(SiluMulElement<scalar_t>(
        static_cast<float>(gate[i]), static_cast<float>(up[i])));
  }
}

// ---------------------------------------------------------------------------
// CUDA: scalar fallback (unaligned pointers or tiny tensors)
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void SiluAndMulKernel(const scalar_t* __restrict__ gate,
                                 const scalar_t* __restrict__ up, scalar_t* __restrict__ y,
                                 int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (; idx < n; idx += stride) {
    y[idx] = static_cast<scalar_t>(SiluMulElement<scalar_t>(
        static_cast<float>(gate[idx]), static_cast<float>(up[idx])));
  }
}

// ---------------------------------------------------------------------------
// CUDA: 128-bit vectorized main body (float4 / 8x fp16 / 8x bf16) + scalar tail
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void SiluAndMulKernelVec(const scalar_t* __restrict__ gate,
                                    const scalar_t* __restrict__ up, scalar_t* __restrict__ y,
                                    int64_t n) {
  using Traits = RowVecTraits<scalar_t>;
  const int64_t nvec = n / Traits::kElems;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const typename Traits::Raw* gv = reinterpret_cast<const typename Traits::Raw*>(gate);
  const typename Traits::Raw* uv = reinterpret_cast<const typename Traits::Raw*>(up);
  typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(y);
  for (int64_t i = tid; i < nvec; i += stride) {
    float g[Traits::kElems];
    float u[Traits::kElems];
    Traits::Unpack(gv[i], g);
    Traits::Unpack(uv[i], u);
#pragma unroll
    for (int k = 0; k < Traits::kElems; ++k) {
      g[k] = SiluMulElement<scalar_t>(g[k], u[k]);
    }
    yv[i] = Traits::Pack(g);
  }
  for (int64_t i = nvec * Traits::kElems + tid; i < n; i += stride) {
    y[i] = static_cast<scalar_t>(SiluMulElement<scalar_t>(
        static_cast<float>(gate[i]), static_cast<float>(up[i])));
  }
}

template <typename scalar_t>
void LaunchSiluAndMulCuda(const scalar_t* gate, const scalar_t* up, scalar_t* y, int64_t n,
                          cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    if (n >= kElems && IsAligned16(gate) && IsAligned16(up) && IsAligned16(y)) {
      SiluAndMulKernelVec<scalar_t>
          <<<NumBlocks(n / kElems), kThreadsPerBlock, 0, stream>>>(gate, up, y, n);
      return;
    }
  }
  SiluAndMulKernel<scalar_t><<<NumBlocks(n), kThreadsPerBlock, 0, stream>>>(gate, up, y, n);
}

}  // namespace

torch::Tensor SiluAndMul(const torch::Tensor& gate, const torch::Tensor& up) {
  TORCH_CHECK(gate.is_cpu() || gate.is_cuda(),
              "tinyops.silu_and_mul: expected a CPU or CUDA tensor, got device ", gate.device());
  TORCH_CHECK(up.device() == gate.device(),
              "tinyops.silu_and_mul: gate and up must be on the same device, got ", gate.device(),
              " and ", up.device());
  TORCH_CHECK(gate.scalar_type() == at::kFloat || gate.scalar_type() == at::kHalf ||
                  gate.scalar_type() == at::kBFloat16,
              "tinyops.silu_and_mul: unsupported dtype ", gate.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(up.scalar_type() == gate.scalar_type(),
              "tinyops.silu_and_mul: gate and up must have the same dtype, got ",
              gate.scalar_type(), " and ", up.scalar_type());
  TORCH_CHECK(gate.is_contiguous(), "tinyops.silu_and_mul: gate must be contiguous");
  TORCH_CHECK(up.is_contiguous(), "tinyops.silu_and_mul: up must be contiguous");
  TORCH_CHECK(gate.sizes().equals(up.sizes()),
              "tinyops.silu_and_mul: gate and up must have the same shape, got ", gate.sizes(),
              " and ", up.sizes());

  torch::Tensor y = torch::empty_like(gate);
  const int64_t n = gate.numel();
  if (n == 0) {
    return y;
  }

  if (gate.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(gate.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, gate.scalar_type(),
                                    "silu_and_mul_cuda", [&] {
                                      LaunchSiluAndMulCuda<scalar_t>(
                                          gate.data_ptr<scalar_t>(), up.data_ptr<scalar_t>(),
                                          y.data_ptr<scalar_t>(), n, stream);
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, gate.scalar_type(),
                                  "silu_and_mul_cpu", [&] {
                                    SiluAndMulCpu<scalar_t>(gate.data_ptr<scalar_t>(),
                                                            up.data_ptr<scalar_t>(),
                                                            y.data_ptr<scalar_t>(), n);
                                  });
  return y;
}

}  // namespace tinyops
