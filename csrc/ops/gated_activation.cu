/*!
 * \file tinyops/ops/gated_activation.cu
 * \brief Gated activation: split the last dim of x into (gate, up) halves and
 * compute y = act(gate) * up.
 */
#include <cmath>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include <ATen/Dispatch.h>

#include "tinyops/activation.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

// The reference rounds the activation to the input dtype before multiplying by
// the up half, so mirror that rounding boundary here.
template <typename scalar_t, int kAct>
__host__ __device__ __forceinline__ float GatedElement(float gate, float up) {
  const float activated = static_cast<float>(static_cast<scalar_t>(ActFloat<kAct>(gate)));
  return activated * up;
}

int ParseActivation(const std::string& activation) {
  TORCH_CHECK(activation == "silu" || activation == "gelu" || activation == "gelu_tanh",
              "tinyops.gated_activation: unsupported activation '", activation,
              "' (expected 'silu', 'gelu' or 'gelu_tanh')");
  if (activation == "silu") {
    return kActSilu;
  }
  if (activation == "gelu") {
    return kActGelu;
  }
  return kActGeluTanh;
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t, int kAct>
void GatedActivationCpu(const scalar_t* x, scalar_t* out, int64_t rows, int64_t half) {
  for (int64_t row = 0; row < rows; ++row) {
    const scalar_t* gate = x + row * (2 * half);
    const scalar_t* up = gate + half;
    scalar_t* dst = out + row * half;
    for (int64_t i = 0; i < half; ++i) {
      dst[i] = static_cast<scalar_t>(GatedElement<scalar_t, kAct>(
          static_cast<float>(gate[i]), static_cast<float>(up[i])));
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: one block per row, 128-bit vectorized over the half width + tail
// ---------------------------------------------------------------------------
template <typename scalar_t, int kAct, int kThreads>
__global__ void GatedActivationKernel(const scalar_t* __restrict__ x, scalar_t* __restrict__ out,
                                      int64_t rows, int64_t half, bool vectorized) {
  using Traits = RowVecTraits<scalar_t>;
  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const scalar_t* gate = x + row * (2 * half);
    const scalar_t* up = gate + half;
    scalar_t* dst = out + row * half;
    if (vectorized) {
      const int64_t nvec = half / Traits::kElems;
      const typename Traits::Raw* gv = reinterpret_cast<const typename Traits::Raw*>(gate);
      const typename Traits::Raw* uv = reinterpret_cast<const typename Traits::Raw*>(up);
      typename Traits::Raw* ov = reinterpret_cast<typename Traits::Raw*>(dst);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float g[Traits::kElems];
        float u[Traits::kElems];
        Traits::Unpack(gv[i], g);
        Traits::Unpack(uv[i], u);
#pragma unroll
        for (int k = 0; k < Traits::kElems; ++k) {
          g[k] = GatedElement<scalar_t, kAct>(g[k], u[k]);
        }
        ov[i] = Traits::Pack(g);
      }
      for (int64_t i = nvec * Traits::kElems + tid; i < half; i += kThreads) {
        dst[i] = static_cast<scalar_t>(GatedElement<scalar_t, kAct>(
            static_cast<float>(gate[i]), static_cast<float>(up[i])));
      }
    } else {
      for (int64_t i = tid; i < half; i += kThreads) {
        dst[i] = static_cast<scalar_t>(GatedElement<scalar_t, kAct>(
            static_cast<float>(gate[i]), static_cast<float>(up[i])));
      }
    }
  }
}

template <typename scalar_t, int kAct>
void LaunchGatedActivationCuda(const scalar_t* x, scalar_t* out, int64_t rows, int64_t half,
                               cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    const bool vectorized = half % kElems == 0 && IsAligned16(x) && IsAligned16(out);
    const int64_t work = vectorized ? half / kElems : half;
    constexpr int64_t kMaxBlocks = 65535;
    const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
    if (work <= 32) {
      GatedActivationKernel<scalar_t, kAct, 32>
          <<<blocks, 32, 0, stream>>>(x, out, rows, half, vectorized);
    } else if (work <= 64) {
      GatedActivationKernel<scalar_t, kAct, 64>
          <<<blocks, 64, 0, stream>>>(x, out, rows, half, vectorized);
    } else if (work <= 128) {
      GatedActivationKernel<scalar_t, kAct, 128>
          <<<blocks, 128, 0, stream>>>(x, out, rows, half, vectorized);
    } else {
      GatedActivationKernel<scalar_t, kAct, 256>
          <<<blocks, 256, 0, stream>>>(x, out, rows, half, vectorized);
    }
  }
}

template <typename scalar_t>
void DispatchGatedActivationCuda(const scalar_t* x, scalar_t* out, int64_t rows, int64_t half,
                                 int act, cudaStream_t stream) {
  switch (act) {
    case kActSilu:
      LaunchGatedActivationCuda<scalar_t, kActSilu>(x, out, rows, half, stream);
      break;
    case kActGelu:
      LaunchGatedActivationCuda<scalar_t, kActGelu>(x, out, rows, half, stream);
      break;
    default:
      LaunchGatedActivationCuda<scalar_t, kActGeluTanh>(x, out, rows, half, stream);
      break;
  }
}

template <typename scalar_t>
void DispatchGatedActivationCpu(const scalar_t* x, scalar_t* out, int64_t rows, int64_t half,
                                int act) {
  switch (act) {
    case kActSilu:
      GatedActivationCpu<scalar_t, kActSilu>(x, out, rows, half);
      break;
    case kActGelu:
      GatedActivationCpu<scalar_t, kActGelu>(x, out, rows, half);
      break;
    default:
      GatedActivationCpu<scalar_t, kActGeluTanh>(x, out, rows, half);
      break;
  }
}

torch::Tensor GatedActivationImpl(const torch::Tensor& x, int act, const char* op_name) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(), op_name, ": expected a CPU or CUDA tensor, got device ",
              x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              op_name, ": unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), op_name, ": x must be contiguous");
  TORCH_CHECK(x.dim() >= 1, op_name, ": x must have at least 1 dimension");
  const int64_t fused = x.size(-1);
  TORCH_CHECK(fused % 2 == 0, op_name, ": last dimension must be even, got ", fused);

  std::vector<int64_t> out_sizes(x.sizes().begin(), x.sizes().end());
  const int64_t half = fused / 2;
  out_sizes.back() = half;
  torch::Tensor out = torch::empty(out_sizes, x.options());
  if (out.numel() == 0) {
    return out;
  }
  const int64_t rows = x.numel() / fused;

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                    "gated_activation_cuda", [&] {
                                      DispatchGatedActivationCuda<scalar_t>(
                                          x.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), rows,
                                          half, act, stream);
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                  "gated_activation_cpu", [&] {
                                    DispatchGatedActivationCpu<scalar_t>(
                                        x.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), rows,
                                        half, act);
                                  });
  return out;
}

}  // namespace

torch::Tensor GatedActivation(const torch::Tensor& x, const std::string& activation) {
  return GatedActivationImpl(x, ParseActivation(activation), "tinyops.gated_activation");
}

torch::Tensor GeluAndMul(const torch::Tensor& x) {
  return GatedActivationImpl(x, kActGelu, "tinyops.gelu_and_mul");
}

torch::Tensor GeluTanhAndMul(const torch::Tensor& x) {
  return GatedActivationImpl(x, kActGeluTanh, "tinyops.gelu_tanh_and_mul");
}

}  // namespace tinyops
