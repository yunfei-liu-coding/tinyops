/*!
 * \file tinyops/ops/rmsnorm_silu_mul.cu
 * \brief Gated RMSNorm over the last dimension:
 *   y = rmsnorm(x, weight, eps) * silu(gate)
 * with fp32 reduction and gate, cast back to x.dtype once at the end.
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
void RmsNormSiluMulCpu(const scalar_t* x, const scalar_t* gate, const scalar_t* weight,
                       scalar_t* y, int64_t rows, int64_t hidden, float eps) {
  for (int64_t row = 0; row < rows; ++row) {
    const scalar_t* xr = x + row * hidden;
    const scalar_t* gr = gate + row * hidden;
    scalar_t* yr = y + row * hidden;
    double sum_sq = 0.0;
    for (int64_t i = 0; i < hidden; ++i) {
      double v = static_cast<double>(xr[i]);
      sum_sq += v * v;
    }
    const float inv_rms =
        static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(hidden) + eps));
    for (int64_t i = 0; i < hidden; ++i) {
      const float v = static_cast<float>(xr[i]);
      const float w = static_cast<float>(weight[i]);
      const float g = SiluFloat(static_cast<float>(gr[i]));
      yr[i] = static_cast<scalar_t>(v * inv_rms * w * g);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: one block per row, two-pass (sum of squares -> normalize * silu(gate))
// ---------------------------------------------------------------------------
template <typename scalar_t, int kThreads>
__global__ void RmsNormSiluMulKernel(const scalar_t* __restrict__ x,
                                     const scalar_t* __restrict__ gate,
                                     const scalar_t* __restrict__ weight,
                                     scalar_t* __restrict__ y, int64_t rows, int64_t hidden,
                                     float eps, bool vectorized) {
  using Traits = RowVecTraits<scalar_t>;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const scalar_t* xr = x + row * hidden;
    const scalar_t* gr = gate + row * hidden;
    scalar_t* yr = y + row * hidden;

    float sum_sq = 0.0f;
    if (vectorized) {
      const int64_t nvec = hidden / Traits::kElems;
      const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(xr);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float f[Traits::kElems];
        Traits::Unpack(xv[i], f);
#pragma unroll
        for (int k = 0; k < Traits::kElems; ++k) {
          sum_sq += f[k] * f[k];
        }
      }
    } else {
      for (int64_t i = tid; i < hidden; i += kThreads) {
        float v = static_cast<float>(xr[i]);
        sum_sq += v * v;
      }
    }

    const float total = BlockReduceSum<kThreads>(sum_sq, shared);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);

    if (vectorized) {
      const int64_t nvec = hidden / Traits::kElems;
      const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(xr);
      const typename Traits::Raw* gv = reinterpret_cast<const typename Traits::Raw*>(gr);
      const typename Traits::Raw* wv = reinterpret_cast<const typename Traits::Raw*>(weight);
      typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(yr);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float f[Traits::kElems];
        float g[Traits::kElems];
        float w[Traits::kElems];
        Traits::Unpack(xv[i], f);
        Traits::Unpack(gv[i], g);
        Traits::Unpack(wv[i], w);
#pragma unroll
        for (int k = 0; k < Traits::kElems; ++k) {
          f[k] = f[k] * inv_rms * w[k] * SiluFloat(g[k]);
        }
        yv[i] = Traits::Pack(f);
      }
    } else {
      for (int64_t i = tid; i < hidden; i += kThreads) {
        const float v = static_cast<float>(xr[i]);
        const float w = static_cast<float>(weight[i]);
        const float g = SiluFloat(static_cast<float>(gr[i]));
        yr[i] = static_cast<scalar_t>(v * inv_rms * w * g);
      }
    }
  }
}

template <typename scalar_t>
void LaunchRmsNormSiluMulCuda(const scalar_t* x, const scalar_t* gate, const scalar_t* weight,
                              scalar_t* y, int64_t rows, int64_t hidden, float eps,
                              cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    const bool vectorized = hidden % kElems == 0 && IsAligned16(x) && IsAligned16(gate) &&
                            IsAligned16(weight) && IsAligned16(y);
    const int64_t work = vectorized ? hidden / kElems : hidden;
    constexpr int64_t kMaxBlocks = 65535;
    const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
    if (work <= 32) {
      RmsNormSiluMulKernel<scalar_t, 32><<<blocks, 32, 0, stream>>>(x, gate, weight, y, rows,
                                                                    hidden, eps, vectorized);
    } else if (work <= 64) {
      RmsNormSiluMulKernel<scalar_t, 64><<<blocks, 64, 0, stream>>>(x, gate, weight, y, rows,
                                                                    hidden, eps, vectorized);
    } else if (work <= 128) {
      RmsNormSiluMulKernel<scalar_t, 128><<<blocks, 128, 0, stream>>>(x, gate, weight, y, rows,
                                                                      hidden, eps, vectorized);
    } else {
      RmsNormSiluMulKernel<scalar_t, 256><<<blocks, 256, 0, stream>>>(x, gate, weight, y, rows,
                                                                      hidden, eps, vectorized);
    }
  }
}

}  // namespace

torch::Tensor RmsNormSiluMul(const torch::Tensor& x, const torch::Tensor& gate,
                             const torch::Tensor& weight, double eps) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.rmsnorm_silu_mul: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.rmsnorm_silu_mul: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.rmsnorm_silu_mul: x must be contiguous");
  TORCH_CHECK(x.dim() >= 1, "tinyops.rmsnorm_silu_mul: x must have at least 1 dimension");
  TORCH_CHECK(gate.is_contiguous(), "tinyops.rmsnorm_silu_mul: gate must be contiguous");
  TORCH_CHECK(gate.device() == x.device(),
              "tinyops.rmsnorm_silu_mul: gate must be on the same device as x");
  TORCH_CHECK(gate.scalar_type() == x.scalar_type(),
              "tinyops.rmsnorm_silu_mul: gate must have the same dtype as x");
  TORCH_CHECK(gate.sizes().equals(x.sizes()),
              "tinyops.rmsnorm_silu_mul: gate must have the same shape as x, got ", gate.sizes(),
              " and ", x.sizes());
  TORCH_CHECK(weight.is_contiguous(), "tinyops.rmsnorm_silu_mul: weight must be contiguous");
  TORCH_CHECK(weight.dim() == 1, "tinyops.rmsnorm_silu_mul: weight must be 1-D");
  TORCH_CHECK(weight.device() == x.device(),
              "tinyops.rmsnorm_silu_mul: weight must be on the same device as x");
  TORCH_CHECK(weight.scalar_type() == x.scalar_type(),
              "tinyops.rmsnorm_silu_mul: weight must have the same dtype as x");
  TORCH_CHECK(eps >= 0.0, "tinyops.rmsnorm_silu_mul: eps must be non-negative, got ", eps);

  const int64_t hidden = x.size(-1);
  TORCH_CHECK(hidden > 0, "tinyops.rmsnorm_silu_mul: normalized dimension must be > 0");
  TORCH_CHECK(weight.numel() == hidden, "tinyops.rmsnorm_silu_mul: weight size ", weight.numel(),
              " does not match hidden size ", hidden);

  torch::Tensor y = torch::empty_like(x);
  const int64_t rows = x.numel() / hidden;
  if (rows == 0) {
    return y;
  }
  const float eps_f = static_cast<float>(eps);

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "rmsnorm_silu_mul_cuda", [&] {
          LaunchRmsNormSiluMulCuda<scalar_t>(
              x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
              y.data_ptr<scalar_t>(), rows, hidden, eps_f, stream);
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, x.scalar_type(), "rmsnorm_silu_mul_cpu", [&] {
        RmsNormSiluMulCpu<scalar_t>(x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(),
                                    weight.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), rows,
                                    hidden, eps_f);
      });
  return y;
}

}  // namespace tinyops
