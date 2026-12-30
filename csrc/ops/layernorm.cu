/*!
 * \file tinyops/ops/layernorm.cu
 * \brief LayerNorm over the last dimension:
 * y = (x - mean(x)) * rsqrt(var(x) + eps) * weight + bias.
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

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t>
void LayerNormCpu(const scalar_t* x, const scalar_t* weight, const scalar_t* bias, scalar_t* y,
                  int64_t rows, int64_t hidden, float eps) {
  for (int64_t row = 0; row < rows; ++row) {
    const scalar_t* xr = x + row * hidden;
    scalar_t* yr = y + row * hidden;
    double sum = 0.0;
    for (int64_t i = 0; i < hidden; ++i) {
      sum += static_cast<double>(xr[i]);
    }
    const double mean = sum / static_cast<double>(hidden);
    double var_sum = 0.0;
    for (int64_t i = 0; i < hidden; ++i) {
      const double d = static_cast<double>(xr[i]) - mean;
      var_sum += d * d;
    }
    const float inv_std =
        static_cast<float>(1.0 / std::sqrt(var_sum / static_cast<double>(hidden) + eps));
    const float mean_f = static_cast<float>(mean);
    for (int64_t i = 0; i < hidden; ++i) {
      const float v = static_cast<float>(xr[i]);
      const float w = static_cast<float>(weight[i]);
      const float b = static_cast<float>(bias[i]);
      yr[i] = static_cast<scalar_t>((v - mean_f) * inv_std * w + b);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: one block per row, three-pass (mean -> variance -> affine)
// ---------------------------------------------------------------------------
template <typename scalar_t, int kThreads>
__global__ void LayerNormKernel(const scalar_t* __restrict__ x,
                                const scalar_t* __restrict__ weight,
                                const scalar_t* __restrict__ bias, scalar_t* __restrict__ y,
                                int64_t rows, int64_t hidden, float eps, bool vectorized) {
  using Traits = RowVecTraits<scalar_t>;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const scalar_t* xr = x + row * hidden;
    scalar_t* yr = y + row * hidden;

    float sum = 0.0f;
    if (vectorized) {
      const int64_t nvec = hidden / Traits::kElems;
      const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(xr);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float f[Traits::kElems];
        Traits::Unpack(xv[i], f);
#pragma unroll
        for (int k = 0; k < Traits::kElems; ++k) {
          sum += f[k];
        }
      }
    } else {
      for (int64_t i = tid; i < hidden; i += kThreads) {
        sum += static_cast<float>(xr[i]);
      }
    }
    const float mean = BlockReduceSum<kThreads>(sum, shared) / static_cast<float>(hidden);

    float var_sum = 0.0f;
    if (vectorized) {
      const int64_t nvec = hidden / Traits::kElems;
      const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(xr);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float f[Traits::kElems];
        Traits::Unpack(xv[i], f);
#pragma unroll
        for (int k = 0; k < Traits::kElems; ++k) {
          const float d = f[k] - mean;
          var_sum += d * d;
        }
      }
    } else {
      for (int64_t i = tid; i < hidden; i += kThreads) {
        const float d = static_cast<float>(xr[i]) - mean;
        var_sum += d * d;
      }
    }
    const float inv_std =
        rsqrtf(BlockReduceSum<kThreads>(var_sum, shared) / static_cast<float>(hidden) + eps);

    if (vectorized) {
      const int64_t nvec = hidden / Traits::kElems;
      const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(xr);
      const typename Traits::Raw* wv = reinterpret_cast<const typename Traits::Raw*>(weight);
      const typename Traits::Raw* bv = reinterpret_cast<const typename Traits::Raw*>(bias);
      typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(yr);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float f[Traits::kElems];
        float w[Traits::kElems];
        float b[Traits::kElems];
        Traits::Unpack(xv[i], f);
        Traits::Unpack(wv[i], w);
        Traits::Unpack(bv[i], b);
#pragma unroll
        for (int k = 0; k < Traits::kElems; ++k) {
          f[k] = (f[k] - mean) * inv_std * w[k] + b[k];
        }
        yv[i] = Traits::Pack(f);
      }
    } else {
      for (int64_t i = tid; i < hidden; i += kThreads) {
        const float v = static_cast<float>(xr[i]);
        const float w = static_cast<float>(weight[i]);
        const float b = static_cast<float>(bias[i]);
        yr[i] = static_cast<scalar_t>((v - mean) * inv_std * w + b);
      }
    }
  }
}

// Single global read of x: fp32 values are cached in registers across the
// mean, variance and affine stages.
template <typename scalar_t, int kThreads, int kVecs>
__global__ void LayerNormCachedKernel(const scalar_t* __restrict__ x,
                                      const scalar_t* __restrict__ weight,
                                      const scalar_t* __restrict__ bias, scalar_t* __restrict__ y,
                                      int64_t rows, int64_t hidden, float eps) {
  using Traits = RowVecTraits<scalar_t>;
  constexpr int kElems = Traits::kElems;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  const int64_t nvec = hidden / kElems;
  const typename Traits::Raw* wv = reinterpret_cast<const typename Traits::Raw*>(weight);
  const typename Traits::Raw* bv = reinterpret_cast<const typename Traits::Raw*>(bias);
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const typename Traits::Raw* xv =
        reinterpret_cast<const typename Traits::Raw*>(x + row * hidden);
    typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(y + row * hidden);
    float cached[kVecs][kElems];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int64_t i = tid + static_cast<int64_t>(j) * kThreads;
      if (i < nvec) {
        Traits::Unpack(xv[i], cached[j]);
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          sum += cached[j][k];
        }
      }
    }
    const float mean = BlockReduceSum<kThreads>(sum, shared) / static_cast<float>(hidden);

    float var_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int64_t i = tid + static_cast<int64_t>(j) * kThreads;
      if (i < nvec) {
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          const float d = cached[j][k] - mean;
          var_sum += d * d;
        }
      }
    }
    const float inv_std =
        rsqrtf(BlockReduceSum<kThreads>(var_sum, shared) / static_cast<float>(hidden) + eps);
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int64_t i = tid + static_cast<int64_t>(j) * kThreads;
      if (i < nvec) {
        float w[kElems];
        float b[kElems];
        Traits::Unpack(wv[i], w);
        Traits::Unpack(bv[i], b);
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          cached[j][k] = (cached[j][k] - mean) * inv_std * w[k] + b[k];
        }
        yv[i] = Traits::Pack(cached[j]);
      }
    }
  }
}

template <typename scalar_t>
void LaunchLayerNormCuda(const scalar_t* x, const scalar_t* weight, const scalar_t* bias,
                         scalar_t* y, int64_t rows, int64_t hidden, float eps,
                         cudaStream_t stream) {
  constexpr int64_t kMaxBlocks = 65535;
  const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    const bool vectorized = hidden % kElems == 0 && IsAligned16(x) && IsAligned16(weight) &&
                            IsAligned16(bias) && IsAligned16(y);
    if (vectorized) {
      const int64_t nvec = hidden / kElems;
      if (nvec <= 32) {
        LayerNormCachedKernel<scalar_t, 32, 1><<<blocks, 32, 0, stream>>>(x, weight, bias, y, rows,
                                                                          hidden, eps);
      } else if (nvec <= 64) {
        LayerNormCachedKernel<scalar_t, 64, 1><<<blocks, 64, 0, stream>>>(x, weight, bias, y, rows,
                                                                          hidden, eps);
      } else if (nvec <= 128) {
        LayerNormCachedKernel<scalar_t, 128, 1><<<blocks, 128, 0, stream>>>(
            x, weight, bias, y, rows, hidden, eps);
      } else if (nvec <= 256) {
        LayerNormCachedKernel<scalar_t, 256, 1><<<blocks, 256, 0, stream>>>(
            x, weight, bias, y, rows, hidden, eps);
      } else if (nvec <= 512) {
        LayerNormCachedKernel<scalar_t, 256, 2><<<blocks, 256, 0, stream>>>(
            x, weight, bias, y, rows, hidden, eps);
      } else if (nvec <= 1024) {
        LayerNormCachedKernel<scalar_t, 256, 4><<<blocks, 256, 0, stream>>>(
            x, weight, bias, y, rows, hidden, eps);
      } else if (nvec <= 2048) {
        LayerNormCachedKernel<scalar_t, 256, 8><<<blocks, 256, 0, stream>>>(
            x, weight, bias, y, rows, hidden, eps);
      } else {
        LayerNormKernel<scalar_t, 256><<<blocks, 256, 0, stream>>>(x, weight, bias, y, rows,
                                                                   hidden, eps, true);
      }
      return;
    }
    if (hidden <= 32) {
      LayerNormKernel<scalar_t, 32><<<blocks, 32, 0, stream>>>(x, weight, bias, y, rows, hidden,
                                                               eps, false);
    } else if (hidden <= 64) {
      LayerNormKernel<scalar_t, 64><<<blocks, 64, 0, stream>>>(x, weight, bias, y, rows, hidden,
                                                               eps, false);
    } else if (hidden <= 128) {
      LayerNormKernel<scalar_t, 128><<<blocks, 128, 0, stream>>>(x, weight, bias, y, rows, hidden,
                                                                 eps, false);
    } else {
      LayerNormKernel<scalar_t, 256><<<blocks, 256, 0, stream>>>(x, weight, bias, y, rows, hidden,
                                                                 eps, false);
    }
    return;
  }
}

}  // namespace

torch::Tensor LayerNorm(const torch::Tensor& x, const torch::Tensor& weight,
                        const torch::Tensor& bias, double eps) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.layernorm: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.layernorm: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.layernorm: x must be contiguous");
  TORCH_CHECK(x.dim() >= 1, "tinyops.layernorm: x must have at least 1 dimension");
  TORCH_CHECK(weight.is_contiguous(), "tinyops.layernorm: weight must be contiguous");
  TORCH_CHECK(weight.dim() == 1, "tinyops.layernorm: weight must be 1-D");
  TORCH_CHECK(weight.device() == x.device(),
              "tinyops.layernorm: weight must be on the same device as x");
  TORCH_CHECK(weight.scalar_type() == x.scalar_type(),
              "tinyops.layernorm: weight must have the same dtype as x");
  TORCH_CHECK(bias.is_contiguous(), "tinyops.layernorm: bias must be contiguous");
  TORCH_CHECK(bias.dim() == 1, "tinyops.layernorm: bias must be 1-D");
  TORCH_CHECK(bias.device() == x.device(),
              "tinyops.layernorm: bias must be on the same device as x");
  TORCH_CHECK(bias.scalar_type() == x.scalar_type(),
              "tinyops.layernorm: bias must have the same dtype as x");
  TORCH_CHECK(eps >= 0.0, "tinyops.layernorm: eps must be non-negative, got ", eps);

  const int64_t hidden = x.size(-1);
  TORCH_CHECK(hidden > 0, "tinyops.layernorm: normalized dimension must be > 0");
  TORCH_CHECK(weight.numel() == hidden, "tinyops.layernorm: weight size ", weight.numel(),
              " does not match hidden size ", hidden);
  TORCH_CHECK(bias.numel() == hidden, "tinyops.layernorm: bias size ", bias.numel(),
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
        at::kHalf, at::kBFloat16, x.scalar_type(), "layernorm_cuda", [&] {
          LaunchLayerNormCuda<scalar_t>(x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                        bias.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), rows,
                                        hidden, eps_f, stream);
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "layernorm_cpu", [&] {
    LayerNormCpu<scalar_t>(x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                           bias.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), rows, hidden, eps_f);
  });
  return y;
}

}  // namespace tinyops
