/*!
 * \file tinyops/ops/grouped_gemma_rmsnorm.cu
 * \brief Grouped Gemma RMSNorm: the last dimension H is split into groups of
 * ``group_size`` elements and variance is computed per (token, group) chunk:
 *   y[..., i] = x[..., i] * rsqrt(mean_{j in group(i)}(x[..., j]^2) + eps)
 *               * (1 + weight[i])
 * With ``group_size == H`` this reduces to ``gemma_rmsnorm``. Used by Qwen4
 * mHC (``hc * hidden`` split into ``hc`` groups of ``hidden``) and PLE.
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
void GroupedGemmaRmsNormCpu(const scalar_t* x, const scalar_t* weight, scalar_t* y,
                            int64_t rows, int64_t hidden, int64_t group_size, float eps) {
  const int64_t num_groups = hidden / group_size;
  for (int64_t row = 0; row < rows; ++row) {
    for (int64_t g = 0; g < num_groups; ++g) {
      const scalar_t* xc = x + row * hidden + g * group_size;
      const scalar_t* wc = weight + g * group_size;
      scalar_t* yc = y + row * hidden + g * group_size;
      double sum_sq = 0.0;
      for (int64_t i = 0; i < group_size; ++i) {
        double v = static_cast<double>(xc[i]);
        sum_sq += v * v;
      }
      const float inv_rms =
          static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(group_size) + eps));
      for (int64_t i = 0; i < group_size; ++i) {
        float v = static_cast<float>(xc[i]);
        float w = 1.0f + static_cast<float>(wc[i]);
        yc[i] = static_cast<scalar_t>(v * inv_rms * w);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: one block per (token, group) chunk, two-pass (sum of squares ->
// normalize). Chunks are contiguous in memory, so block ``chunk`` reads/writes
// elements [chunk * group_size, (chunk + 1) * group_size) and uses the weight
// slice [(chunk % num_groups) * group_size, ...). A grid-stride loop over
// chunks keeps the grid bounded for large token counts.
// ---------------------------------------------------------------------------
template <typename scalar_t, int kThreads>
__global__ void GroupedGemmaRmsNormKernel(const scalar_t* __restrict__ x,
                                          const scalar_t* __restrict__ weight,
                                          scalar_t* __restrict__ y, int64_t group_size,
                                          int64_t num_groups, int64_t chunks, float eps,
                                          bool vectorized) {
  using Traits = RowVecTraits<scalar_t>;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  for (int64_t chunk = blockIdx.x; chunk < chunks; chunk += gridDim.x) {
    const int64_t g = chunk % num_groups;
    const scalar_t* xc = x + chunk * group_size;
    const scalar_t* wc = weight + g * group_size;
    scalar_t* yc = y + chunk * group_size;

    float sum_sq = 0.0f;
    if (vectorized) {
      const int64_t nvec = group_size / Traits::kElems;
      const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(xc);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float f[Traits::kElems];
        Traits::Unpack(xv[i], f);
#pragma unroll
        for (int k = 0; k < Traits::kElems; ++k) {
          sum_sq += f[k] * f[k];
        }
      }
    } else {
      for (int64_t i = tid; i < group_size; i += kThreads) {
        float v = static_cast<float>(xc[i]);
        sum_sq += v * v;
      }
    }

    const float total = BlockReduceSum<kThreads>(sum_sq, shared);
    const float inv_rms = rsqrtf(total / static_cast<float>(group_size) + eps);

    if (vectorized) {
      const int64_t nvec = group_size / Traits::kElems;
      const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(xc);
      const typename Traits::Raw* wv = reinterpret_cast<const typename Traits::Raw*>(wc);
      typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(yc);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float f[Traits::kElems];
        float w[Traits::kElems];
        Traits::Unpack(xv[i], f);
        Traits::Unpack(wv[i], w);
#pragma unroll
        for (int k = 0; k < Traits::kElems; ++k) {
          f[k] = f[k] * inv_rms * (1.0f + w[k]);
        }
        yv[i] = Traits::Pack(f);
      }
    } else {
      for (int64_t i = tid; i < group_size; i += kThreads) {
        float v = static_cast<float>(xc[i]);
        float w = 1.0f + static_cast<float>(wc[i]);
        yc[i] = static_cast<scalar_t>(v * inv_rms * w);
      }
    }
  }
}

// Single global read of x: fp32 values are cached in registers between the
// sum-of-squares pass and the normalize pass.
template <typename scalar_t, int kThreads, int kVecs>
__global__ void GroupedGemmaRmsNormCachedKernel(const scalar_t* __restrict__ x,
                                                const scalar_t* __restrict__ weight,
                                                scalar_t* __restrict__ y, int64_t group_size,
                                                int64_t num_groups, int64_t chunks, float eps) {
  using Traits = RowVecTraits<scalar_t>;
  constexpr int kElems = Traits::kElems;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  const int64_t nvec = group_size / kElems;
  for (int64_t chunk = blockIdx.x; chunk < chunks; chunk += gridDim.x) {
    const int64_t g = chunk % num_groups;
    const typename Traits::Raw* xv =
        reinterpret_cast<const typename Traits::Raw*>(x + chunk * group_size);
    const typename Traits::Raw* wv =
        reinterpret_cast<const typename Traits::Raw*>(weight + g * group_size);
    typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(y + chunk * group_size);
    float cached[kVecs][kElems];
    float sum_sq = 0.0f;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int64_t i = tid + static_cast<int64_t>(j) * kThreads;
      if (i < nvec) {
        Traits::Unpack(xv[i], cached[j]);
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          sum_sq += cached[j][k] * cached[j][k];
        }
      }
    }
    const float total = BlockReduceSum<kThreads>(sum_sq, shared);
    const float inv_rms = rsqrtf(total / static_cast<float>(group_size) + eps);
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int64_t i = tid + static_cast<int64_t>(j) * kThreads;
      if (i < nvec) {
        float w[kElems];
        Traits::Unpack(wv[i], w);
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          cached[j][k] = cached[j][k] * inv_rms * (1.0f + w[k]);
        }
        yv[i] = Traits::Pack(cached[j]);
      }
    }
  }
}

template <typename scalar_t>
void LaunchGroupedGemmaRmsNormCuda(const scalar_t* x, const scalar_t* weight, scalar_t* y,
                                   int64_t rows, int64_t hidden, int64_t group_size, float eps,
                                   cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    const int64_t num_groups = hidden / group_size;
    const int64_t chunks = rows * num_groups;
    constexpr int64_t kMaxBlocks = 65535;
    const unsigned int blocks =
        static_cast<unsigned int>(chunks < kMaxBlocks ? chunks : kMaxBlocks);
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    const bool vectorized = group_size % kElems == 0 && IsAligned16(x) && IsAligned16(weight) &&
                            IsAligned16(y);
    if (vectorized) {
      const int64_t nvec = group_size / kElems;
      if (nvec <= 32) {
        GroupedGemmaRmsNormCachedKernel<scalar_t, 32, 1><<<blocks, 32, 0, stream>>>(
            x, weight, y, group_size, num_groups, chunks, eps);
      } else if (nvec <= 64) {
        GroupedGemmaRmsNormCachedKernel<scalar_t, 64, 1><<<blocks, 64, 0, stream>>>(
            x, weight, y, group_size, num_groups, chunks, eps);
      } else if (nvec <= 128) {
        GroupedGemmaRmsNormCachedKernel<scalar_t, 128, 1><<<blocks, 128, 0, stream>>>(
            x, weight, y, group_size, num_groups, chunks, eps);
      } else if (nvec <= 256) {
        GroupedGemmaRmsNormCachedKernel<scalar_t, 256, 1><<<blocks, 256, 0, stream>>>(
            x, weight, y, group_size, num_groups, chunks, eps);
      } else if (nvec <= 512) {
        GroupedGemmaRmsNormCachedKernel<scalar_t, 256, 2><<<blocks, 256, 0, stream>>>(
            x, weight, y, group_size, num_groups, chunks, eps);
      } else if (nvec <= 1024) {
        GroupedGemmaRmsNormCachedKernel<scalar_t, 256, 4><<<blocks, 256, 0, stream>>>(
            x, weight, y, group_size, num_groups, chunks, eps);
      } else if (nvec <= 2048) {
        GroupedGemmaRmsNormCachedKernel<scalar_t, 256, 8><<<blocks, 256, 0, stream>>>(
            x, weight, y, group_size, num_groups, chunks, eps);
      } else {
        GroupedGemmaRmsNormKernel<scalar_t, 256><<<blocks, 256, 0, stream>>>(
            x, weight, y, group_size, num_groups, chunks, eps, true);
      }
      return;
    }
    if (group_size <= 32) {
      GroupedGemmaRmsNormKernel<scalar_t, 32><<<blocks, 32, 0, stream>>>(
          x, weight, y, group_size, num_groups, chunks, eps, false);
    } else if (group_size <= 64) {
      GroupedGemmaRmsNormKernel<scalar_t, 64><<<blocks, 64, 0, stream>>>(
          x, weight, y, group_size, num_groups, chunks, eps, false);
    } else if (group_size <= 128) {
      GroupedGemmaRmsNormKernel<scalar_t, 128><<<blocks, 128, 0, stream>>>(
          x, weight, y, group_size, num_groups, chunks, eps, false);
    } else {
      GroupedGemmaRmsNormKernel<scalar_t, 256><<<blocks, 256, 0, stream>>>(
          x, weight, y, group_size, num_groups, chunks, eps, false);
    }
  }
}

}  // namespace

torch::Tensor GroupedGemmaRmsNorm(const torch::Tensor& x, const torch::Tensor& weight,
                                  int64_t group_size, double eps) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.grouped_gemma_rmsnorm: expected a CPU or CUDA tensor, got device ",
              x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.grouped_gemma_rmsnorm: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.grouped_gemma_rmsnorm: x must be contiguous");
  TORCH_CHECK(x.dim() >= 1, "tinyops.grouped_gemma_rmsnorm: x must have at least 1 dimension");
  TORCH_CHECK(weight.is_contiguous(), "tinyops.grouped_gemma_rmsnorm: weight must be contiguous");
  TORCH_CHECK(weight.dim() == 1, "tinyops.grouped_gemma_rmsnorm: weight must be 1-D");
  TORCH_CHECK(weight.device() == x.device(),
              "tinyops.grouped_gemma_rmsnorm: weight must be on the same device as x");
  TORCH_CHECK(weight.scalar_type() == x.scalar_type(),
              "tinyops.grouped_gemma_rmsnorm: weight must have the same dtype as x");
  TORCH_CHECK(eps >= 0.0, "tinyops.grouped_gemma_rmsnorm: eps must be non-negative, got ", eps);
  TORCH_CHECK(group_size > 0, "tinyops.grouped_gemma_rmsnorm: group_size must be > 0, got ",
              group_size);

  const int64_t hidden = x.size(-1);
  TORCH_CHECK(hidden > 0, "tinyops.grouped_gemma_rmsnorm: normalized dimension must be > 0");
  TORCH_CHECK(hidden % group_size == 0,
              "tinyops.grouped_gemma_rmsnorm: hidden size (", hidden,
              ") must be divisible by group_size (", group_size, ")");
  TORCH_CHECK(weight.numel() == hidden, "tinyops.grouped_gemma_rmsnorm: weight size ",
              weight.numel(), " does not match hidden size ", hidden);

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
        at::kHalf, at::kBFloat16, x.scalar_type(), "grouped_gemma_rmsnorm_cuda", [&] {
          LaunchGroupedGemmaRmsNormCuda<scalar_t>(x.data_ptr<scalar_t>(),
                                                  weight.data_ptr<scalar_t>(),
                                                  y.data_ptr<scalar_t>(), rows, hidden,
                                                  group_size, eps_f, stream);
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, x.scalar_type(), "grouped_gemma_rmsnorm_cpu", [&] {
        GroupedGemmaRmsNormCpu<scalar_t>(x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                         y.data_ptr<scalar_t>(), rows, hidden, group_size,
                                         eps_f);
      });
  return y;
}

}  // namespace tinyops
