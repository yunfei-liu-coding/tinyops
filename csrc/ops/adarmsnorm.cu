/*!
 * \file tinyops/ops/adarmsnorm.cu
 * \brief Adaptive RMSNorm with (scale, shift, gate) modulation:
 *   normed = x * rsqrt(mean(x^2) + eps)
 *   scale, shift, gate = chunk(modulation, 3, dim=-1)
 *   out  = (normed * (1 + scale) + shift).to(x.dtype)
 *   gate = gate.to(x.dtype)
 */
#include <cmath>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <vector>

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
void AdaRmsNormCpu(const scalar_t* x, const scalar_t* modulation, scalar_t* out, scalar_t* gate,
                   int64_t rows, int64_t hidden, int64_t group, float eps) {
  for (int64_t row = 0; row < rows; ++row) {
    const int64_t mod_row = row / group;
    const scalar_t* xr = x + row * hidden;
    const scalar_t* scale = modulation + mod_row * (3 * hidden);
    const scalar_t* shift = scale + hidden;
    const scalar_t* gate_src = shift + hidden;
    scalar_t* yr = out + row * hidden;
    double sum_sq = 0.0;
    for (int64_t i = 0; i < hidden; ++i) {
      const double v = static_cast<double>(xr[i]);
      sum_sq += v * v;
    }
    const float inv_rms =
        static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(hidden) + eps));
    for (int64_t i = 0; i < hidden; ++i) {
      const float v = static_cast<float>(xr[i]);
      const float s = static_cast<float>(scale[i]);
      const float sh = static_cast<float>(shift[i]);
      yr[i] = static_cast<scalar_t>(v * inv_rms * (1.0f + s) + sh);
    }
    if (row % group == 0) {
      scalar_t* gr = gate + mod_row * hidden;
      for (int64_t i = 0; i < hidden; ++i) {
        gr[i] = gate_src[i];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: one block per row; modulation row is shared by ``group`` rows
// ---------------------------------------------------------------------------
template <typename scalar_t, int kThreads>
__global__ void AdaRmsNormKernel(const scalar_t* __restrict__ x,
                                 const scalar_t* __restrict__ modulation,
                                 scalar_t* __restrict__ out, scalar_t* __restrict__ gate,
                                 int64_t rows, int64_t hidden, int64_t group, float eps,
                                 bool vectorized) {
  using Traits = RowVecTraits<scalar_t>;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t mod_row = row / group;
    const scalar_t* xr = x + row * hidden;
    const scalar_t* mod = modulation + mod_row * (3 * hidden);
    const scalar_t* scale_p = mod;
    const scalar_t* shift_p = mod + hidden;
    const scalar_t* gate_p = mod + 2 * hidden;
    scalar_t* yr = out + row * hidden;
    const bool write_gate = (row % group) == 0;
    scalar_t* gr = gate + mod_row * hidden;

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
        const float v = static_cast<float>(xr[i]);
        sum_sq += v * v;
      }
    }

    const float inv_rms =
        rsqrtf(BlockReduceSum<kThreads>(sum_sq, shared) / static_cast<float>(hidden) + eps);

    if (vectorized) {
      const int64_t nvec = hidden / Traits::kElems;
      const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(xr);
      const typename Traits::Raw* sv = reinterpret_cast<const typename Traits::Raw*>(scale_p);
      const typename Traits::Raw* shv = reinterpret_cast<const typename Traits::Raw*>(shift_p);
      typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(yr);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float f[Traits::kElems];
        float s[Traits::kElems];
        float sh[Traits::kElems];
        Traits::Unpack(xv[i], f);
        Traits::Unpack(sv[i], s);
        Traits::Unpack(shv[i], sh);
#pragma unroll
        for (int k = 0; k < Traits::kElems; ++k) {
          f[k] = f[k] * inv_rms * (1.0f + s[k]) + sh[k];
        }
        yv[i] = Traits::Pack(f);
      }
      if (write_gate) {
        const typename Traits::Raw* gv = reinterpret_cast<const typename Traits::Raw*>(gate_p);
        typename Traits::Raw* gov = reinterpret_cast<typename Traits::Raw*>(gr);
        for (int64_t i = tid; i < nvec; i += kThreads) {
          gov[i] = gv[i];
        }
      }
    } else {
      for (int64_t i = tid; i < hidden; i += kThreads) {
        const float v = static_cast<float>(xr[i]);
        const float s = static_cast<float>(scale_p[i]);
        const float sh = static_cast<float>(shift_p[i]);
        yr[i] = static_cast<scalar_t>(v * inv_rms * (1.0f + s) + sh);
      }
      if (write_gate) {
        for (int64_t i = tid; i < hidden; i += kThreads) {
          gr[i] = gate_p[i];
        }
      }
    }
  }
}

// Single global read of x: fp32 values are cached in registers between the
// sum-of-squares pass and the modulation pass.
template <typename scalar_t, int kThreads, int kVecs>
__global__ void AdaRmsNormCachedKernel(const scalar_t* __restrict__ x,
                                       const scalar_t* __restrict__ modulation,
                                       scalar_t* __restrict__ out, scalar_t* __restrict__ gate,
                                       int64_t rows, int64_t hidden, int64_t group, float eps) {
  using Traits = RowVecTraits<scalar_t>;
  constexpr int kElems = Traits::kElems;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  const int64_t nvec = hidden / kElems;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t mod_row = row / group;
    const scalar_t* mod = modulation + mod_row * (3 * hidden);
    const scalar_t* scale_p = mod;
    const scalar_t* shift_p = mod + hidden;
    const bool write_gate = (row % group) == 0;
    const typename Traits::Raw* xv =
        reinterpret_cast<const typename Traits::Raw*>(x + row * hidden);
    const typename Traits::Raw* sv = reinterpret_cast<const typename Traits::Raw*>(scale_p);
    const typename Traits::Raw* shv = reinterpret_cast<const typename Traits::Raw*>(shift_p);
    typename Traits::Raw* yv =
        reinterpret_cast<typename Traits::Raw*>(out + row * hidden);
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
    const float inv_rms =
        rsqrtf(BlockReduceSum<kThreads>(sum_sq, shared) / static_cast<float>(hidden) + eps);
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int64_t i = tid + static_cast<int64_t>(j) * kThreads;
      if (i < nvec) {
        float s[kElems];
        float sh[kElems];
        Traits::Unpack(sv[i], s);
        Traits::Unpack(shv[i], sh);
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          cached[j][k] = cached[j][k] * inv_rms * (1.0f + s[k]) + sh[k];
        }
        yv[i] = Traits::Pack(cached[j]);
      }
    }
    if (write_gate) {
      const typename Traits::Raw* gv =
          reinterpret_cast<const typename Traits::Raw*>(mod + 2 * hidden);
      typename Traits::Raw* gov =
          reinterpret_cast<typename Traits::Raw*>(gate + mod_row * hidden);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        gov[i] = gv[i];
      }
    }
  }
}

template <typename scalar_t>
void LaunchAdaRmsNormCuda(const scalar_t* x, const scalar_t* modulation, scalar_t* out,
                          scalar_t* gate, int64_t rows, int64_t hidden, int64_t group, float eps,
                          cudaStream_t stream) {
  constexpr int64_t kMaxBlocks = 65535;
  const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    const bool vectorized = hidden % kElems == 0 && IsAligned16(x) && IsAligned16(modulation) &&
                            IsAligned16(out) && IsAligned16(gate);
    if (vectorized) {
      const int64_t nvec = hidden / kElems;
      if (nvec <= 32) {
        AdaRmsNormCachedKernel<scalar_t, 32, 1><<<blocks, 32, 0, stream>>>(
            x, modulation, out, gate, rows, hidden, group, eps);
      } else if (nvec <= 64) {
        AdaRmsNormCachedKernel<scalar_t, 64, 1><<<blocks, 64, 0, stream>>>(
            x, modulation, out, gate, rows, hidden, group, eps);
      } else if (nvec <= 128) {
        AdaRmsNormCachedKernel<scalar_t, 128, 1><<<blocks, 128, 0, stream>>>(
            x, modulation, out, gate, rows, hidden, group, eps);
      } else if (nvec <= 256) {
        AdaRmsNormCachedKernel<scalar_t, 256, 1><<<blocks, 256, 0, stream>>>(
            x, modulation, out, gate, rows, hidden, group, eps);
      } else if (nvec <= 512) {
        AdaRmsNormCachedKernel<scalar_t, 256, 2><<<blocks, 256, 0, stream>>>(
            x, modulation, out, gate, rows, hidden, group, eps);
      } else if (nvec <= 1024) {
        AdaRmsNormCachedKernel<scalar_t, 256, 4><<<blocks, 256, 0, stream>>>(
            x, modulation, out, gate, rows, hidden, group, eps);
      } else if (nvec <= 2048) {
        AdaRmsNormCachedKernel<scalar_t, 256, 8><<<blocks, 256, 0, stream>>>(
            x, modulation, out, gate, rows, hidden, group, eps);
      } else {
        AdaRmsNormKernel<scalar_t, 256><<<blocks, 256, 0, stream>>>(x, modulation, out, gate, rows,
                                                                    hidden, group, eps, true);
      }
      return;
    }
    if (hidden <= 32) {
      AdaRmsNormKernel<scalar_t, 32><<<blocks, 32, 0, stream>>>(x, modulation, out, gate, rows,
                                                                hidden, group, eps, false);
    } else if (hidden <= 64) {
      AdaRmsNormKernel<scalar_t, 64><<<blocks, 64, 0, stream>>>(x, modulation, out, gate, rows,
                                                                hidden, group, eps, false);
    } else if (hidden <= 128) {
      AdaRmsNormKernel<scalar_t, 128><<<blocks, 128, 0, stream>>>(
          x, modulation, out, gate, rows, hidden, group, eps, false);
    } else {
      AdaRmsNormKernel<scalar_t, 256><<<blocks, 256, 0, stream>>>(
          x, modulation, out, gate, rows, hidden, group, eps, false);
    }
    return;
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> AdaRmsNorm(const torch::Tensor& x,
                                                    const torch::Tensor& modulation, double eps) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.adarmsnorm: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.adarmsnorm: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.adarmsnorm: x must be contiguous");
  TORCH_CHECK(x.dim() >= 1, "tinyops.adarmsnorm: x must have at least 1 dimension");
  TORCH_CHECK(modulation.is_contiguous(), "tinyops.adarmsnorm: modulation must be contiguous");
  TORCH_CHECK(modulation.dim() >= 1, "tinyops.adarmsnorm: modulation must have at least 1 dimension");
  TORCH_CHECK(modulation.device() == x.device(),
              "tinyops.adarmsnorm: modulation must be on the same device as x");
  TORCH_CHECK(modulation.scalar_type() == x.scalar_type(),
              "tinyops.adarmsnorm: modulation must have the same dtype as x");
  TORCH_CHECK(eps >= 0.0, "tinyops.adarmsnorm: eps must be non-negative, got ", eps);

  const int64_t hidden = x.size(-1);
  TORCH_CHECK(hidden > 0, "tinyops.adarmsnorm: normalized dimension must be > 0");
  TORCH_CHECK(modulation.size(-1) == 3 * hidden, "tinyops.adarmsnorm: modulation last dim ",
              modulation.size(-1), " does not match 3 * hidden_size ", 3 * hidden);

  const int64_t rows = x.numel() / hidden;
  const int64_t mod_rows = modulation.numel() / (3 * hidden);
  TORCH_CHECK(mod_rows > 0, "tinyops.adarmsnorm: modulation must have at least one row");
  TORCH_CHECK(rows % mod_rows == 0, "tinyops.adarmsnorm: x rows (", rows,
              ") must be divisible by modulation rows (", mod_rows, ")");

  torch::Tensor out = torch::empty_like(x);
  std::vector<int64_t> gate_sizes(modulation.sizes().begin(), modulation.sizes().end());
  gate_sizes.back() = hidden;
  torch::Tensor gate = torch::empty(gate_sizes, x.options());
  if (rows == 0) {
    gate.zero_();
    return {out, gate};
  }
  const int64_t group = rows / mod_rows;
  const float eps_f = static_cast<float>(eps);

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "adarmsnorm_cuda", [&] {
          LaunchAdaRmsNormCuda<scalar_t>(
              x.data_ptr<scalar_t>(), modulation.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
              gate.data_ptr<scalar_t>(), rows, hidden, group, eps_f, stream);
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return {out, gate};
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "adarmsnorm_cpu", [&] {
    AdaRmsNormCpu<scalar_t>(x.data_ptr<scalar_t>(), modulation.data_ptr<scalar_t>(),
                            out.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(), rows, hidden,
                            group, eps_f);
  });
  return {out, gate};
}

}  // namespace tinyops
