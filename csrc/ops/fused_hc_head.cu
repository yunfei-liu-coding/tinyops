/*!
 * \file tinyops/ops/fused_hc_head.cu
 * \brief Fused mHC head: RMSNorm + Linear + sigmoid gate + weighted stream sum
 * (DeepSeek V4 / Ernie 5.5 ``hc_head``; matches sglang's
 * ``kernels/ops/layernorm/mhc_head.py::fused_hc_head`` and
 * ``deepseek_v4.py::hc_head_torch``).
 *
 * Inputs:
 *   x        : (..., hc, hs)     hc hyper-connection streams (float32/float16/bfloat16)
 *   hc_fn    : (hc, hc * hs)     float32 mixing matrix
 *   hc_scale : (1,)              float32 scale
 *   hc_base  : (hc,)             float32 bias
 *   norm_eps, hc_eps, eps_outside_sqrt
 * Output:
 *   y        : (..., hs)         same dtype as x
 *
 * Math (all fp32):
 *   mean_sq = mean(x^2) over hc * hs
 *   rsqrt   = rsqrt(mean_sq + norm_eps)            (eps_outside_sqrt:
 *             1 / (sqrt(mean_sq) + norm_eps))
 *   pre[c]  = sigmoid((x . hc_fn[c]) * rsqrt * hc_scale + hc_base[c]) + hc_eps
 *   y[..., d] = sum_c pre[c] * x[..., c, d]        (rounded once to x's dtype)
 */
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

__device__ __forceinline__ float SigmoidF(float v) { return 1.0f / (1.0f + expf(-v)); }

inline float SigmoidHost(float v) { return 1.0f / (1.0f + std::exp(-v)); }

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t>
void FusedHcHeadCpu(const scalar_t* x, const float* hc_fn, const float* hc_scale,
                    const float* hc_base, scalar_t* y, int64_t rows, int64_t hc, int64_t hs,
                    float norm_eps, float hc_eps, bool eps_outside_sqrt) {
  const int64_t K = hc * hs;
  const float scale = hc_scale[0];
  std::vector<float> pre(static_cast<size_t>(hc));
  for (int64_t m = 0; m < rows; ++m) {
    const scalar_t* xr = x + m * K;
    double sum_sq = 0.0;
    for (int64_t k = 0; k < K; ++k) {
      const double v = static_cast<double>(xr[k]);
      sum_sq += v * v;
    }
    const float mean_sq = static_cast<float>(sum_sq / static_cast<double>(K));
    const float rsqrt = eps_outside_sqrt
                            ? static_cast<float>(1.0 / (std::sqrt(static_cast<double>(mean_sq)) +
                                                        static_cast<double>(norm_eps)))
                            : static_cast<float>(1.0 / std::sqrt(static_cast<double>(mean_sq) +
                                                                 static_cast<double>(norm_eps)));
    for (int64_t c = 0; c < hc; ++c) {
      const float* fr = hc_fn + c * K;
      double dot = 0.0;
      for (int64_t k = 0; k < K; ++k) {
        dot += static_cast<double>(xr[k]) * static_cast<double>(fr[k]);
      }
      const float mix = static_cast<float>(dot) * rsqrt * scale;
      pre[static_cast<size_t>(c)] = SigmoidHost(mix + hc_base[c]) + hc_eps;
    }
    scalar_t* yr = y + m * hs;
    for (int64_t d = 0; d < hs; ++d) {
      float acc = 0.0f;
      for (int64_t c = 0; c < hc; ++c) {
        acc += pre[static_cast<size_t>(c)] * static_cast<float>(xr[c * hs + d]);
      }
      yr[d] = static_cast<scalar_t>(acc);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: one block per row (grid-stride). Pass 1 computes the sum of squares
// and the hc dot products against hc_fn (both reduced across the block); pass
// 2 forms y[d] = sum_c pre[c] * x[c, d]. 128-bit vectorized when hs is a
// multiple of the vector width and x / y / hc_fn are 16-byte aligned;
// otherwise scalar.
// ---------------------------------------------------------------------------
template <typename scalar_t, int kThreads>
__global__ void FusedHcHeadKernel(const scalar_t* __restrict__ x, const float* __restrict__ hc_fn,
                                  const float* __restrict__ hc_scale,
                                  const float* __restrict__ hc_base, scalar_t* __restrict__ y,
                                  int64_t rows, int64_t hc, int64_t hs, float norm_eps,
                                  float hc_eps, bool eps_outside_sqrt, bool vectorized) {
  using Traits = RowVecTraits<scalar_t>;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  float* s_pre = reinterpret_cast<float*>(smem_raw);
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  const int64_t K = hc * hs;
  const float scale = hc_scale[0];
  const int64_t nvec_k = K / Traits::kElems;
  const int64_t nvec_hs = hs / Traits::kElems;

  for (int64_t m = blockIdx.x; m < rows; m += gridDim.x) {
    const scalar_t* xr = x + m * K;
    scalar_t* yr = y + m * hs;

    // ---- Pass 1a: sum of squares over the flattened K dimension ----
    float sum_sq = 0.0f;
    if (vectorized) {
      const auto* xv = reinterpret_cast<const typename Traits::Raw*>(xr);
      for (int64_t i = tid; i < nvec_k; i += kThreads) {
        float xf[Traits::kElems];
        Traits::Unpack(xv[i], xf);
#pragma unroll
        for (int k = 0; k < Traits::kElems; ++k) {
          sum_sq += xf[k] * xf[k];
        }
      }
    } else {
      for (int64_t i = tid; i < K; i += kThreads) {
        const float v = static_cast<float>(xr[i]);
        sum_sq += v * v;
      }
    }
    const float total_sq = BlockReduceSum<kThreads>(sum_sq, shared);
    const float mean_sq = total_sq / static_cast<float>(K);
    const float rsqrt = eps_outside_sqrt ? 1.0f / (sqrtf(mean_sq) + norm_eps)
                                         : rsqrtf(mean_sq + norm_eps);

    // ---- Pass 1b: per-stream dot products mix[c] = x . hc_fn[c] ----
    for (int64_t c = 0; c < hc; ++c) {
      const float* fr = hc_fn + c * K;
      float dot = 0.0f;
      if (vectorized) {
        const auto* xv = reinterpret_cast<const typename Traits::Raw*>(xr);
        const float4* fv = reinterpret_cast<const float4*>(fr);
        for (int64_t i = tid; i < nvec_k; i += kThreads) {
          float xf[Traits::kElems];
          Traits::Unpack(xv[i], xf);
          if constexpr (Traits::kElems == 4) {
            const float4 f = fv[i];
            dot += xf[0] * f.x + xf[1] * f.y + xf[2] * f.z + xf[3] * f.w;
          } else {
            const float4 f0 = fv[2 * i];
            const float4 f1 = fv[2 * i + 1];
            dot += xf[0] * f0.x + xf[1] * f0.y + xf[2] * f0.z + xf[3] * f0.w;
            dot += xf[4] * f1.x + xf[5] * f1.y + xf[6] * f1.z + xf[7] * f1.w;
          }
        }
      } else {
        for (int64_t i = tid; i < K; i += kThreads) {
          dot += static_cast<float>(xr[i]) * fr[i];
        }
      }
      const float total = BlockReduceSum<kThreads>(dot, shared);
      if (tid == 0) {
        s_pre[c] = SigmoidF(total * rsqrt * scale + hc_base[c]) + hc_eps;
      }
    }
    __syncthreads();

    // ---- Pass 2: y[d] = sum_c pre[c] * x[c, d] ----
    if (vectorized) {
      const auto* xv = reinterpret_cast<const typename Traits::Raw*>(xr);
      auto* yv = reinterpret_cast<typename Traits::Raw*>(yr);
      for (int64_t i = tid; i < nvec_hs; i += kThreads) {
        float acc[Traits::kElems];
#pragma unroll
        for (int k = 0; k < Traits::kElems; ++k) {
          acc[k] = 0.0f;
        }
        for (int64_t c = 0; c < hc; ++c) {
          const float pre = s_pre[c];
          float xf[Traits::kElems];
          Traits::Unpack(xv[c * nvec_hs + i], xf);
#pragma unroll
          for (int k = 0; k < Traits::kElems; ++k) {
            acc[k] += pre * xf[k];
          }
        }
        yv[i] = Traits::Pack(acc);
      }
    } else {
      for (int64_t d = tid; d < hs; d += kThreads) {
        float acc = 0.0f;
        for (int64_t c = 0; c < hc; ++c) {
          acc += s_pre[c] * static_cast<float>(xr[c * hs + d]);
        }
        yr[d] = static_cast<scalar_t>(acc);
      }
    }
    __syncthreads();
  }
}

template <typename scalar_t>
void LaunchFusedHcHeadCuda(const scalar_t* x, const float* hc_fn, const float* hc_scale,
                           const float* hc_base, scalar_t* y, int64_t rows, int64_t hc,
                           int64_t hs, float norm_eps, float hc_eps, bool eps_outside_sqrt,
                           cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    const bool vectorized = (hs % kElems == 0) && IsAligned16(x) && IsAligned16(y) &&
                            IsAligned16(hc_fn);
    const int64_t K = hc * hs;
    const int64_t work = vectorized ? K / kElems : K;
    const size_t smem_bytes = static_cast<size_t>((hc * static_cast<int64_t>(sizeof(float)) + 15) &
                                                  ~int64_t{15});
    const unsigned int blocks = NumBlocks(rows, 1);

    if (work <= 32) {
      FusedHcHeadKernel<scalar_t, 32><<<blocks, 32, smem_bytes, stream>>>(
          x, hc_fn, hc_scale, hc_base, y, rows, hc, hs, norm_eps, hc_eps, eps_outside_sqrt,
          vectorized);
    } else if (work <= 64) {
      FusedHcHeadKernel<scalar_t, 64><<<blocks, 64, smem_bytes, stream>>>(
          x, hc_fn, hc_scale, hc_base, y, rows, hc, hs, norm_eps, hc_eps, eps_outside_sqrt,
          vectorized);
    } else if (work <= 128) {
      FusedHcHeadKernel<scalar_t, 128><<<blocks, 128, smem_bytes, stream>>>(
          x, hc_fn, hc_scale, hc_base, y, rows, hc, hs, norm_eps, hc_eps, eps_outside_sqrt,
          vectorized);
    } else {
      FusedHcHeadKernel<scalar_t, 256><<<blocks, 256, smem_bytes, stream>>>(
          x, hc_fn, hc_scale, hc_base, y, rows, hc, hs, norm_eps, hc_eps, eps_outside_sqrt,
          vectorized);
    }
  }
}

}  // namespace

torch::Tensor FusedHcHead(const torch::Tensor& x, const torch::Tensor& hc_fn,
                          const torch::Tensor& hc_scale, const torch::Tensor& hc_base,
                          double norm_eps, double hc_eps, bool eps_outside_sqrt) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.fused_hc_head: expected a CPU or CUDA tensor for x, got device ",
              x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.fused_hc_head: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.fused_hc_head: x must be contiguous");
  TORCH_CHECK(x.dim() >= 2, "tinyops.fused_hc_head: x must have at least 2 dimensions (..., hc, "
                            "hidden)");
  const auto check_f32 = [&](const torch::Tensor& t, const char* what) {
    TORCH_CHECK(t.is_cpu() || t.is_cuda(), "tinyops.fused_hc_head: ", what,
                " must be a CPU or CUDA tensor, got device ", t.device());
    TORCH_CHECK(t.scalar_type() == at::kFloat, "tinyops.fused_hc_head: ", what,
                " must be float32, got ", t.scalar_type());
    TORCH_CHECK(t.is_contiguous(), "tinyops.fused_hc_head: ", what, " must be contiguous");
    TORCH_CHECK(t.device() == x.device(), "tinyops.fused_hc_head: ", what,
                " must be on the same device as x");
  };
  check_f32(hc_fn, "hc_fn");
  check_f32(hc_scale, "hc_scale");
  check_f32(hc_base, "hc_base");
  TORCH_CHECK(hc_fn.dim() == 2, "tinyops.fused_hc_head: hc_fn must be 2-D");
  TORCH_CHECK(hc_scale.numel() == 1, "tinyops.fused_hc_head: hc_scale must hold exactly 1 value, "
                                     "got ", hc_scale.numel());
  TORCH_CHECK(hc_base.dim() == 1, "tinyops.fused_hc_head: hc_base must be 1-D");
  TORCH_CHECK(norm_eps >= 0.0, "tinyops.fused_hc_head: norm_eps must be non-negative, got ",
              norm_eps);

  const int64_t hc = x.size(-2);
  const int64_t hs = x.size(-1);
  TORCH_CHECK(hc > 0 && hs > 0, "tinyops.fused_hc_head: hc (", hc, ") and hidden (", hs,
              ") must be positive");
  TORCH_CHECK(hc_fn.size(0) == hc && hc_fn.size(1) == hc * hs, "tinyops.fused_hc_head: hc_fn "
              "shape ", hc_fn.sizes(), " must be (hc, hc * hidden) = (", hc, ", ", hc * hs, ")");
  TORCH_CHECK(hc_base.size(0) == hc, "tinyops.fused_hc_head: hc_base size ", hc_base.size(0),
              " must equal hc (", hc, ")");

  std::vector<int64_t> y_shape(x.sizes().begin(), x.sizes().end() - 2);
  y_shape.push_back(hs);
  torch::Tensor y = torch::empty(y_shape, x.options());
  const int64_t rows = x.numel() / (hc * hs);
  if (rows == 0) {
    return y;
  }
  const float norm_eps_f = static_cast<float>(norm_eps);
  const float hc_eps_f = static_cast<float>(hc_eps);

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "fused_hc_head_cuda", [&] {
          LaunchFusedHcHeadCuda<scalar_t>(x.data_ptr<scalar_t>(), hc_fn.data_ptr<float>(),
                                          hc_scale.data_ptr<float>(), hc_base.data_ptr<float>(),
                                          y.data_ptr<scalar_t>(), rows, hc, hs, norm_eps_f,
                                          hc_eps_f, eps_outside_sqrt, stream);
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, x.scalar_type(), "fused_hc_head_cpu", [&] {
        FusedHcHeadCpu<scalar_t>(x.data_ptr<scalar_t>(), hc_fn.data_ptr<float>(),
                                 hc_scale.data_ptr<float>(), hc_base.data_ptr<float>(),
                                 y.data_ptr<scalar_t>(), rows, hc, hs, norm_eps_f, hc_eps_f,
                                 eps_outside_sqrt);
      });
  return y;
}

}  // namespace tinyops
