// Copyright (c) 2026 tinyops contributors.
// SPDX-License-Identifier: MIT
//
// \file tinyops/ops/fused_norm_act.cu
// \brief Fused RMSNorm variants: RMSNorm+SiLU, per-row RMSNorm+sigmoid gate and
// gated residual RMSNorm (flashinfer-compatible semantics).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <cuda_runtime.h>

#include "tinyops/activation.h"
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

// ---------------------------------------------------------------------------
// FusedRmsnormSilu: y = silu(rmsnorm(x, weight, eps))
// ---------------------------------------------------------------------------
template <typename scalar_t>
void FusedRmsnormSiluCpu(const scalar_t* x, const scalar_t* weight, scalar_t* y, int64_t rows,
                         int64_t hidden, float eps) {
  for (int64_t row = 0; row < rows; ++row) {
    const scalar_t* xr = x + row * hidden;
    scalar_t* yr = y + row * hidden;
    double sum_sq = 0.0;
    for (int64_t i = 0; i < hidden; ++i) {
      const double v = static_cast<double>(xr[i]);
      sum_sq += v * v;
    }
    const float inv_rms =
        static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(hidden) + eps));
    for (int64_t i = 0; i < hidden; ++i) {
      const float v = static_cast<float>(xr[i]);
      const float w = static_cast<float>(weight[i]);
      yr[i] = static_cast<scalar_t>(SiluFloat(v * inv_rms * w));
    }
  }
}

template <typename scalar_t, int kThreads>
__global__ void FusedRmsnormSiluKernel(const scalar_t* __restrict__ x,
                                       const scalar_t* __restrict__ weight,
                                       scalar_t* __restrict__ y, int64_t rows, int64_t hidden,
                                       float eps, bool vectorized) {
  using Traits = RowVecTraits<scalar_t>;
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const scalar_t* xr = x + row * hidden;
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
        const float v = static_cast<float>(xr[i]);
        sum_sq += v * v;
      }
    }
    const float total = BlockReduceSum<kThreads>(sum_sq, shared);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    if (vectorized) {
      const int64_t nvec = hidden / Traits::kElems;
      const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(xr);
      const typename Traits::Raw* wv = reinterpret_cast<const typename Traits::Raw*>(weight);
      typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(yr);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float f[Traits::kElems];
        float w[Traits::kElems];
        Traits::Unpack(xv[i], f);
        Traits::Unpack(wv[i], w);
#pragma unroll
        for (int k = 0; k < Traits::kElems; ++k) {
          f[k] = SiluFloat(f[k] * inv_rms * w[k]);
        }
        yv[i] = Traits::Pack(f);
      }
    } else {
      for (int64_t i = tid; i < hidden; i += kThreads) {
        const float v = static_cast<float>(xr[i]);
        const float w = static_cast<float>(weight[i]);
        yr[i] = static_cast<scalar_t>(SiluFloat(v * inv_rms * w));
      }
    }
  }
}

template <typename scalar_t>
void LaunchFusedRmsnormSiluCuda(const scalar_t* x, const scalar_t* weight, scalar_t* y,
                                int64_t rows, int64_t hidden, float eps, cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    const bool vectorized =
        hidden % kElems == 0 && IsAligned16(x) && IsAligned16(weight) && IsAligned16(y);
    const int64_t work = vectorized ? hidden / kElems : hidden;
    constexpr int64_t kMaxBlocks = 65535;
    const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
    if (work <= 32) {
      FusedRmsnormSiluKernel<scalar_t, 32><<<blocks, 32, 0, stream>>>(
          x, weight, y, rows, hidden, eps, vectorized);
    } else if (work <= 64) {
      FusedRmsnormSiluKernel<scalar_t, 64><<<blocks, 64, 0, stream>>>(
          x, weight, y, rows, hidden, eps, vectorized);
    } else if (work <= 128) {
      FusedRmsnormSiluKernel<scalar_t, 128><<<blocks, 128, 0, stream>>>(
          x, weight, y, rows, hidden, eps, vectorized);
    } else {
      FusedRmsnormSiluKernel<scalar_t, 256><<<blocks, 256, 0, stream>>>(
          x, weight, y, rows, hidden, eps, vectorized);
    }
  }
}

// ---------------------------------------------------------------------------
// RmsnormSigmoidGate: y = rmsnorm(x, eps) * sigmoid(gate)
// ---------------------------------------------------------------------------
template <typename scalar_t>
void RmsnormSigmoidGateCpu(const scalar_t* x, const scalar_t* gate, scalar_t* y, int64_t rows,
                           int64_t hidden, float eps) {
  for (int64_t row = 0; row < rows; ++row) {
    const scalar_t* xr = x + row * hidden;
    const scalar_t* gr = gate + row * hidden;
    scalar_t* yr = y + row * hidden;
    double sum_sq = 0.0;
    for (int64_t i = 0; i < hidden; ++i) {
      const double v = static_cast<double>(xr[i]);
      sum_sq += v * v;
    }
    const float inv_rms =
        static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(hidden) + eps));
    for (int64_t i = 0; i < hidden; ++i) {
      const float v = static_cast<float>(xr[i]);
      const float g = static_cast<float>(gr[i]);
      yr[i] = static_cast<scalar_t>(v * inv_rms * SigmoidFloat(g));
    }
  }
}

template <typename scalar_t, int kThreads>
__global__ void RmsnormSigmoidGateKernel(const scalar_t* __restrict__ x,
                                         const scalar_t* __restrict__ gate,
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
        const float v = static_cast<float>(xr[i]);
        sum_sq += v * v;
      }
    }
    const float total = BlockReduceSum<kThreads>(sum_sq, shared);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    if (vectorized) {
      const int64_t nvec = hidden / Traits::kElems;
      const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(xr);
      const typename Traits::Raw* gv = reinterpret_cast<const typename Traits::Raw*>(gr);
      typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(yr);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float f[Traits::kElems];
        float g[Traits::kElems];
        Traits::Unpack(xv[i], f);
        Traits::Unpack(gv[i], g);
#pragma unroll
        for (int k = 0; k < Traits::kElems; ++k) {
          f[k] = f[k] * inv_rms * SigmoidFloat(g[k]);
        }
        yv[i] = Traits::Pack(f);
      }
    } else {
      for (int64_t i = tid; i < hidden; i += kThreads) {
        const float v = static_cast<float>(xr[i]);
        const float g = static_cast<float>(gr[i]);
        yr[i] = static_cast<scalar_t>(v * inv_rms * SigmoidFloat(g));
      }
    }
  }
}

template <typename scalar_t>
void LaunchRmsnormSigmoidGateCuda(const scalar_t* x, const scalar_t* gate, scalar_t* y,
                                  int64_t rows, int64_t hidden, float eps, cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    const bool vectorized =
        hidden % kElems == 0 && IsAligned16(x) && IsAligned16(gate) && IsAligned16(y);
    const int64_t work = vectorized ? hidden / kElems : hidden;
    constexpr int64_t kMaxBlocks = 65535;
    const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
    if (work <= 32) {
      RmsnormSigmoidGateKernel<scalar_t, 32><<<blocks, 32, 0, stream>>>(
          x, gate, y, rows, hidden, eps, vectorized);
    } else if (work <= 64) {
      RmsnormSigmoidGateKernel<scalar_t, 64><<<blocks, 64, 0, stream>>>(
          x, gate, y, rows, hidden, eps, vectorized);
    } else if (work <= 128) {
      RmsnormSigmoidGateKernel<scalar_t, 128><<<blocks, 128, 0, stream>>>(
          x, gate, y, rows, hidden, eps, vectorized);
    } else {
      RmsnormSigmoidGateKernel<scalar_t, 256><<<blocks, 256, 0, stream>>>(
          x, gate, y, rows, hidden, eps, vectorized);
    }
  }
}

// ---------------------------------------------------------------------------
// GatedResidualRmsnorm:
//   v = branch * (weight + gain_center)  (if weight is provided)
//   out = alpha * residual + beta * (v * rsqrt(mean(v^2) + eps))
// ---------------------------------------------------------------------------
template <typename B, typename R>
void GatedResidualRmsnormCpu(const B* branch, const R* residual, const B* weight, bool has_weight,
                             const float* alpha, const float* beta, R* out, int64_t rows,
                             int64_t hidden, float eps, float gain_center) {
  for (int64_t row = 0; row < rows; ++row) {
    const B* br = branch + row * hidden;
    const R* rr = residual + row * hidden;
    R* orow = out + row * hidden;
    double sum_sq = 0.0;
    for (int64_t i = 0; i < hidden; ++i) {
      float v = static_cast<float>(br[i]);
      if (has_weight) {
        v *= static_cast<float>(weight[i]) + gain_center;
      }
      sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const float inv_rms =
        static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(hidden) + eps));
    for (int64_t i = 0; i < hidden; ++i) {
      float v = static_cast<float>(br[i]);
      if (has_weight) {
        v *= static_cast<float>(weight[i]) + gain_center;
      }
      const float r = static_cast<float>(rr[i]);
      const float y = alpha[i] * r + beta[i] * (v * inv_rms);
      orow[i] = static_cast<R>(y);
    }
  }
}

template <typename B, typename R, int kThreads>
__global__ void GatedResidualRmsnormKernel(const B* __restrict__ branch,
                                           const R* __restrict__ residual,
                                           const B* __restrict__ weight, bool has_weight,
                                           const float* __restrict__ alpha,
                                           const float* __restrict__ beta, R* __restrict__ out,
                                           int64_t rows, int64_t hidden, float eps,
                                           float gain_center) {
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const B* br = branch + row * hidden;
    const R* rr = residual + row * hidden;
    R* orow = out + row * hidden;
    float sum_sq = 0.0f;
    for (int64_t i = tid; i < hidden; i += kThreads) {
      float v = static_cast<float>(br[i]);
      if (has_weight) {
        v *= static_cast<float>(weight[i]) + gain_center;
      }
      sum_sq += v * v;
    }
    const float total = BlockReduceSum<kThreads>(sum_sq, shared);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    for (int64_t i = tid; i < hidden; i += kThreads) {
      float v = static_cast<float>(br[i]);
      if (has_weight) {
        v *= static_cast<float>(weight[i]) + gain_center;
      }
      const float r = static_cast<float>(rr[i]);
      const float y = alpha[i] * r + beta[i] * (v * inv_rms);
      orow[i] = static_cast<R>(y);
    }
  }
}

template <typename B, typename R>
void LaunchGatedResidualRmsnormCuda(const B* branch, const R* residual, const B* weight,
                                    bool has_weight, const float* alpha, const float* beta, R* out,
                                    int64_t rows, int64_t hidden, float eps, float gain_center,
                                    cudaStream_t stream) {
  constexpr int64_t kMaxBlocks = 65535;
  const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
  if (hidden <= 32) {
    GatedResidualRmsnormKernel<B, R, 32><<<blocks, 32, 0, stream>>>(
        branch, residual, weight, has_weight, alpha, beta, out, rows, hidden, eps, gain_center);
  } else if (hidden <= 64) {
    GatedResidualRmsnormKernel<B, R, 64><<<blocks, 64, 0, stream>>>(
        branch, residual, weight, has_weight, alpha, beta, out, rows, hidden, eps, gain_center);
  } else if (hidden <= 128) {
    GatedResidualRmsnormKernel<B, R, 128><<<blocks, 128, 0, stream>>>(
        branch, residual, weight, has_weight, alpha, beta, out, rows, hidden, eps, gain_center);
  } else {
    GatedResidualRmsnormKernel<B, R, 256><<<blocks, 256, 0, stream>>>(
        branch, residual, weight, has_weight, alpha, beta, out, rows, hidden, eps, gain_center);
  }
}

void CheckSingleDtype(const torch::Tensor& t, const char* op, const char* name,
                      bool allow_double) {
  const bool ok = t.scalar_type() == at::kFloat || t.scalar_type() == at::kHalf ||
                  t.scalar_type() == at::kBFloat16 ||
                  (allow_double && t.scalar_type() == at::kDouble);
  TORCH_CHECK(ok, op, ": unsupported dtype for ", name, ": ", t.scalar_type(),
              " (expected float32, float16 or bfloat16", allow_double ? " or float64)" : ")");
}

}  // namespace

torch::Tensor FusedRmsnormSilu(const torch::Tensor& x, const torch::Tensor& weight, double eps) {
  const char* op = "tinyops.fused_rmsnorm_silu";
  TORCH_CHECK(x.is_cpu() || x.is_cuda(), op, ": expected a CPU or CUDA tensor, got device ",
              x.device());
  CheckSingleDtype(x, op, "x", true);
  TORCH_CHECK(x.is_contiguous(), op, ": x must be contiguous");
  TORCH_CHECK(x.dim() >= 1, op, ": x must have at least 1 dimension");
  TORCH_CHECK(weight.is_contiguous(), op, ": weight must be contiguous");
  TORCH_CHECK(weight.dim() == 1, op, ": weight must be 1-D");
  TORCH_CHECK(weight.device() == x.device(), op, ": weight must be on the same device as x");
  TORCH_CHECK(weight.scalar_type() == x.scalar_type(), op,
              ": weight must have the same dtype as x");
  TORCH_CHECK(eps >= 0.0, op, ": eps must be non-negative, got ", eps);
  const int64_t hidden = x.size(-1);
  TORCH_CHECK(hidden > 0, op, ": normalized dimension must be > 0");
  TORCH_CHECK(weight.numel() == hidden, op, ": weight size ", weight.numel(),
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
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                    "fused_rmsnorm_silu_cuda", [&] {
                                      LaunchFusedRmsnormSiluCuda<scalar_t>(
                                          x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                          y.data_ptr<scalar_t>(), rows, hidden, eps_f, stream);
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                  "fused_rmsnorm_silu_cpu", [&] {
                                    FusedRmsnormSiluCpu<scalar_t>(
                                        x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                        y.data_ptr<scalar_t>(), rows, hidden, eps_f);
                                  });
  return y;
}

torch::Tensor RmsnormSigmoidGate(const torch::Tensor& x, const torch::Tensor& gate, double eps) {
  const char* op = "tinyops.rmsnorm_sigmoid_gate";
  TORCH_CHECK(x.is_cpu() || x.is_cuda(), op, ": expected a CPU or CUDA tensor, got device ",
              x.device());
  CheckSingleDtype(x, op, "x", true);
  TORCH_CHECK(x.is_contiguous(), op, ": x must be contiguous");
  TORCH_CHECK(x.dim() >= 1, op, ": x must have at least 1 dimension");
  TORCH_CHECK(gate.is_contiguous(), op, ": gate must be contiguous");
  TORCH_CHECK(gate.device() == x.device(), op, ": gate must be on the same device as x");
  TORCH_CHECK(gate.scalar_type() == x.scalar_type(), op,
              ": gate must have the same dtype as x");
  TORCH_CHECK(gate.sizes().equals(x.sizes()), op, ": gate must have the same shape as x, got ",
              gate.sizes(), " and ", x.sizes());
  TORCH_CHECK(eps >= 0.0, op, ": eps must be non-negative, got ", eps);
  const int64_t hidden = x.size(-1);
  TORCH_CHECK(hidden > 0, op, ": normalized dimension must be > 0");

  torch::Tensor y = torch::empty_like(x);
  const int64_t rows = x.numel() / hidden;
  if (rows == 0) {
    return y;
  }
  const float eps_f = static_cast<float>(eps);
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                    "rmsnorm_sigmoid_gate_cuda", [&] {
                                      LaunchRmsnormSigmoidGateCuda<scalar_t>(
                                          x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(),
                                          y.data_ptr<scalar_t>(), rows, hidden, eps_f, stream);
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                  "rmsnorm_sigmoid_gate_cpu", [&] {
                                    RmsnormSigmoidGateCpu<scalar_t>(
                                        x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(),
                                        y.data_ptr<scalar_t>(), rows, hidden, eps_f);
                                  });
  return y;
}

torch::Tensor GatedResidualRmsnorm(const torch::Tensor& branch, const torch::Tensor& residual,
                                   const std::optional<torch::Tensor>& weight,
                                   const torch::Tensor& alpha, const torch::Tensor& beta,
                                   double eps, double gain_center) {
  const char* op = "tinyops.gated_residual_rmsnorm";
  TORCH_CHECK(branch.is_cpu() || branch.is_cuda(), op,
              ": expected a CPU or CUDA tensor, got device ", branch.device());
  CheckSingleDtype(branch, op, "branch", false);
  CheckSingleDtype(residual, op, "residual", false);
  TORCH_CHECK(branch.is_contiguous(), op, ": branch must be contiguous");
  TORCH_CHECK(residual.is_contiguous(), op, ": residual must be contiguous");
  TORCH_CHECK(branch.dim() >= 1, op, ": branch must have at least 1 dimension");
  TORCH_CHECK(residual.sizes().equals(branch.sizes()), op,
              ": residual must have the same shape as branch, got ", residual.sizes(), " and ",
              branch.sizes());
  TORCH_CHECK(residual.device() == branch.device(), op,
              ": residual must be on the same device as branch");
  const int64_t hidden = branch.size(-1);
  TORCH_CHECK(hidden > 0, op, ": hidden dimension must be > 0");
  TORCH_CHECK(alpha.is_contiguous() && beta.is_contiguous(), op,
              ": alpha and beta must be contiguous");
  TORCH_CHECK(alpha.dim() == 1 && alpha.numel() == hidden, op,
              ": alpha must have shape (", hidden, ",), got ", alpha.sizes());
  TORCH_CHECK(beta.dim() == 1 && beta.numel() == hidden, op,
              ": beta must have shape (", hidden, ",), got ", beta.sizes());
  TORCH_CHECK(alpha.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat, op,
              ": alpha and beta must be float32");
  TORCH_CHECK(alpha.device() == branch.device() && beta.device() == branch.device(), op,
              ": alpha and beta must be on the same device as branch");
  TORCH_CHECK(eps >= 0.0, op, ": eps must be non-negative, got ", eps);

  bool has_weight = weight.has_value() && weight->defined();
  if (has_weight) {
    const auto& w = *weight;
    TORCH_CHECK(w.is_contiguous(), op, ": weight must be contiguous");
    TORCH_CHECK(w.dim() == 1 && w.numel() == hidden, op, ": weight must have shape (", hidden,
                ",), got ", w.sizes());
    TORCH_CHECK(w.device() == branch.device(), op,
                ": weight must be on the same device as branch");
    TORCH_CHECK(w.scalar_type() == branch.scalar_type(), op,
                ": weight must have the same dtype as branch");
  }

  torch::Tensor out = torch::empty_like(residual);
  const int64_t rows = branch.numel() / hidden;
  if (rows == 0) {
    return out;
  }
  const float eps_f = static_cast<float>(eps);
  const float gain_f = static_cast<float>(gain_center);
  const float* alpha_ptr = alpha.data_ptr<float>();
  const float* beta_ptr = beta.data_ptr<float>();

  if (branch.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(branch.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, branch.scalar_type(), "gated_residual_rmsnorm_branch_cuda", [&] {
          using B = scalar_t;
          AT_DISPATCH_FLOATING_TYPES_AND2(
              at::kHalf, at::kBFloat16, residual.scalar_type(),
              "gated_residual_rmsnorm_residual_cuda", [&] {
                using R = scalar_t;
                const B* wptr = has_weight ? weight->data_ptr<B>() : nullptr;
                LaunchGatedResidualRmsnormCuda<B, R>(
                    branch.data_ptr<B>(), residual.data_ptr<R>(), wptr, has_weight, alpha_ptr,
                    beta_ptr, out.data_ptr<R>(), rows, hidden, eps_f, gain_f, stream);
              });
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, branch.scalar_type(), "gated_residual_rmsnorm_branch_cpu", [&] {
        using B = scalar_t;
        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::kHalf, at::kBFloat16, residual.scalar_type(),
            "gated_residual_rmsnorm_residual_cpu", [&] {
              using R = scalar_t;
              const B* wptr = has_weight ? weight->data_ptr<B>() : nullptr;
              GatedResidualRmsnormCpu<B, R>(
                  branch.data_ptr<B>(), residual.data_ptr<R>(), wptr, has_weight, alpha_ptr,
                  beta_ptr, out.data_ptr<R>(), rows, hidden, eps_f, gain_f);
            });
      });
  return out;
}

}  // namespace tinyops
