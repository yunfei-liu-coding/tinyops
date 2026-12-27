// Copyright (c) 2026 tinyops contributors.
// SPDX-License-Identifier: MIT
//
// \file tinyops/ops/fused_norm.cu
// \brief Fused residual-add RMSNorm and fused QK RMSNorm + RoPE.
//
// * ``fused_add_rmsnorm(x, residual, weight, eps)``:
//     s           = float(x) + float(residual)
//     residual'   = cast_T(s)
//     normed      = cast_T(s * rsqrt(mean(s^2) + eps) * float(weight))
//   matching sglang's fused_add_rmsnorm (residual is rounded to T, while the
//   norm uses the unrounded fp32 sum).
//
// * ``fused_qk_norm_rope(q, k, q_weight, k_weight, cos_sin_cache, positions,
//                        eps, is_neox_style, rotary_dim)``:
//     n = cast_T(x * rsqrt(mean(x^2) + eps) * weight)   (RMSNorm, no 1+w)
//     out = RoPE(n, cos_sin_cache[positions])           (NeoX / GPT-J)
//   matching sglang's fused_qk_norm_rope_cpu: the RMSNorm output is rounded to
//   the input dtype before RoPE, cos/sin are fp32, and the rotated outputs are
//   rounded back to the input dtype.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

template <typename T>
__host__ __device__ __forceinline__ float RoundNorm(float v) {
  return static_cast<float>(static_cast<T>(v));
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t>
void FusedAddRmsnormCpu(const scalar_t* x, const scalar_t* residual, const scalar_t* weight,
                        scalar_t* normed, scalar_t* res_out, int64_t rows, int64_t D, float eps) {
  std::vector<float> s(static_cast<size_t>(D));
  for (int64_t r = 0; r < rows; ++r) {
    const scalar_t* xr = x + r * D;
    const scalar_t* rr = residual + r * D;
    scalar_t* ro = res_out + r * D;
    scalar_t* nr = normed + r * D;
    float sum = 0.0f;
    for (int64_t d = 0; d < D; ++d) {
      const float v = static_cast<float>(xr[d]) + static_cast<float>(rr[d]);
      s[static_cast<size_t>(d)] = v;
      ro[d] = static_cast<scalar_t>(v);
      sum += v * v;
    }
    const float inv = 1.0f / std::sqrt(sum / static_cast<float>(D) + eps);
    for (int64_t d = 0; d < D; ++d) {
      nr[d] = static_cast<scalar_t>(s[static_cast<size_t>(d)] * inv * static_cast<float>(weight[d]));
    }
  }
}

template <typename scalar_t>
void FusedQkNormRopeCpu(const scalar_t* q, const scalar_t* k, const scalar_t* q_weight,
                        const scalar_t* k_weight, const float* cos_sin_cache, const void* positions,
                        bool pos64, scalar_t* q_out, scalar_t* k_out, int64_t num_tokens,
                        int64_t Hq, int64_t Hk, int64_t D, int64_t R, float eps, bool neox) {
  const int64_t half = R / 2;
  for (int64_t t = 0; t < num_tokens; ++t) {
    const int64_t pos = pos64 ? reinterpret_cast<const int64_t*>(positions)[t]
                              : static_cast<int64_t>(reinterpret_cast<const int32_t*>(positions)[t]);
    const float* crow = cos_sin_cache + pos * R;
    for (int64_t h = 0; h < Hq + Hk; ++h) {
      const bool is_q = h < Hq;
      const int64_t local = is_q ? h : h - Hq;
      const int64_t heads = is_q ? Hq : Hk;
      const scalar_t* x = (is_q ? q : k) + (t * heads + local) * D;
      scalar_t* out = (is_q ? q_out : k_out) + (t * heads + local) * D;
      const scalar_t* w = is_q ? q_weight : k_weight;
      float sum = 0.0f;
      for (int64_t d = 0; d < D; ++d) {
        const float v = static_cast<float>(x[d]);
        sum += v * v;
      }
      const float inv = 1.0f / std::sqrt(sum / static_cast<float>(D) + eps);
      for (int64_t p = 0; p < half; ++p) {
        const int64_t i1 = neox ? p : 2 * p;
        const int64_t i2 = neox ? p + half : 2 * p + 1;
        const float n1 = RoundNorm<scalar_t>(static_cast<float>(x[i1]) * inv * static_cast<float>(w[i1]));
        const float n2 = RoundNorm<scalar_t>(static_cast<float>(x[i2]) * inv * static_cast<float>(w[i2]));
        const float c = crow[p];
        const float s = crow[half + p];
        out[i1] = static_cast<scalar_t>(n1 * c - n2 * s);
        out[i2] = static_cast<scalar_t>(n2 * c + n1 * s);
      }
      for (int64_t d = R; d < D; ++d) {
        out[d] = static_cast<scalar_t>(
            RoundNorm<scalar_t>(static_cast<float>(x[d]) * inv * static_cast<float>(w[d])));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA
// ---------------------------------------------------------------------------
constexpr int kNormThreads = 256;
constexpr int kNormWarps = kNormThreads / 32;

__device__ __forceinline__ float WarpSumAll(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float BlockSumAll(float v, float* warp_sums) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  v = WarpSumAll(v);
  if (lane == 0) {
    warp_sums[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
  if (threadIdx.x == 0) {
#pragma unroll
    for (int w = 0; w < kNormWarps; ++w) {
      total += warp_sums[w];
    }
    warp_sums[0] = total;
  }
  __syncthreads();
  return warp_sums[0];
}

template <typename T>
__global__ void FusedAddRmsnormKernel(const T* __restrict__ x, const T* __restrict__ residual,
                                      const T* __restrict__ weight, T* __restrict__ normed,
                                      T* __restrict__ res_out, int64_t rows, int64_t D,
                                      float eps) {
  __shared__ float warp_sums[kNormWarps];
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const T* xr = x + row * D;
  const T* rr = residual + row * D;
  T* ro = res_out + row * D;
  T* nr = normed + row * D;
  float sum = 0.0f;
  for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = static_cast<float>(xr[d]) + static_cast<float>(rr[d]);
    ro[d] = static_cast<T>(v);
    sum += v * v;
  }
  sum = BlockSumAll(sum, warp_sums);
  const float inv = rsqrtf(sum / static_cast<float>(D) + eps);
  for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = static_cast<float>(xr[d]) + static_cast<float>(rr[d]);
    nr[d] = static_cast<T>(v * inv * static_cast<float>(weight[d]));
  }
}

template <typename T>
__global__ void FusedQkNormRopeKernel(const T* __restrict__ q, const T* __restrict__ k,
                                      const T* __restrict__ q_weight,
                                      const T* __restrict__ k_weight,
                                      const float* __restrict__ cos_sin_cache,
                                      const void* __restrict__ positions, bool pos64,
                                      T* __restrict__ q_out, T* __restrict__ k_out,
                                      int64_t num_tokens, int64_t Hq, int64_t Hk, int64_t D,
                                      int64_t R, float eps, bool neox) {
  __shared__ float warp_sums[kNormWarps];
  const int64_t t = blockIdx.x;
  const int64_t h = blockIdx.y;
  if (t >= num_tokens || h >= Hq + Hk) {
    return;
  }
  const bool is_q = h < Hq;
  const int64_t local = is_q ? h : h - Hq;
  const int64_t heads = is_q ? Hq : Hk;
  const int64_t base = (t * heads + local) * D;
  const T* x = (is_q ? q : k) + base;
  T* out = (is_q ? q_out : k_out) + base;
  const T* w = is_q ? q_weight : k_weight;

  float sum = 0.0f;
  for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = static_cast<float>(x[d]);
    sum += v * v;
  }
  sum = BlockSumAll(sum, warp_sums);
  const float inv = rsqrtf(sum / static_cast<float>(D) + eps);

  const int64_t pos = pos64 ? reinterpret_cast<const int64_t*>(positions)[t]
                            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(positions)[t]);
  const float* crow = cos_sin_cache + pos * R;
  const int64_t half = R / 2;
  for (int64_t p = threadIdx.x; p < half; p += blockDim.x) {
    const int64_t i1 = neox ? p : 2 * p;
    const int64_t i2 = neox ? p + half : 2 * p + 1;
    const float n1 = RoundNorm<T>(static_cast<float>(x[i1]) * inv * static_cast<float>(w[i1]));
    const float n2 = RoundNorm<T>(static_cast<float>(x[i2]) * inv * static_cast<float>(w[i2]));
    const float c = crow[p];
    const float s = crow[half + p];
    out[i1] = static_cast<T>(n1 * c - n2 * s);
    out[i2] = static_cast<T>(n2 * c + n1 * s);
  }
  for (int64_t d = R + threadIdx.x; d < D; d += blockDim.x) {
    out[d] = static_cast<T>(
        RoundNorm<T>(static_cast<float>(x[d]) * inv * static_cast<float>(w[d])));
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> FusedAddRmsnorm(const torch::Tensor& x,
                                                         const torch::Tensor& residual,
                                                         const torch::Tensor& weight,
                                                         double eps) {
  TORCH_CHECK(x.is_cuda() || x.is_cpu(), "tinyops.fused_add_rmsnorm: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kDouble,
              "tinyops.fused_add_rmsnorm: unsupported dtype ", x.scalar_type());
  TORCH_CHECK(x.is_contiguous(), "tinyops.fused_add_rmsnorm: x must be contiguous");
  TORCH_CHECK(residual.is_contiguous(), "tinyops.fused_add_rmsnorm: residual must be contiguous");
  TORCH_CHECK(x.dim() >= 1, "tinyops.fused_add_rmsnorm: x must have at least 1 dim");
  TORCH_CHECK(residual.sizes() == x.sizes(), "tinyops.fused_add_rmsnorm: residual shape ",
              residual.sizes(), " does not match x shape ", x.sizes());
  TORCH_CHECK(residual.scalar_type() == x.scalar_type(),
              "tinyops.fused_add_rmsnorm: residual dtype must match x dtype");
  TORCH_CHECK(residual.device() == x.device(),
              "tinyops.fused_add_rmsnorm: residual must be on the same device as x");
  const int64_t D = x.size(-1);
  TORCH_CHECK(D > 0, "tinyops.fused_add_rmsnorm: hidden size must be positive");
  TORCH_CHECK(weight.is_contiguous(), "tinyops.fused_add_rmsnorm: weight must be contiguous");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == D,
              "tinyops.fused_add_rmsnorm: weight must have shape (", D, ",), got ", weight.sizes());
  TORCH_CHECK(weight.scalar_type() == x.scalar_type(),
              "tinyops.fused_add_rmsnorm: weight dtype must match x dtype");
  TORCH_CHECK(weight.device() == x.device(),
              "tinyops.fused_add_rmsnorm: weight must be on the same device as x");
  TORCH_CHECK(eps >= 0.0, "tinyops.fused_add_rmsnorm: eps must be non-negative, got ", eps);

  auto normed = torch::empty_like(x);
  auto res_out = torch::empty_like(x);
  const int64_t rows = x.numel() / D;
  if (rows == 0) {
    return {normed, res_out};
  }
  const float feps = static_cast<float>(eps);
  if (x.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "fused_add_rmsnorm_cpu", [&] {
          FusedAddRmsnormCpu<scalar_t>(x.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
                                       weight.data_ptr<scalar_t>(), normed.data_ptr<scalar_t>(),
                                       res_out.data_ptr<scalar_t>(), rows, D, feps);
        });
  } else {
    c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "fused_add_rmsnorm_cuda", [&] {
          FusedAddRmsnormKernel<scalar_t><<<static_cast<unsigned int>(rows), kNormThreads, 0, stream>>>(
              x.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
              normed.data_ptr<scalar_t>(), res_out.data_ptr<scalar_t>(), rows, D, feps);
          TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
        });
  }
  return {normed, res_out};
}

std::tuple<torch::Tensor, torch::Tensor> FusedQkNormRope(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& q_weight,
    const torch::Tensor& k_weight, const torch::Tensor& cos_sin_cache,
    const torch::Tensor& positions, double eps, bool is_neox_style, int64_t rotary_dim) {
  TORCH_CHECK(q.is_cuda() || q.is_cpu(), "tinyops.fused_qk_norm_rope: expected a CPU or CUDA tensor, got device ", q.device());
  TORCH_CHECK(q.scalar_type() == at::kFloat || q.scalar_type() == at::kHalf ||
                  q.scalar_type() == at::kBFloat16 || q.scalar_type() == at::kDouble,
              "tinyops.fused_qk_norm_rope: unsupported dtype ", q.scalar_type());
  TORCH_CHECK(q.is_contiguous(), "tinyops.fused_qk_norm_rope: q must be contiguous");
  TORCH_CHECK(k.is_contiguous(), "tinyops.fused_qk_norm_rope: k must be contiguous");
  TORCH_CHECK(q.dim() == 3, "tinyops.fused_qk_norm_rope: q must be 3-D (T, Hq, D), got ", q.sizes());
  TORCH_CHECK(k.dim() == 3, "tinyops.fused_qk_norm_rope: k must be 3-D (T, Hk, D), got ", k.sizes());
  TORCH_CHECK(k.scalar_type() == q.scalar_type(),
              "tinyops.fused_qk_norm_rope: k dtype must match q dtype");
  TORCH_CHECK(k.device() == q.device(),
              "tinyops.fused_qk_norm_rope: k must be on the same device as q");
  const int64_t T = q.size(0);
  const int64_t Hq = q.size(1);
  const int64_t Hk = k.size(1);
  const int64_t D = q.size(2);
  TORCH_CHECK(k.size(0) == T, "tinyops.fused_qk_norm_rope: k tokens (", k.size(0),
              ") must match q tokens (", T, ")");
  TORCH_CHECK(k.size(2) == D, "tinyops.fused_qk_norm_rope: k head_dim (", k.size(2),
              ") must match q head_dim (", D, ")");
  TORCH_CHECK(D > 0, "tinyops.fused_qk_norm_rope: head_dim must be positive");
  TORCH_CHECK(q_weight.is_contiguous() && k_weight.is_contiguous(),
              "tinyops.fused_qk_norm_rope: q_weight and k_weight must be contiguous");
  TORCH_CHECK(q_weight.dim() == 1 && q_weight.size(0) == D,
              "tinyops.fused_qk_norm_rope: q_weight must have shape (", D, ",), got ", q_weight.sizes());
  TORCH_CHECK(k_weight.dim() == 1 && k_weight.size(0) == D,
              "tinyops.fused_qk_norm_rope: k_weight must have shape (", D, ",), got ", k_weight.sizes());
  TORCH_CHECK(q_weight.scalar_type() == q.scalar_type() && k_weight.scalar_type() == q.scalar_type(),
              "tinyops.fused_qk_norm_rope: q_weight and k_weight must have q's dtype");
  TORCH_CHECK(q_weight.device() == q.device() && k_weight.device() == q.device(),
              "tinyops.fused_qk_norm_rope: q_weight and k_weight must be on q's device");
  TORCH_CHECK(cos_sin_cache.is_contiguous(), "tinyops.fused_qk_norm_rope: cos_sin_cache must be contiguous");
  TORCH_CHECK(cos_sin_cache.scalar_type() == at::kFloat,
              "tinyops.fused_qk_norm_rope: cos_sin_cache must be float32");
  TORCH_CHECK(cos_sin_cache.dim() == 2,
              "tinyops.fused_qk_norm_rope: cos_sin_cache must be 2-D (cap, rotary_dim), got ",
              cos_sin_cache.sizes());
  TORCH_CHECK(rotary_dim > 0 && rotary_dim <= D,
              "tinyops.fused_qk_norm_rope: rotary_dim must be in (0, head_dim], got ", rotary_dim);
  TORCH_CHECK(rotary_dim % 2 == 0,
              "tinyops.fused_qk_norm_rope: rotary_dim must be even, got ", rotary_dim);
  TORCH_CHECK(cos_sin_cache.size(1) == rotary_dim,
              "tinyops.fused_qk_norm_rope: cos_sin_cache.size(1) (", cos_sin_cache.size(1),
              ") must equal rotary_dim (", rotary_dim, ")");
  TORCH_CHECK(cos_sin_cache.device() == q.device(),
              "tinyops.fused_qk_norm_rope: cos_sin_cache must be on q's device");
  TORCH_CHECK(positions.is_contiguous(), "tinyops.fused_qk_norm_rope: positions must be contiguous");
  TORCH_CHECK(positions.dim() == 1 && positions.size(0) == T,
              "tinyops.fused_qk_norm_rope: positions must have shape (", T, ",), got ", positions.sizes());
  TORCH_CHECK(positions.scalar_type() == at::kLong || positions.scalar_type() == at::kInt,
              "tinyops.fused_qk_norm_rope: positions must be int32 or int64, got ", positions.scalar_type());
  TORCH_CHECK(positions.device() == q.device(),
              "tinyops.fused_qk_norm_rope: positions must be on q's device");
  TORCH_CHECK(eps >= 0.0, "tinyops.fused_qk_norm_rope: eps must be non-negative, got ", eps);

  auto q_out = torch::empty_like(q);
  auto k_out = torch::empty_like(k);
  if (T == 0 || (Hq + Hk) == 0) {
    return {q_out, k_out};
  }
  const float feps = static_cast<float>(eps);
  const bool pos64 = positions.scalar_type() == at::kLong;
  if (q.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, q.scalar_type(), "fused_qk_norm_rope_cpu", [&] {
          FusedQkNormRopeCpu<scalar_t>(
              q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), q_weight.data_ptr<scalar_t>(),
              k_weight.data_ptr<scalar_t>(), cos_sin_cache.data_ptr<float>(), positions.data_ptr(),
              pos64, q_out.data_ptr<scalar_t>(), k_out.data_ptr<scalar_t>(), T, Hq, Hk, D,
              rotary_dim, feps, is_neox_style);
        });
  } else {
    c10::cuda::CUDAGuard guard(q.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>(Hq + Hk));
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, q.scalar_type(), "fused_qk_norm_rope_cuda", [&] {
          FusedQkNormRopeKernel<scalar_t><<<grid, kNormThreads, 0, stream>>>(
              q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), q_weight.data_ptr<scalar_t>(),
              k_weight.data_ptr<scalar_t>(), cos_sin_cache.data_ptr<float>(), positions.data_ptr(),
              pos64, q_out.data_ptr<scalar_t>(), k_out.data_ptr<scalar_t>(), T, Hq, Hk, D,
              rotary_dim, feps, is_neox_style);
          TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
        });
  }
  return {q_out, k_out};
}

}  // namespace tinyops
