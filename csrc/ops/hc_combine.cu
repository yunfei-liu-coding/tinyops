/*!
 * \file tinyops/ops/hc_combine.cu
 * \brief Qwen4 mHC gated-residual combine and its fusion with the next
 * sublayer's per-branch GemmaRMSNorm.
 *
 * Inputs:
 *   block_output    : (..., hs)            sublayer output (e.g. attention / FFN)
 *   residual        : (..., hc * hs)       hc hyper-connection streams
 *   normed_residual : (..., hc * hs)       normalized streams feeding the gate
 *   inject_weight   : (hc, hc * hs)        block_inject_weight (nn.Linear weight)
 * Outputs:
 *   hc_combine      : out (..., hc * hs)
 *   hc_combine_norm : (combined, normalized), both (..., hc * hs)
 *
 * Math (matches sglang's ``_combine_compute`` / ``hc_combine``):
 *   g[..., c] = 2 * sigmoid(normed_residual @ inject_weight[c]^T / hc)   # fp32
 *   out[..., c*hs + i] = residual[..., c*hs + i] + g[..., c] * block_output[..., i]
 * rounded once to residual's dtype. ``hc_combine_norm`` additionally applies
 * GroupedGemmaRMSNorm(group_size = hs) to the rounded combined residual per
 * branch: normalized = combined * rsqrt(mean(combined^2) + eps) * (1 + weight).
 */
#include <cmath>
#include <cstdint>
#include <tuple>
#include <type_traits>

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
template <typename scalar_t, bool kFusedNorm>
void HcCombineCpu(const scalar_t* block, const scalar_t* residual, const scalar_t* normed,
                  const scalar_t* inject, const scalar_t* norm_weight, scalar_t* out,
                  scalar_t* normalized, int64_t rows, int64_t hc, int64_t hs, float eps) {
  const int64_t K = hc * hs;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  for (int64_t m = 0; m < rows; ++m) {
    const scalar_t* n = normed + m * K;
    const scalar_t* r = residual + m * K;
    const scalar_t* b = block + m * hs;
    scalar_t* o = out + m * K;
    for (int64_t c = 0; c < hc; ++c) {
      const scalar_t* w = inject + c * K;
      double dot = 0.0;
      for (int64_t k = 0; k < K; ++k) {
        dot += static_cast<double>(n[k]) * static_cast<double>(w[k]);
      }
      const float gate = 2.0f * SigmoidHost(static_cast<float>(dot) * inv_hc);
      const scalar_t* rc = r + c * hs;
      scalar_t* oc = o + c * hs;
      for (int64_t i = 0; i < hs; ++i) {
        oc[i] = static_cast<scalar_t>(static_cast<float>(rc[i]) +
                                      gate * static_cast<float>(b[i]));
      }
      if constexpr (kFusedNorm) {
        const scalar_t* nw = norm_weight + c * hs;
        scalar_t* nc = normalized + m * K + c * hs;
        double sum_sq = 0.0;
        for (int64_t i = 0; i < hs; ++i) {
          const double v = static_cast<double>(oc[i]);
          sum_sq += v * v;
        }
        const float inv_rms =
            static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(hs) + eps));
        for (int64_t i = 0; i < hs; ++i) {
          const float v = static_cast<float>(oc[i]);
          const float wf = 1.0f + static_cast<float>(nw[i]);
          nc[i] = static_cast<scalar_t>(v * inv_rms * wf);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: one block per row (grid-stride over rows). Phase 1 reduces the hc
// gate dot products over K = hc * hs, phase 2 writes the combined residual
// (and, for hc_combine_norm, accumulates the per-branch sum of squares of the
// rounded values), phase 3 normalizes each branch. 128-bit vectorized when
// hs is a multiple of the vector width and every pointer is 16-byte aligned;
// otherwise scalar. Dynamic shared memory holds the gates, the per-branch
// inverse RMS values, and (when it fits) a cache of the rounded combined row
// so phase 3 does not re-read global memory.
// ---------------------------------------------------------------------------
template <typename scalar_t, int kThreads, bool kFusedNorm>
__global__ void HcCombineKernel(const scalar_t* __restrict__ block,
                                const scalar_t* __restrict__ residual,
                                const scalar_t* __restrict__ normed,
                                const scalar_t* __restrict__ inject,
                                const scalar_t* __restrict__ norm_weight, scalar_t* __restrict__ out,
                                scalar_t* __restrict__ normalized, int64_t rows, int64_t hc,
                                int64_t hs, float inv_hc, float eps, bool vectorized,
                                bool use_cache) {
  using Traits = RowVecTraits<scalar_t>;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  float* s_gate = reinterpret_cast<float*>(smem_raw);
  float* s_inv = s_gate + hc;
  const int64_t cache_offset = (2 * hc * static_cast<int64_t>(sizeof(float)) + 15) & ~int64_t{15};
  scalar_t* s_cache = reinterpret_cast<scalar_t*>(smem_raw + cache_offset);
  __shared__ float shared[kThreads / 32];
  const int tid = threadIdx.x;
  const int64_t K = hc * hs;

  for (int64_t m = blockIdx.x; m < rows; m += gridDim.x) {
    const scalar_t* n = normed + m * K;
    const scalar_t* r = residual + m * K;
    const scalar_t* b = block + m * hs;
    scalar_t* o = out + m * K;

    // ---- Phase 1: gates g[c] = 2 * sigmoid(dot(normed, inject[c]) / hc) ----
    for (int64_t c = 0; c < hc; ++c) {
      const scalar_t* w = inject + c * K;
      float dot = 0.0f;
      if (vectorized) {
        const int64_t nvec = K / Traits::kElems;
        const auto* nv = reinterpret_cast<const typename Traits::Raw*>(n);
        const auto* wv = reinterpret_cast<const typename Traits::Raw*>(w);
        for (int64_t i = tid; i < nvec; i += kThreads) {
          float nf[Traits::kElems];
          float wf[Traits::kElems];
          Traits::Unpack(nv[i], nf);
          Traits::Unpack(wv[i], wf);
#pragma unroll
          for (int k = 0; k < Traits::kElems; ++k) {
            dot += nf[k] * wf[k];
          }
        }
      } else {
        for (int64_t i = tid; i < K; i += kThreads) {
          dot += static_cast<float>(n[i]) * static_cast<float>(w[i]);
        }
      }
      const float total = BlockReduceSum<kThreads>(dot, shared);
      if (tid == 0) {
        s_gate[c] = 2.0f * SigmoidF(total * inv_hc);
      }
    }
    __syncthreads();

    // ---- Phase 2: out = residual + gate * block ----
    if (vectorized) {
      const int64_t nvec = hs / Traits::kElems;
      const auto* bv = reinterpret_cast<const typename Traits::Raw*>(b);
      for (int64_t c = 0; c < hc; ++c) {
        const float g = s_gate[c];
        const auto* rv = reinterpret_cast<const typename Traits::Raw*>(r + c * hs);
        auto* ov = reinterpret_cast<typename Traits::Raw*>(o + c * hs);
        float sum_sq = 0.0f;
        for (int64_t i = tid; i < nvec; i += kThreads) {
          float bf[Traits::kElems];
          float rf[Traits::kElems];
          float of[Traits::kElems];
          Traits::Unpack(bv[i], bf);
          Traits::Unpack(rv[i], rf);
#pragma unroll
          for (int k = 0; k < Traits::kElems; ++k) {
            of[k] = rf[k] + g * bf[k];
          }
          const typename Traits::Raw packed = Traits::Pack(of);
          ov[i] = packed;
          if constexpr (kFusedNorm) {
            if (use_cache) {
              reinterpret_cast<typename Traits::Raw*>(s_cache + c * hs)[i] = packed;
            }
            float qf[Traits::kElems];
            Traits::Unpack(packed, qf);
#pragma unroll
            for (int k = 0; k < Traits::kElems; ++k) {
              sum_sq += qf[k] * qf[k];
            }
          }
        }
        if constexpr (kFusedNorm) {
          const float total = BlockReduceSum<kThreads>(sum_sq, shared);
          if (tid == 0) {
            s_inv[c] = rsqrtf(total / static_cast<float>(hs) + eps);
          }
        }
      }
    } else {
      for (int64_t c = 0; c < hc; ++c) {
        const float g = s_gate[c];
        const scalar_t* rc = r + c * hs;
        scalar_t* oc = o + c * hs;
        float sum_sq = 0.0f;
        for (int64_t i = tid; i < hs; i += kThreads) {
          const scalar_t q = static_cast<scalar_t>(static_cast<float>(rc[i]) +
                                                   g * static_cast<float>(b[i]));
          oc[i] = q;
          if constexpr (kFusedNorm) {
            if (use_cache) {
              s_cache[c * hs + i] = q;
            }
            const float qf = static_cast<float>(q);
            sum_sq += qf * qf;
          }
        }
        if constexpr (kFusedNorm) {
          const float total = BlockReduceSum<kThreads>(sum_sq, shared);
          if (tid == 0) {
            s_inv[c] = rsqrtf(total / static_cast<float>(hs) + eps);
          }
        }
      }
    }

    // ---- Phase 3: per-branch GemmaRMSNorm of the rounded combined residual ----
    if constexpr (kFusedNorm) {
      __syncthreads();
      if (vectorized) {
        const int64_t nvec = hs / Traits::kElems;
        for (int64_t c = 0; c < hc; ++c) {
          const float inv_rms = s_inv[c];
          const auto* wv = reinterpret_cast<const typename Traits::Raw*>(norm_weight + c * hs);
          const auto* ov = reinterpret_cast<const typename Traits::Raw*>(o + c * hs);
          const auto* cv = reinterpret_cast<const typename Traits::Raw*>(s_cache + c * hs);
          auto* nv = reinterpret_cast<typename Traits::Raw*>(normalized + m * K + c * hs);
          for (int64_t i = tid; i < nvec; i += kThreads) {
            float vf[Traits::kElems];
            float wf[Traits::kElems];
            Traits::Unpack(use_cache ? cv[i] : ov[i], vf);
            Traits::Unpack(wv[i], wf);
#pragma unroll
            for (int k = 0; k < Traits::kElems; ++k) {
              vf[k] = vf[k] * inv_rms * (1.0f + wf[k]);
            }
            nv[i] = Traits::Pack(vf);
          }
        }
      } else {
        const scalar_t* src = use_cache ? s_cache : o;
        for (int64_t idx = tid; idx < K; idx += kThreads) {
          const int64_t c = idx / hs;
          const float v = static_cast<float>(src[idx]);
          const float w = 1.0f + static_cast<float>(norm_weight[idx]);
          normalized[m * K + idx] = static_cast<scalar_t>(v * s_inv[c] * w);
        }
      }
    }
    __syncthreads();
  }
}

template <typename scalar_t, bool kFusedNorm>
void LaunchHcCombineCuda(const scalar_t* block, const scalar_t* residual, const scalar_t* normed,
                         const scalar_t* inject, const scalar_t* norm_weight, scalar_t* out,
                         scalar_t* normalized, int64_t rows, int64_t hc, int64_t hs, float eps,
                         cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    bool vectorized = (hs % kElems == 0) && IsAligned16(block) && IsAligned16(residual) &&
                      IsAligned16(normed) && IsAligned16(inject) && IsAligned16(out);
    if constexpr (kFusedNorm) {
      vectorized = vectorized && IsAligned16(norm_weight) && IsAligned16(normalized);
    }
    const int64_t K = hc * hs;
    const int64_t work = vectorized ? K / kElems : K;
    const bool use_cache =
        kFusedNorm && (K * static_cast<int64_t>(sizeof(scalar_t)) <= 44 * 1024);
    const int64_t cache_bytes =
        use_cache ? K * static_cast<int64_t>(sizeof(scalar_t)) : int64_t{0};
    const int64_t gate_bytes = (2 * hc * static_cast<int64_t>(sizeof(float)) + 15) & ~int64_t{15};
    const size_t smem_bytes = static_cast<size_t>(gate_bytes + cache_bytes);
    const unsigned int blocks = NumBlocks(rows, 1);
    const float inv_hc = 1.0f / static_cast<float>(hc);

    if (work <= 32) {
      HcCombineKernel<scalar_t, 32, kFusedNorm><<<blocks, 32, smem_bytes, stream>>>(
          block, residual, normed, inject, norm_weight, out, normalized, rows, hc, hs, inv_hc, eps,
          vectorized, use_cache);
    } else if (work <= 64) {
      HcCombineKernel<scalar_t, 64, kFusedNorm><<<blocks, 64, smem_bytes, stream>>>(
          block, residual, normed, inject, norm_weight, out, normalized, rows, hc, hs, inv_hc, eps,
          vectorized, use_cache);
    } else if (work <= 128) {
      HcCombineKernel<scalar_t, 128, kFusedNorm><<<blocks, 128, smem_bytes, stream>>>(
          block, residual, normed, inject, norm_weight, out, normalized, rows, hc, hs, inv_hc, eps,
          vectorized, use_cache);
    } else {
      HcCombineKernel<scalar_t, 256, kFusedNorm><<<blocks, 256, smem_bytes, stream>>>(
          block, residual, normed, inject, norm_weight, out, normalized, rows, hc, hs, inv_hc, eps,
          vectorized, use_cache);
    }
  }
}

// Shared validation for hc_combine / hc_combine_norm; returns hs.
int64_t CheckHcCombineInputs(const char* name, const torch::Tensor& block_output,
                             const torch::Tensor& residual, const torch::Tensor& normed_residual,
                             const torch::Tensor& inject_weight, int64_t hc) {
  const auto check_float = [&](const torch::Tensor& t, const char* what) {
    TORCH_CHECK(t.is_cpu() || t.is_cuda(), "tinyops.", name, ": ", what,
                " must be a CPU or CUDA tensor, got device ", t.device());
    TORCH_CHECK(t.scalar_type() == at::kFloat || t.scalar_type() == at::kHalf ||
                    t.scalar_type() == at::kBFloat16,
                "tinyops.", name, ": unsupported dtype ", t.scalar_type(), " for ", what,
                " (expected float32, float16 or bfloat16)");
    TORCH_CHECK(t.is_contiguous(), "tinyops.", name, ": ", what, " must be contiguous");
  };
  check_float(block_output, "block_output");
  check_float(residual, "residual");
  check_float(normed_residual, "normed_residual");
  check_float(inject_weight, "inject_weight");
  TORCH_CHECK(residual.device() == block_output.device() &&
                  normed_residual.device() == block_output.device() &&
                  inject_weight.device() == block_output.device(),
              "tinyops.", name,
              ": block_output, residual, normed_residual and inject_weight must be on the same "
              "device");
  TORCH_CHECK(residual.scalar_type() == block_output.scalar_type() &&
                  normed_residual.scalar_type() == block_output.scalar_type() &&
                  inject_weight.scalar_type() == block_output.scalar_type(),
              "tinyops.", name,
              ": block_output, residual, normed_residual and inject_weight must have the same "
              "dtype");
  TORCH_CHECK(hc >= 1, "tinyops.", name, ": hc must be >= 1, got ", hc);
  TORCH_CHECK(block_output.dim() >= 1, "tinyops.", name,
              ": block_output must have at least 1 dimension");
  TORCH_CHECK(residual.dim() == block_output.dim(), "tinyops.", name,
              ": residual and block_output must have the same number of dimensions");
  TORCH_CHECK(normed_residual.sizes() == residual.sizes(), "tinyops.", name,
              ": normed_residual must have the same shape as residual");
  for (int64_t d = 0; d + 1 < block_output.dim(); ++d) {
    TORCH_CHECK(block_output.size(d) == residual.size(d), "tinyops.", name,
                ": block_output and residual leading dimensions must match, got ",
                block_output.sizes(), " and ", residual.sizes());
  }
  const int64_t k = residual.size(-1);
  TORCH_CHECK(k > 0 && k % hc == 0, "tinyops.", name, ": residual last dimension (", k,
              ") must be positive and divisible by hc (", hc, ")");
  const int64_t hs = k / hc;
  TORCH_CHECK(block_output.size(-1) == hs, "tinyops.", name, ": block_output last dimension (",
              block_output.size(-1), ") must equal residual last dimension / hc (", hs, ")");
  TORCH_CHECK(inject_weight.dim() == 2, "tinyops.", name, ": inject_weight must be 2-D");
  TORCH_CHECK(inject_weight.size(0) == hc && inject_weight.size(1) == k, "tinyops.", name,
              ": inject_weight shape ", inject_weight.sizes(), " must be (hc, hc * hidden) = (",
              hc, ", ", k, ")");
  return hs;
}

}  // namespace

torch::Tensor HcCombine(const torch::Tensor& block_output, const torch::Tensor& residual,
                        const torch::Tensor& normed_residual, const torch::Tensor& inject_weight,
                        int64_t hc) {
  const int64_t hs = CheckHcCombineInputs("hc_combine", block_output, residual, normed_residual,
                                          inject_weight, hc);
  torch::Tensor out = torch::empty_like(residual);
  const int64_t rows = residual.numel() / residual.size(-1);
  if (rows == 0) {
    return out;
  }

  if (residual.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(residual.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, residual.scalar_type(), "hc_combine_cuda", [&] {
          LaunchHcCombineCuda<scalar_t, false>(
              block_output.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
              normed_residual.data_ptr<scalar_t>(), inject_weight.data_ptr<scalar_t>(), nullptr,
              out.data_ptr<scalar_t>(), nullptr, rows, hc, hs, 0.0f, stream);
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, residual.scalar_type(), "hc_combine_cpu", [&] {
        HcCombineCpu<scalar_t, false>(block_output.data_ptr<scalar_t>(),
                                      residual.data_ptr<scalar_t>(),
                                      normed_residual.data_ptr<scalar_t>(),
                                      inject_weight.data_ptr<scalar_t>(), nullptr,
                                      out.data_ptr<scalar_t>(), nullptr, rows, hc, hs, 0.0f);
      });
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> HcCombineNorm(const torch::Tensor& block_output,
                                                       const torch::Tensor& residual,
                                                       const torch::Tensor& normed_residual,
                                                       const torch::Tensor& inject_weight,
                                                       const torch::Tensor& norm_weight, int64_t hc,
                                                       double eps) {
  const int64_t hs = CheckHcCombineInputs("hc_combine_norm", block_output, residual,
                                          normed_residual, inject_weight, hc);
  TORCH_CHECK(norm_weight.is_cpu() || norm_weight.is_cuda(),
              "tinyops.hc_combine_norm: norm_weight must be a CPU or CUDA tensor, got device ",
              norm_weight.device());
  TORCH_CHECK(norm_weight.scalar_type() == residual.scalar_type(),
              "tinyops.hc_combine_norm: norm_weight must have the same dtype as residual");
  TORCH_CHECK(norm_weight.device() == residual.device(),
              "tinyops.hc_combine_norm: norm_weight must be on the same device as residual");
  TORCH_CHECK(norm_weight.is_contiguous(), "tinyops.hc_combine_norm: norm_weight must be contiguous");
  TORCH_CHECK(norm_weight.dim() == 1 && norm_weight.size(0) == hc * hs,
              "tinyops.hc_combine_norm: norm_weight shape ", norm_weight.sizes(),
              " must be (hc * hidden,) = (", hc * hs, ",)");
  TORCH_CHECK(eps >= 0.0, "tinyops.hc_combine_norm: eps must be non-negative, got ", eps);

  torch::Tensor combined = torch::empty_like(residual);
  torch::Tensor normalized = torch::empty_like(residual);
  const int64_t rows = residual.numel() / residual.size(-1);
  if (rows == 0) {
    return std::make_tuple(combined, normalized);
  }
  const float eps_f = static_cast<float>(eps);

  if (residual.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(residual.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, residual.scalar_type(), "hc_combine_norm_cuda", [&] {
          LaunchHcCombineCuda<scalar_t, true>(
              block_output.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
              normed_residual.data_ptr<scalar_t>(), inject_weight.data_ptr<scalar_t>(),
              norm_weight.data_ptr<scalar_t>(), combined.data_ptr<scalar_t>(),
              normalized.data_ptr<scalar_t>(), rows, hc, hs, eps_f, stream);
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return std::make_tuple(combined, normalized);
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, residual.scalar_type(), "hc_combine_norm_cpu", [&] {
        HcCombineCpu<scalar_t, true>(
            block_output.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
            normed_residual.data_ptr<scalar_t>(), inject_weight.data_ptr<scalar_t>(),
            norm_weight.data_ptr<scalar_t>(), combined.data_ptr<scalar_t>(),
            normalized.data_ptr<scalar_t>(), rows, hc, hs, eps_f);
      });
  return std::make_tuple(combined, normalized);
}

}  // namespace tinyops
