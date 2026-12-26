/*!
 * \file tinyops/ops/gated_residual.cu
 * \brief Gated residual: y = residual + out * gate (equivalent to
 * torch.addcmul(residual, out, gate)), with NumPy/PyTorch-style broadcasting.
 */
#include <cstdint>
#include <type_traits>
#include <vector>

#include <ATen/Dispatch.h>
#include <ATen/ExpandUtils.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

constexpr int kMaxBroadcastDims = 8;

// Broadcast metadata passed by value to the strided kernel.
struct BroadcastMeta {
  int64_t ndim;
  int64_t sizes[kMaxBroadcastDims];
  int64_t r_strides[kMaxBroadcastDims];
  int64_t o_strides[kMaxBroadcastDims];
  int64_t g_strides[kMaxBroadcastDims];
};

template <typename scalar_t>
__host__ __device__ __forceinline__ float GatedResidualElement(float residual, float out,
                                                               float gate) {
  return residual + out * gate;
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t>
void GatedResidualDirectCpu(const scalar_t* residual, const scalar_t* out, const scalar_t* gate,
                            scalar_t* y, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    y[i] = static_cast<scalar_t>(GatedResidualElement<scalar_t>(
        static_cast<float>(residual[i]), static_cast<float>(out[i]),
        static_cast<float>(gate[i])));
  }
}

template <typename scalar_t>
void GatedResidualBroadcastCpu(const scalar_t* residual, const scalar_t* out,
                               const scalar_t* gate, scalar_t* y, int64_t n,
                               const BroadcastMeta& meta, bool r_direct, bool o_direct) {
  for (int64_t idx = 0; idx < n; ++idx) {
    int64_t r_off = 0;
    int64_t o_off = 0;
    int64_t g_off = 0;
    int64_t rem = idx;
    for (int d = meta.ndim - 1; d >= 0; --d) {
      const int64_t coord = rem % meta.sizes[d];
      rem /= meta.sizes[d];
      if (!r_direct) {
        r_off += coord * meta.r_strides[d];
      }
      if (!o_direct) {
        o_off += coord * meta.o_strides[d];
      }
      g_off += coord * meta.g_strides[d];
    }
    if (r_direct) {
      r_off = idx;
    }
    if (o_direct) {
      o_off = idx;
    }
    y[idx] = static_cast<scalar_t>(GatedResidualElement<scalar_t>(
        static_cast<float>(residual[r_off]), static_cast<float>(out[o_off]),
        static_cast<float>(gate[g_off])));
  }
}

// ---------------------------------------------------------------------------
// CUDA: direct path (same shapes, contiguous) - scalar + 128-bit vectorized
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void GatedResidualKernel(const scalar_t* __restrict__ residual,
                                    const scalar_t* __restrict__ out,
                                    const scalar_t* __restrict__ gate, scalar_t* __restrict__ y,
                                    int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (; idx < n; idx += stride) {
    y[idx] = static_cast<scalar_t>(GatedResidualElement<scalar_t>(
        static_cast<float>(residual[idx]), static_cast<float>(out[idx]),
        static_cast<float>(gate[idx])));
  }
}

template <typename scalar_t>
__global__ void GatedResidualKernelVec(const scalar_t* __restrict__ residual,
                                       const scalar_t* __restrict__ out,
                                       const scalar_t* __restrict__ gate,
                                       scalar_t* __restrict__ y, int64_t n) {
  using Traits = RowVecTraits<scalar_t>;
  const int64_t nvec = n / Traits::kElems;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const typename Traits::Raw* rv = reinterpret_cast<const typename Traits::Raw*>(residual);
  const typename Traits::Raw* ov = reinterpret_cast<const typename Traits::Raw*>(out);
  const typename Traits::Raw* gv = reinterpret_cast<const typename Traits::Raw*>(gate);
  typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(y);
  for (int64_t i = tid; i < nvec; i += stride) {
    float r[Traits::kElems];
    float o[Traits::kElems];
    float g[Traits::kElems];
    Traits::Unpack(rv[i], r);
    Traits::Unpack(ov[i], o);
    Traits::Unpack(gv[i], g);
#pragma unroll
    for (int k = 0; k < Traits::kElems; ++k) {
      r[k] = GatedResidualElement<scalar_t>(r[k], o[k], g[k]);
    }
    yv[i] = Traits::Pack(r);
  }
  for (int64_t i = nvec * Traits::kElems + tid; i < n; i += stride) {
    y[i] = static_cast<scalar_t>(GatedResidualElement<scalar_t>(
        static_cast<float>(residual[i]), static_cast<float>(out[i]),
        static_cast<float>(gate[i])));
  }
}

template <typename scalar_t>
void LaunchGatedResidualDirectCuda(const scalar_t* residual, const scalar_t* out,
                                   const scalar_t* gate, scalar_t* y, int64_t n,
                                   cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    if (n >= kElems && IsAligned16(residual) && IsAligned16(out) && IsAligned16(gate) &&
        IsAligned16(y)) {
      GatedResidualKernelVec<scalar_t>
          <<<NumBlocks(n / kElems), kThreadsPerBlock, 0, stream>>>(residual, out, gate, y, n);
      return;
    }
  }
  GatedResidualKernel<scalar_t><<<NumBlocks(n), kThreadsPerBlock, 0, stream>>>(residual, out, gate,
                                                                               y, n);
}

// ---------------------------------------------------------------------------
// CUDA: broadcast path (scalar, arbitrary strides incl. stride 0)
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void GatedResidualBroadcastKernel(const scalar_t* __restrict__ residual,
                                             const scalar_t* __restrict__ out,
                                             const scalar_t* __restrict__ gate,
                                             scalar_t* __restrict__ y, int64_t n,
                                             BroadcastMeta meta, bool r_direct, bool o_direct) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (; idx < n; idx += stride) {
    int64_t r_off = 0;
    int64_t o_off = 0;
    int64_t g_off = 0;
    int64_t rem = idx;
    for (int d = meta.ndim - 1; d >= 0; --d) {
      const int64_t coord = rem % meta.sizes[d];
      rem /= meta.sizes[d];
      if (!r_direct) {
        r_off += coord * meta.r_strides[d];
      }
      if (!o_direct) {
        o_off += coord * meta.o_strides[d];
      }
      g_off += coord * meta.g_strides[d];
    }
    if (r_direct) {
      r_off = idx;
    }
    if (o_direct) {
      o_off = idx;
    }
    y[idx] = static_cast<scalar_t>(GatedResidualElement<scalar_t>(
        static_cast<float>(residual[r_off]), static_cast<float>(out[o_off]),
        static_cast<float>(gate[g_off])));
  }
}

// ---------------------------------------------------------------------------
// CUDA: fast row-broadcast path - residual/out match the output shape and gate
// shares the trailing dimension D but may be broadcast over leading dims
// (e.g. gate (B, 1, H) or (B, H) against (B, S, H)).
// ---------------------------------------------------------------------------
struct RowMeta {
  int64_t ndim;
  int64_t sizes[kMaxBroadcastDims];
  int64_t gate_row_strides[kMaxBroadcastDims];
};

template <typename scalar_t, int kThreads>
__global__ void GatedResidualRowBroadcastKernel(const scalar_t* __restrict__ residual,
                                                const scalar_t* __restrict__ out,
                                                const scalar_t* __restrict__ gate,
                                                scalar_t* __restrict__ y, int64_t rows, int64_t D,
                                                RowMeta meta, bool vectorized) {
  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    int64_t rem = row;
    int64_t grow = 0;
    for (int d = meta.ndim - 1; d >= 0; --d) {
      const int64_t coord = rem % meta.sizes[d];
      rem /= meta.sizes[d];
      grow += coord * meta.gate_row_strides[d];
    }
    const scalar_t* r_row = residual + row * D;
    const scalar_t* o_row = out + row * D;
    const scalar_t* g_row = gate + grow * D;
    scalar_t* y_row = y + row * D;
    if (vectorized) {
      if constexpr (!std::is_same_v<scalar_t, double>) {
        using Traits = RowVecTraits<scalar_t>;
        const int64_t nvec = D / Traits::kElems;
        const typename Traits::Raw* rv = reinterpret_cast<const typename Traits::Raw*>(r_row);
        const typename Traits::Raw* ov = reinterpret_cast<const typename Traits::Raw*>(o_row);
        const typename Traits::Raw* gv = reinterpret_cast<const typename Traits::Raw*>(g_row);
        typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(y_row);
        for (int64_t i = tid; i < nvec; i += kThreads) {
          float r[Traits::kElems];
          float o[Traits::kElems];
          float g[Traits::kElems];
          Traits::Unpack(rv[i], r);
          Traits::Unpack(ov[i], o);
          Traits::Unpack(gv[i], g);
#pragma unroll
          for (int k = 0; k < Traits::kElems; ++k) {
            r[k] = GatedResidualElement<scalar_t>(r[k], o[k], g[k]);
          }
          yv[i] = Traits::Pack(r);
        }
      }
    } else {
      for (int64_t i = tid; i < D; i += kThreads) {
        y_row[i] = static_cast<scalar_t>(GatedResidualElement<scalar_t>(
            static_cast<float>(r_row[i]), static_cast<float>(o_row[i]),
            static_cast<float>(g_row[i])));
      }
    }
  }
}

template <typename scalar_t>
void LaunchGatedResidualRowBroadcastCuda(const scalar_t* residual, const scalar_t* out,
                                         const scalar_t* gate, scalar_t* y, int64_t rows,
                                         int64_t D, const RowMeta& meta, bool vectorized,
                                         cudaStream_t stream) {
  constexpr int64_t kMaxBlocks = 65535;
  const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
  int64_t work = D;
  if constexpr (!std::is_same_v<scalar_t, double>) {
    work = vectorized ? D / RowVecTraits<scalar_t>::kElems : D;
  }
  if (work <= 32) {
    GatedResidualRowBroadcastKernel<scalar_t, 32><<<blocks, 32, 0, stream>>>(
        residual, out, gate, y, rows, D, meta, vectorized);
  } else if (work <= 64) {
    GatedResidualRowBroadcastKernel<scalar_t, 64><<<blocks, 64, 0, stream>>>(
        residual, out, gate, y, rows, D, meta, vectorized);
  } else if (work <= 128) {
    GatedResidualRowBroadcastKernel<scalar_t, 128><<<blocks, 128, 0, stream>>>(
        residual, out, gate, y, rows, D, meta, vectorized);
  } else {
    GatedResidualRowBroadcastKernel<scalar_t, 256><<<blocks, 256, 0, stream>>>(
        residual, out, gate, y, rows, D, meta, vectorized);
  }
}

template <typename scalar_t>
void DispatchGatedResidualRowBroadcastCuda(const scalar_t* residual, const scalar_t* out,
                                           const scalar_t* gate, scalar_t* y, int64_t rows,
                                           int64_t D, const RowMeta& meta, cudaStream_t stream) {
  bool vectorized = false;
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    vectorized = D % kElems == 0 && IsAligned16(residual) && IsAligned16(out) &&
                 IsAligned16(gate) && IsAligned16(y);
  }
  LaunchGatedResidualRowBroadcastCuda<scalar_t>(residual, out, gate, y, rows, D, meta,
                                                vectorized, stream);
}

// Fill right-aligned broadcast strides for a contiguous input tensor.
void FillBroadcastStrides(const torch::Tensor& t, const std::vector<int64_t>& out_shape,
                          int64_t* strides) {
  const int64_t rank = static_cast<int64_t>(out_shape.size());
  const int64_t in_rank = t.dim();
  const int64_t offset = rank - in_rank;
  // Row-major contiguous strides of the input.
  std::vector<int64_t> in_strides(in_rank, 1);
  for (int64_t d = in_rank - 2; d >= 0; --d) {
    in_strides[d] = in_strides[d + 1] * t.size(d + 1);
  }
  for (int64_t d = 0; d < rank; ++d) {
    if (d < offset) {
      strides[d] = 0;
      continue;
    }
    const int64_t di = d - offset;
    strides[d] = (t.size(di) == 1 && out_shape[d] != 1) ? 0 : in_strides[di];
  }
}

}  // namespace

torch::Tensor GatedResidual(const torch::Tensor& residual, const torch::Tensor& out,
                            const torch::Tensor& gate) {
  TORCH_CHECK(residual.is_cpu() || residual.is_cuda(),
              "tinyops.gated_residual: expected a CPU or CUDA tensor, got device ",
              residual.device());
  TORCH_CHECK(residual.scalar_type() == at::kFloat || residual.scalar_type() == at::kHalf ||
                  residual.scalar_type() == at::kBFloat16,
              "tinyops.gated_residual: unsupported dtype ", residual.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(residual.is_contiguous(), "tinyops.gated_residual: residual must be contiguous");
  TORCH_CHECK(out.is_contiguous(), "tinyops.gated_residual: out must be contiguous");
  TORCH_CHECK(gate.is_contiguous(), "tinyops.gated_residual: gate must be contiguous");
  TORCH_CHECK(out.device() == residual.device(),
              "tinyops.gated_residual: out must be on the same device as residual");
  TORCH_CHECK(gate.device() == residual.device(),
              "tinyops.gated_residual: gate must be on the same device as residual");
  TORCH_CHECK(out.scalar_type() == residual.scalar_type(),
              "tinyops.gated_residual: out must have the same dtype as residual");
  TORCH_CHECK(gate.scalar_type() == residual.scalar_type(),
              "tinyops.gated_residual: gate must have the same dtype as residual");

  std::vector<int64_t> out_shape;
  try {
    out_shape = at::infer_size(residual.sizes(), out.sizes());
    out_shape = at::infer_size(out_shape, gate.sizes());
  } catch (const c10::Error&) {
    TORCH_CHECK(false, "tinyops.gated_residual: residual, out and gate shapes are not "
                       "broadcastable: ", residual.sizes(), ", ", out.sizes(), ", ",
                gate.sizes());
  }
  TORCH_CHECK(static_cast<int64_t>(out_shape.size()) <= kMaxBroadcastDims,
              "tinyops.gated_residual: output rank must be <= ", kMaxBroadcastDims, ", got ",
              out_shape.size());

  torch::Tensor y = torch::empty(out_shape, residual.options());
  const int64_t n = y.numel();
  if (n == 0) {
    return y;
  }

  const bool r_same = residual.sizes().equals(out_shape);
  const bool o_same = out.sizes().equals(out_shape);
  const bool g_same = gate.sizes().equals(out_shape);
  const bool direct = r_same && o_same && g_same;

  if (direct) {
    if (residual.is_cuda()) {
      const c10::cuda::CUDAGuard device_guard(residual.device());
      cudaStream_t stream = at::cuda::getCurrentCUDAStream();
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, residual.scalar_type(),
                                      "gated_residual_cuda", [&] {
                                        LaunchGatedResidualDirectCuda<scalar_t>(
                                            residual.data_ptr<scalar_t>(),
                                            out.data_ptr<scalar_t>(),
                                            gate.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), n,
                                            stream);
                                      });
      TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
      return y;
    }
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, residual.scalar_type(),
                                    "gated_residual_cpu", [&] {
                                      GatedResidualDirectCpu<scalar_t>(
                                          residual.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
                                          gate.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), n);
                                    });
    return y;
  }

  // Fast row-broadcast path: residual and out match the output shape and gate
  // shares the trailing dimension (may be broadcast over leading dims).
  const int64_t rank = static_cast<int64_t>(out_shape.size());
  const int64_t last_dim = rank > 0 ? out_shape.back() : 0;
  const bool row_broadcast =
      r_same && o_same && gate.dim() >= 1 && gate.size(-1) == last_dim && last_dim > 0;
  if (row_broadcast && residual.is_cuda()) {
    RowMeta meta{};
    const int64_t lead_rank = rank - 1;
    const int64_t gate_lead_rank = gate.dim() - 1;
    const int64_t offset = lead_rank - gate_lead_rank;
    meta.ndim = lead_rank;
    for (int64_t d = 0; d < lead_rank; ++d) {
      meta.sizes[d] = out_shape[d];
      meta.gate_row_strides[d] = 0;
    }
    int64_t running = 1;
    for (int64_t di = gate_lead_rank - 1; di >= 0; --di) {
      const int64_t out_d = offset + di;
      meta.gate_row_strides[out_d] =
          (gate.size(di) == 1 && out_shape[out_d] != 1) ? 0 : running;
      running *= gate.size(di);
    }
    const int64_t rows = n / last_dim;
    const c10::cuda::CUDAGuard device_guard(residual.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, residual.scalar_type(), "gated_residual_row_broadcast_cuda",
        [&] {
          DispatchGatedResidualRowBroadcastCuda<scalar_t>(
              residual.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
              gate.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), rows, last_dim, meta, stream);
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  BroadcastMeta meta{};
  meta.ndim = static_cast<int64_t>(out_shape.size());
  for (int64_t d = 0; d < meta.ndim; ++d) {
    meta.sizes[d] = out_shape[d];
  }
  FillBroadcastStrides(residual, out_shape, meta.r_strides);
  FillBroadcastStrides(out, out_shape, meta.o_strides);
  FillBroadcastStrides(gate, out_shape, meta.g_strides);

  if (residual.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(residual.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, residual.scalar_type(), "gated_residual_broadcast_cuda", [&] {
          GatedResidualBroadcastKernel<scalar_t>
              <<<NumBlocks(n), kThreadsPerBlock, 0, stream>>>(
                  residual.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
                  gate.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), n, meta, r_same, o_same);
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, residual.scalar_type(), "gated_residual_broadcast_cpu", [&] {
        GatedResidualBroadcastCpu<scalar_t>(residual.data_ptr<scalar_t>(),
                                            out.data_ptr<scalar_t>(),
                                            gate.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), n,
                                            meta, r_same, o_same);
      });
  return y;
}

}  // namespace tinyops
