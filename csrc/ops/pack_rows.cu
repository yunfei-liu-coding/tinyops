/*!
 * \file tinyops/ops/pack_rows.cu
 * \brief Varlen row packing / restoring for padded token batches (Qwen3-VL).
 *
 * pack_rows compacts the True rows of a (B, S) mask out of (B, S, ...) into
 * (N_kept, ...) and returns the int64 gather index plus int32 per-batch
 * cu_seqlens. unpad is the inverse: it scatters packed rows back into a
 * zero-filled padded tensor at the recorded indices.
 */
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

// Single-block scan over the (B, S) mask: index[k] = flat row of the k-th True
// entry (row-major), cu_seqlens[b + 1] = number of True entries in rows [0, b].
__global__ void PackRowsScanKernel(const bool* __restrict__ mask,
                                   int64_t* __restrict__ index,
                                   int32_t* __restrict__ cu_seqlens, int64_t batch,
                                   int64_t seq) {
  constexpr int kThreads = 256;
  __shared__ int s_scan[kThreads];
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    cu_seqlens[0] = 0;
  }
  int64_t running = 0;
  for (int64_t b = 0; b < batch; ++b) {
    const bool* mrow = mask + b * seq;
    for (int64_t base = 0; base < seq; base += kThreads) {
      const int64_t s = base + tid;
      const bool active = (s < seq) && mrow[s];
      s_scan[tid] = active ? 1 : 0;
      __syncthreads();
      for (int offset = 1; offset < kThreads; offset <<= 1) {
        const int prev = (tid >= offset) ? s_scan[tid - offset] : 0;
        __syncthreads();
        s_scan[tid] += prev;
        __syncthreads();
      }
      if (active) {
        index[running + s_scan[tid] - 1] = b * seq + s;
      }
      running += s_scan[kThreads - 1];
      __syncthreads();
    }
    if (tid == 0) {
      cu_seqlens[b + 1] = static_cast<int32_t>(running);
    }
  }
}

// One block per packed row (grid-stride): copy src row index[k] -> dst row k.
__global__ void GatherRowsKernel(const uint8_t* __restrict__ src,
                                 const int64_t* __restrict__ index,
                                 uint8_t* __restrict__ dst, int64_t rows, int64_t row_bytes,
                                 bool vec_ok) {
  constexpr int kThreads = 256;
  const int tid = static_cast<int>(threadIdx.x);
  for (int64_t k = blockIdx.x; k < rows; k += gridDim.x) {
    const uint8_t* srow = src + index[k] * row_bytes;
    uint8_t* drow = dst + k * row_bytes;
    if (vec_ok) {
      const int64_t nvec = row_bytes / 16;
      const uint4* sv = reinterpret_cast<const uint4*>(srow);
      uint4* dv = reinterpret_cast<uint4*>(drow);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        dv[i] = sv[i];
      }
    } else {
      for (int64_t i = tid; i < row_bytes; i += kThreads) {
        drow[i] = srow[i];
      }
    }
  }
}

// One block per packed row (grid-stride): copy src row k -> dst row index[k].
__global__ void ScatterRowsKernel(const uint8_t* __restrict__ src,
                                  const int64_t* __restrict__ index,
                                  uint8_t* __restrict__ dst, int64_t rows, int64_t row_bytes,
                                  bool vec_ok) {
  constexpr int kThreads = 256;
  const int tid = static_cast<int>(threadIdx.x);
  for (int64_t k = blockIdx.x; k < rows; k += gridDim.x) {
    const uint8_t* srow = src + k * row_bytes;
    uint8_t* drow = dst + index[k] * row_bytes;
    if (vec_ok) {
      const int64_t nvec = row_bytes / 16;
      const uint4* sv = reinterpret_cast<const uint4*>(srow);
      uint4* dv = reinterpret_cast<uint4*>(drow);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        dv[i] = sv[i];
      }
    } else {
      for (int64_t i = tid; i < row_bytes; i += kThreads) {
        drow[i] = srow[i];
      }
    }
  }
}

int64_t RowBytes(const torch::Tensor& t, int64_t first_dim) {
  int64_t row_width = 1;
  for (int64_t i = first_dim; i < t.dim(); ++i) {
    row_width *= t.size(i);
  }
  return row_width * t.element_size();
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> PackRows(const torch::Tensor& x,
                                                                 const torch::Tensor& mask) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(), "tinyops.pack_rows: expected a CPU or CUDA tensor, got ",
              "device ", x.device());
  TORCH_CHECK(x.dim() >= 2,
              "tinyops.pack_rows: x must be (B, S, ...) with at least 2 dimensions, got ",
              x.sizes());
  TORCH_CHECK(x.is_contiguous(), "tinyops.pack_rows: x must be contiguous");
  TORCH_CHECK(mask.device() == x.device(),
              "tinyops.pack_rows: mask must be on the same device as x");
  TORCH_CHECK(mask.scalar_type() == at::kBool,
              "tinyops.pack_rows: mask must be a bool tensor, got ", mask.scalar_type());
  TORCH_CHECK(mask.is_contiguous(), "tinyops.pack_rows: mask must be contiguous");
  TORCH_CHECK(mask.dim() == 2 && mask.size(0) == x.size(0) && mask.size(1) == x.size(1),
              "tinyops.pack_rows: mask must be (B, S) matching x's leading dims, got ",
              mask.sizes(), " vs ", x.sizes());

  const int64_t batch = x.size(0);
  const int64_t seq = x.size(1);
  const int64_t row_bytes = RowBytes(x, 2);
  const int64_t kept = mask.sum().item<int64_t>();
  TORCH_CHECK(kept <= std::numeric_limits<int32_t>::max(),
              "tinyops.pack_rows: kept row count ", kept, " overflows int32 cu_seqlens");

  std::vector<int64_t> packed_sizes;
  packed_sizes.push_back(kept);
  for (int64_t i = 2; i < x.dim(); ++i) {
    packed_sizes.push_back(x.size(i));
  }
  torch::Tensor packed = torch::empty(packed_sizes, x.options());
  torch::Tensor index = torch::empty({kept}, x.options().dtype(at::kLong));
  torch::Tensor cu_seqlens = torch::empty({batch + 1}, x.options().dtype(at::kInt));

  if (x.is_cuda()) {
    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (batch > 0) {
      PackRowsScanKernel<<<1, 256, 0, stream>>>(mask.data_ptr<bool>(),
                                               index.data_ptr<int64_t>(),
                                               cu_seqlens.data_ptr<int32_t>(), batch, seq);
      TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    } else {
      cu_seqlens.zero_();
    }
    if (kept > 0 && row_bytes > 0) {
      const bool vec_ok =
          row_bytes % 16 == 0 && IsAligned16(x.data_ptr()) && IsAligned16(packed.data_ptr());
      const unsigned int blocks = static_cast<unsigned int>(kept < 65535 ? kept : 65535);
      GatherRowsKernel<<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const uint8_t*>(x.data_ptr()),
          index.data_ptr<int64_t>(), reinterpret_cast<uint8_t*>(packed.data_ptr()), kept,
          row_bytes, vec_ok);
      TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    }
    return std::make_tuple(packed, index, cu_seqlens);
  }

  const uint8_t* src = reinterpret_cast<const uint8_t*>(x.data_ptr());
  uint8_t* dst = reinterpret_cast<uint8_t*>(packed.data_ptr());
  int64_t* idx = index.data_ptr<int64_t>();
  int32_t* cu = cu_seqlens.data_ptr<int32_t>();
  const bool* mp = mask.data_ptr<bool>();
  cu[0] = 0;
  int64_t k = 0;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t s = 0; s < seq; ++s) {
      const int64_t r = b * seq + s;
      if (mp[r]) {
        idx[k] = r;
        if (row_bytes > 0) {
          std::memcpy(dst + k * row_bytes, src + r * row_bytes,
                      static_cast<size_t>(row_bytes));
        }
        ++k;
      }
    }
    cu[b + 1] = static_cast<int32_t>(k);
  }
  return std::make_tuple(packed, index, cu_seqlens);
}

torch::Tensor Unpad(const torch::Tensor& packed, const torch::Tensor& index,
                    const std::vector<int64_t>& padded_shape) {
  TORCH_CHECK(packed.is_cpu() || packed.is_cuda(),
              "tinyops.unpad: expected a CPU or CUDA tensor, got device ", packed.device());
  TORCH_CHECK(packed.dim() >= 1,
              "tinyops.unpad: packed must be (N, ...) with at least 1 dimension, got ",
              packed.sizes());
  TORCH_CHECK(packed.is_contiguous(), "tinyops.unpad: packed must be contiguous");
  TORCH_CHECK(index.device() == packed.device(),
              "tinyops.unpad: index must be on the same device as packed");
  TORCH_CHECK(index.scalar_type() == at::kLong,
              "tinyops.unpad: index must be int64, got ", index.scalar_type());
  TORCH_CHECK(index.is_contiguous(), "tinyops.unpad: index must be contiguous");
  TORCH_CHECK(index.dim() == 1 && index.size(0) == packed.size(0),
              "tinyops.unpad: index must be 1-D (N,) matching packed.size(0)=", packed.size(0),
              ", got ", index.sizes());
  TORCH_CHECK(!padded_shape.empty(),
              "tinyops.unpad: padded_shape must have at least one dimension");
  int64_t total_rows = 1;
  for (size_t i = 0; i < padded_shape.size(); ++i) {
    TORCH_CHECK(padded_shape[i] >= 0,
                "tinyops.unpad: padded_shape entries must be non-negative, got ",
                padded_shape[i]);
    total_rows *= padded_shape[i];
  }

  std::vector<int64_t> out_sizes(padded_shape);
  for (int64_t i = 1; i < packed.dim(); ++i) {
    out_sizes.push_back(packed.size(i));
  }
  const int64_t kept = packed.size(0);
  const int64_t row_bytes = RowBytes(packed, 1);

  if (packed.is_cuda()) {
    c10::cuda::CUDAGuard device_guard(packed.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor out = torch::zeros(out_sizes, packed.options());
    if (kept > 0 && row_bytes > 0) {
      const bool vec_ok = row_bytes % 16 == 0 && IsAligned16(packed.data_ptr()) &&
                          IsAligned16(out.data_ptr());
      const unsigned int blocks = static_cast<unsigned int>(kept < 65535 ? kept : 65535);
      ScatterRowsKernel<<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const uint8_t*>(packed.data_ptr()), index.data_ptr<int64_t>(),
          reinterpret_cast<uint8_t*>(out.data_ptr()), kept, row_bytes, vec_ok);
      TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    }
    return out;
  }

  torch::Tensor out = torch::zeros(out_sizes, packed.options());
  const uint8_t* src = reinterpret_cast<const uint8_t*>(packed.data_ptr());
  uint8_t* dst = reinterpret_cast<uint8_t*>(out.data_ptr());
  const int64_t* idx = index.data_ptr<int64_t>();
  for (int64_t k = 0; k < kept; ++k) {
    TORCH_CHECK(idx[k] >= 0 && idx[k] < total_rows, "tinyops.unpad: index[", k, "]=", idx[k],
                " out of range [0, ", total_rows, ")");
    if (row_bytes > 0) {
      std::memcpy(dst + idx[k] * row_bytes, src + k * row_bytes,
                  static_cast<size_t>(row_bytes));
    }
  }
  return out;
}

}  // namespace tinyops
