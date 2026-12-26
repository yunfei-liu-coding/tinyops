/*!
 * \file tinyops/ops/masked_embedding_lookup.cu
 * \brief Fused embedding lookup + masked visual-token injection:
 *   out[r, :] = source[k, :]         if mask[r] (k = number of true entries before r)
 *             = weight[indices[r], :] otherwise
 * where r runs over the row-major flattened token positions of ``indices``.
 * Equivalent to ``masked_scatter(embedding(weight, indices), mask, source)`` in
 * a single pass (no intermediate embedding write/read).
 */
#include <cstdint>
#include <cstring>
#include <vector>

#include <ATen/Dispatch.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

// Exclusive prefix sum over the selected rows -> row_idx[r] = source row or -1.
__global__ void ComputeLookupRowIndexKernel(const bool* __restrict__ mask,
                                            int32_t* __restrict__ row_idx, int64_t rows) {
  constexpr int kThreads = 256;
  __shared__ int s_scan[kThreads];
  const int tid = static_cast<int>(threadIdx.x);
  int64_t running = 0;
  for (int64_t base = 0; base < rows; base += kThreads) {
    const int64_t r = base + tid;
    const bool active = (r < rows) && mask[r];
    s_scan[tid] = active ? 1 : 0;
    __syncthreads();
    for (int offset = 1; offset < kThreads; offset <<= 1) {
      const int prev = (tid >= offset) ? s_scan[tid - offset] : 0;
      __syncthreads();
      s_scan[tid] += prev;
      __syncthreads();
    }
    if (r < rows) {
      row_idx[r] = active ? static_cast<int32_t>(running + s_scan[tid] - 1) : -1;
    }
    running += s_scan[kThreads - 1];
    __syncthreads();
  }
}

// One block per token row (grid-stride): pick source row or weight row and
// copy the raw bytes (128-bit vectorized when aligned).
template <typename index_t, int kThreads>
__global__ void MaskedEmbeddingLookupKernel(const char* __restrict__ weight,
                                            const index_t* __restrict__ indices,
                                            const char* __restrict__ source,
                                            const int32_t* __restrict__ row_idx,
                                            char* __restrict__ out, int64_t rows,
                                            int64_t row_bytes, bool vectorized) {
  const int tid = threadIdx.x;
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const int32_t k = row_idx[r];
    const char* src;
    if (k >= 0) {
      src = source + static_cast<int64_t>(k) * row_bytes;
    } else {
      const int64_t id = static_cast<int64_t>(indices[r]);
      src = weight + id * row_bytes;
    }
    char* dst = out + r * row_bytes;
    if (vectorized) {
      const int64_t nvec = row_bytes / 16;
      const uint4* sv = reinterpret_cast<const uint4*>(src);
      uint4* dv = reinterpret_cast<uint4*>(dst);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        dv[i] = sv[i];
      }
    } else {
      for (int64_t i = tid; i < row_bytes; i += kThreads) {
        dst[i] = src[i];
      }
    }
  }
}

template <typename index_t>
void LaunchMaskedLookupCuda(const char* weight, const index_t* indices, const char* source,
                            const int32_t* row_idx, char* out, int64_t rows, int64_t row_bytes,
                            cudaStream_t stream) {
  const bool vectorized = row_bytes % 16 == 0 && IsAligned16(weight) && IsAligned16(source) &&
                          IsAligned16(out);
  const int64_t work = vectorized ? row_bytes / 16 : row_bytes;
  constexpr int64_t kMaxBlocks = 65535;
  const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
  if (work <= 32) {
    MaskedEmbeddingLookupKernel<index_t, 32><<<blocks, 32, 0, stream>>>(
        weight, indices, source, row_idx, out, rows, row_bytes, vectorized);
  } else if (work <= 64) {
    MaskedEmbeddingLookupKernel<index_t, 64><<<blocks, 64, 0, stream>>>(
        weight, indices, source, row_idx, out, rows, row_bytes, vectorized);
  } else if (work <= 128) {
    MaskedEmbeddingLookupKernel<index_t, 128><<<blocks, 128, 0, stream>>>(
        weight, indices, source, row_idx, out, rows, row_bytes, vectorized);
  } else {
    MaskedEmbeddingLookupKernel<index_t, 256><<<blocks, 256, 0, stream>>>(
        weight, indices, source, row_idx, out, rows, row_bytes, vectorized);
  }
}

}  // namespace

torch::Tensor MaskedEmbeddingLookup(const torch::Tensor& weight, const torch::Tensor& indices,
                                    const torch::Tensor& mask, const torch::Tensor& source) {
  TORCH_CHECK(weight.is_cpu() || weight.is_cuda(),
              "tinyops.masked_embedding_lookup: expected a CPU or CUDA tensor, got device ",
              weight.device());
  TORCH_CHECK(weight.dim() == 2,
              "tinyops.masked_embedding_lookup: weight must be 2-D (vocab, hidden), got ",
              weight.sizes());
  TORCH_CHECK(weight.scalar_type() == at::kFloat || weight.scalar_type() == at::kHalf ||
                  weight.scalar_type() == at::kBFloat16,
              "tinyops.masked_embedding_lookup: unsupported weight dtype ", weight.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(weight.is_contiguous(),
              "tinyops.masked_embedding_lookup: weight must be contiguous");
  TORCH_CHECK(indices.device() == weight.device(),
              "tinyops.masked_embedding_lookup: indices must be on the same device as weight");
  TORCH_CHECK(indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong,
              "tinyops.masked_embedding_lookup: unsupported indices dtype ",
              indices.scalar_type(), " (expected int32 or int64)");
  TORCH_CHECK(indices.is_contiguous(),
              "tinyops.masked_embedding_lookup: indices must be contiguous");
  TORCH_CHECK(mask.device() == weight.device(),
              "tinyops.masked_embedding_lookup: mask must be on the same device as weight");
  TORCH_CHECK(mask.scalar_type() == at::kBool,
              "tinyops.masked_embedding_lookup: mask must be a bool tensor, got ",
              mask.scalar_type());
  TORCH_CHECK(mask.is_contiguous(),
              "tinyops.masked_embedding_lookup: mask must be contiguous");
  TORCH_CHECK(mask.sizes() == indices.sizes(),
              "tinyops.masked_embedding_lookup: mask shape must match indices shape, got ",
              mask.sizes(), " vs ", indices.sizes());
  const int64_t hidden = weight.size(1);
  TORCH_CHECK(source.device() == weight.device(),
              "tinyops.masked_embedding_lookup: source must be on the same device as weight");
  TORCH_CHECK(source.scalar_type() == weight.scalar_type(),
              "tinyops.masked_embedding_lookup: source dtype ", source.scalar_type(),
              " must match weight dtype ", weight.scalar_type());
  TORCH_CHECK(source.is_contiguous(),
              "tinyops.masked_embedding_lookup: source must be contiguous");
  TORCH_CHECK(source.dim() == 2 && source.size(1) == hidden,
              "tinyops.masked_embedding_lookup: source must be 2-D (num_selected, H) with H=",
              hidden, ", got ", source.sizes());

  const int64_t rows = indices.numel();
  const int64_t row_bytes = hidden * weight.element_size();
  std::vector<int64_t> out_sizes(indices.sizes().begin(), indices.sizes().end());
  out_sizes.push_back(hidden);
  torch::Tensor out = torch::empty(out_sizes, weight.options());
  if (rows == 0 || hidden == 0) {
    return out;
  }

  if (weight.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(weight.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor row_idx = torch::empty({rows}, weight.options().dtype(at::kInt));
    ComputeLookupRowIndexKernel<<<1, 256, 0, stream>>>(mask.data_ptr<bool>(),
                                                       row_idx.data_ptr<int32_t>(), rows);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    const char* wp = reinterpret_cast<const char*>(weight.data_ptr());
    const char* sp = reinterpret_cast<const char*>(source.data_ptr());
    char* op = reinterpret_cast<char*>(out.data_ptr());
    if (indices.scalar_type() == at::kInt) {
      LaunchMaskedLookupCuda<int32_t>(wp, indices.data_ptr<int32_t>(), sp,
                                      row_idx.data_ptr<int32_t>(), op, rows, row_bytes, stream);
    } else {
      LaunchMaskedLookupCuda<int64_t>(wp, indices.data_ptr<int64_t>(), sp,
                                      row_idx.data_ptr<int32_t>(), op, rows, row_bytes, stream);
    }
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }

  const int64_t vocab = weight.size(0);
  const char* wp = reinterpret_cast<const char*>(weight.data_ptr());
  const char* sp = reinterpret_cast<const char*>(source.data_ptr());
  char* op = reinterpret_cast<char*>(out.data_ptr());
  const bool* mp = mask.data_ptr<bool>();
  const bool idx_is64 = indices.scalar_type() == at::kLong;
  const int32_t* ip32 = idx_is64 ? nullptr : indices.data_ptr<int32_t>();
  const int64_t* ip64 = idx_is64 ? indices.data_ptr<int64_t>() : nullptr;
  int64_t k = 0;
  for (int64_t r = 0; r < rows; ++r) {
    const char* src;
    if (mp[r]) {
      TORCH_CHECK(k < source.size(0),
                  "tinyops.masked_embedding_lookup: source has too few rows");
      src = sp + k * row_bytes;
      ++k;
    } else {
      const int64_t id = idx_is64 ? ip64[r] : static_cast<int64_t>(ip32[r]);
      TORCH_CHECK(id >= 0 && id < vocab, "tinyops.masked_embedding_lookup: index ", id,
                  " out of range [0, ", vocab, ")");
      src = wp + id * row_bytes;
    }
    std::memcpy(op + r * row_bytes, src, static_cast<size_t>(row_bytes));
  }
  return out;
}

}  // namespace tinyops
