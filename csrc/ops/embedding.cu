/*!
 * \file tinyops/ops/embedding.cu
 * \brief Embedding lookup: y[i, :] = weight[indices[i], :] with int32/int64 indices.
 */
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include <ATen/Dispatch.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

// ---------------------------------------------------------------------------
// CPU: row-wise byte copy (weight and output share the same dtype)
// ---------------------------------------------------------------------------
template <typename index_t>
void EmbeddingCpu(const char* weight, const index_t* indices, char* out, int64_t rows,
                  int64_t row_bytes) {
  for (int64_t r = 0; r < rows; ++r) {
    const int64_t idx = static_cast<int64_t>(indices[r]);
    std::memcpy(out + r * row_bytes, weight + idx * row_bytes, static_cast<size_t>(row_bytes));
  }
}

// ---------------------------------------------------------------------------
// CUDA: one block per token row, 128-bit raw copy (uint4) + byte tail
// ---------------------------------------------------------------------------
template <typename index_t, int kThreads>
__global__ void EmbeddingKernel(const char* __restrict__ weight, const index_t* __restrict__ indices,
                                char* __restrict__ out, int64_t rows, int64_t row_bytes,
                                bool vectorized) {
  const int tid = threadIdx.x;
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const int64_t idx = static_cast<int64_t>(indices[r]);
    const char* src = weight + idx * row_bytes;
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
void LaunchEmbeddingCuda(const char* weight, const index_t* indices, char* out, int64_t rows,
                         int64_t row_bytes, cudaStream_t stream) {
  const bool vectorized =
      row_bytes % 16 == 0 && IsAligned16(weight) && IsAligned16(out);
  const int64_t work = vectorized ? row_bytes / 16 : row_bytes;
  constexpr int64_t kMaxBlocks = 65535;
  const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
  if (work <= 32) {
    EmbeddingKernel<index_t, 32><<<blocks, 32, 0, stream>>>(weight, indices, out, rows, row_bytes,
                                                             vectorized);
  } else if (work <= 64) {
    EmbeddingKernel<index_t, 64><<<blocks, 64, 0, stream>>>(weight, indices, out, rows, row_bytes,
                                                             vectorized);
  } else if (work <= 128) {
    EmbeddingKernel<index_t, 128><<<blocks, 128, 0, stream>>>(weight, indices, out, rows, row_bytes,
                                                               vectorized);
  } else {
    EmbeddingKernel<index_t, 256><<<blocks, 256, 0, stream>>>(weight, indices, out, rows, row_bytes,
                                                               vectorized);
  }
}

void DispatchIndexCuda(const torch::Tensor& weight, const torch::Tensor& indices,
                       torch::Tensor& out, int64_t rows, int64_t row_bytes, cudaStream_t stream) {
  if (indices.scalar_type() == at::kInt) {
    LaunchEmbeddingCuda<int32_t>(reinterpret_cast<const char*>(weight.data_ptr()),
                                 indices.data_ptr<int32_t>(),
                                 reinterpret_cast<char*>(out.data_ptr()), rows, row_bytes, stream);
  } else {
    LaunchEmbeddingCuda<int64_t>(reinterpret_cast<const char*>(weight.data_ptr()),
                                 indices.data_ptr<int64_t>(),
                                 reinterpret_cast<char*>(out.data_ptr()), rows, row_bytes, stream);
  }
}

}  // namespace

torch::Tensor Embedding(const torch::Tensor& weight, const torch::Tensor& indices) {
  TORCH_CHECK(weight.is_cpu() || weight.is_cuda(),
              "tinyops.embedding: expected a CPU or CUDA tensor, got device ", weight.device());
  TORCH_CHECK(indices.device() == weight.device(),
              "tinyops.embedding: weight and indices must be on the same device, got ",
              weight.device(), " and ", indices.device());
  TORCH_CHECK(weight.scalar_type() == at::kFloat || weight.scalar_type() == at::kHalf ||
                  weight.scalar_type() == at::kBFloat16,
              "tinyops.embedding: unsupported weight dtype ", weight.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong,
              "tinyops.embedding: unsupported indices dtype ", indices.scalar_type(),
              " (expected int32 or int64)");
  TORCH_CHECK(weight.is_contiguous(), "tinyops.embedding: weight must be contiguous");
  TORCH_CHECK(indices.is_contiguous(), "tinyops.embedding: indices must be contiguous");
  TORCH_CHECK(weight.dim() == 2, "tinyops.embedding: weight must be 2-D (vocab, hidden), got ",
              weight.sizes());

  const int64_t hidden = weight.size(1);
  std::vector<int64_t> out_sizes(indices.sizes().begin(), indices.sizes().end());
  out_sizes.push_back(hidden);
  torch::Tensor out = torch::empty(out_sizes, weight.options());
  const int64_t rows = indices.numel();
  if (rows == 0 || hidden == 0) {
    return out;
  }

  const int64_t row_bytes = hidden * static_cast<int64_t>(weight.element_size());
  if (weight.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(weight.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    DispatchIndexCuda(weight, indices, out, rows, row_bytes, stream);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }

  const char* w_ptr = reinterpret_cast<const char*>(weight.data_ptr());
  char* o_ptr = reinterpret_cast<char*>(out.data_ptr());
  if (indices.scalar_type() == at::kInt) {
    EmbeddingCpu<int32_t>(w_ptr, indices.data_ptr<int32_t>(), o_ptr, rows, row_bytes);
  } else {
    EmbeddingCpu<int64_t>(w_ptr, indices.data_ptr<int64_t>(), o_ptr, rows, row_bytes);
  }
  return out;
}

}  // namespace tinyops
