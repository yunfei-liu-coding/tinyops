/*!
 * \file tinyops/ops/ngram_embedding_gather.cu
 * \brief Qwen4 PLE n-gram embedding gather: look up 16 head ids per token from
 * a (padded, optionally TP-sharded) embedding table, mask out-of-shard ids to
 * zero, scale by ``weight_scale`` and flatten the head dimension.
 *
 * Equivalent to sglang's
 *   embeddings = ngram_embedding(lookup_ids)            # (..., heads, head_dim)
 *   embeddings = embeddings * ngram_embedding.weight_scale
 *   embeddings.flatten(start_dim=-2)                    # (..., heads * head_dim)
 * where ids outside ``[vocab_start, vocab_end)`` (this rank's TP shard) produce
 * an all-zero row. In-range ids index ``weight[id - vocab_start]``.
 */
#include <cstdint>
#include <type_traits>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t, typename id_t>
void NgramEmbeddingGatherCpu(const scalar_t* weight, const id_t* ids, scalar_t* out,
                             int64_t rows, int64_t head_dim, int64_t vocab_start,
                             int64_t vocab_end, float scale) {
  for (int64_t row = 0; row < rows; ++row) {
    const int64_t id = static_cast<int64_t>(ids[row]);
    scalar_t* o = out + row * head_dim;
    if (id < vocab_start || id >= vocab_end) {
      for (int64_t d = 0; d < head_dim; ++d) {
        o[d] = static_cast<scalar_t>(0);
      }
      continue;
    }
    const scalar_t* w = weight + (id - vocab_start) * head_dim;
    for (int64_t d = 0; d < head_dim; ++d) {
      o[d] = static_cast<scalar_t>(static_cast<float>(w[d]) * scale);
    }
  }
}

// float8_e4m3fn table rows are dequantized to bfloat16 (sglang output_dtype).
template <typename id_t>
void NgramEmbeddingGatherFp8Cpu(const c10::Float8_e4m3fn* weight, const id_t* ids,
                                at::BFloat16* out, int64_t rows, int64_t head_dim,
                                int64_t vocab_start, int64_t vocab_end, float scale) {
  for (int64_t row = 0; row < rows; ++row) {
    const int64_t id = static_cast<int64_t>(ids[row]);
    at::BFloat16* o = out + row * head_dim;
    if (id < vocab_start || id >= vocab_end) {
      for (int64_t d = 0; d < head_dim; ++d) {
        o[d] = static_cast<at::BFloat16>(0);
      }
      continue;
    }
    const c10::Float8_e4m3fn* w = weight + (id - vocab_start) * head_dim;
    for (int64_t d = 0; d < head_dim; ++d) {
      o[d] = static_cast<at::BFloat16>(static_cast<float>(w[d]) * scale);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: one block per output row (token, head); grid-stride over rows. The
// row is copied with 128-bit vector loads/stores when head_dim is a multiple
// of the vector width and all row starts stay 16-byte aligned.
// ---------------------------------------------------------------------------
template <typename scalar_t, typename id_t, int kThreads>
__global__ void NgramEmbeddingGatherKernel(const scalar_t* __restrict__ weight,
                                           const id_t* __restrict__ ids,
                                           scalar_t* __restrict__ out, int64_t rows,
                                           int64_t head_dim, int64_t vocab_start,
                                           int64_t vocab_end, float scale, bool vectorized) {
  using Traits = RowVecTraits<scalar_t>;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t id = static_cast<int64_t>(ids[row]);
    const bool in_range = id >= vocab_start && id < vocab_end;
    scalar_t* o = out + row * head_dim;
    if (vectorized) {
      const int64_t nvec = head_dim / Traits::kElems;
      auto* ov = reinterpret_cast<typename Traits::Raw*>(o);
      if (!in_range) {
        float zeros[Traits::kElems] = {};
        const typename Traits::Raw zero = Traits::Pack(zeros);
        for (int64_t i = threadIdx.x; i < nvec; i += kThreads) {
          ov[i] = zero;
        }
      } else {
        const scalar_t* w = weight + (id - vocab_start) * head_dim;
        const auto* wv = reinterpret_cast<const typename Traits::Raw*>(w);
        for (int64_t i = threadIdx.x; i < nvec; i += kThreads) {
          float f[Traits::kElems];
          Traits::Unpack(wv[i], f);
#pragma unroll
          for (int k = 0; k < Traits::kElems; ++k) {
            f[k] = f[k] * scale;
          }
          ov[i] = Traits::Pack(f);
        }
      }
    } else if (!in_range) {
      for (int64_t d = threadIdx.x; d < head_dim; d += kThreads) {
        o[d] = static_cast<scalar_t>(0);
      }
    } else {
      const scalar_t* w = weight + (id - vocab_start) * head_dim;
      for (int64_t d = threadIdx.x; d < head_dim; d += kThreads) {
        o[d] = static_cast<scalar_t>(static_cast<float>(w[d]) * scale);
      }
    }
  }
}

int PickThreads(int64_t work) {
  if (work <= 32) return 32;
  if (work <= 64) return 64;
  if (work <= 128) return 128;
  return 256;
}

// float8_e4m3fn device tables: vectorized path loads 8 fp8 bytes (one uint64)
// per thread and writes one 128-bit bf16 vector; scalar path otherwise.
template <typename id_t, int kThreads>
__global__ void NgramEmbeddingGatherFp8Kernel(const c10::Float8_e4m3fn* __restrict__ weight,
                                              const id_t* __restrict__ ids,
                                              at::BFloat16* __restrict__ out, int64_t rows,
                                              int64_t head_dim, int64_t vocab_start,
                                              int64_t vocab_end, float scale, bool vectorized) {
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t id = static_cast<int64_t>(ids[row]);
    const bool in_range = id >= vocab_start && id < vocab_end;
    at::BFloat16* o = out + row * head_dim;
    if (vectorized) {
      const int64_t nvec = head_dim / 8;
      auto* ov = reinterpret_cast<uint4*>(o);
      if (!in_range) {
        float zeros[8] = {};
        const uint4 zero = RowVecTraits<at::BFloat16>::Pack(zeros);
        for (int64_t i = threadIdx.x; i < nvec; i += kThreads) {
          ov[i] = zero;
        }
      } else {
        const c10::Float8_e4m3fn* w = weight + (id - vocab_start) * head_dim;
        const auto* wv = reinterpret_cast<const uint64_t*>(w);
        for (int64_t i = threadIdx.x; i < nvec; i += kThreads) {
          const uint64_t word = wv[i];
          float f[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const uint8_t byte = static_cast<uint8_t>((word >> (8 * k)) & 0xFFu);
            const float v = static_cast<float>(
                c10::Float8_e4m3fn(byte, c10::Float8_e4m3fn::from_bits()));
            f[k] = v * scale;
          }
          ov[i] = RowVecTraits<at::BFloat16>::Pack(f);
        }
      }
    } else if (!in_range) {
      for (int64_t d = threadIdx.x; d < head_dim; d += kThreads) {
        o[d] = static_cast<at::BFloat16>(0);
      }
    } else {
      const c10::Float8_e4m3fn* w = weight + (id - vocab_start) * head_dim;
      for (int64_t d = threadIdx.x; d < head_dim; d += kThreads) {
        o[d] = static_cast<at::BFloat16>(static_cast<float>(w[d]) * scale);
      }
    }
  }
}

template <typename scalar_t, typename id_t>
void LaunchNgramEmbeddingGatherCuda(const scalar_t* weight, const id_t* ids, scalar_t* out,
                                    int64_t rows, int64_t head_dim, int64_t vocab_start,
                                    int64_t vocab_end, float scale, bool allow_vectorized,
                                    cudaStream_t stream) {
  constexpr int kElems = RowVecTraits<scalar_t>::kElems;
  const bool vectorized = allow_vectorized && head_dim % kElems == 0 && IsAligned16(weight) &&
                          IsAligned16(out);
  const int64_t work = vectorized ? head_dim / kElems : head_dim;
  const unsigned int blocks = static_cast<unsigned int>(rows < 65535 ? rows : 65535);
  switch (PickThreads(work)) {
    case 32:
      NgramEmbeddingGatherKernel<scalar_t, id_t, 32><<<blocks, 32, 0, stream>>>(
          weight, ids, out, rows, head_dim, vocab_start, vocab_end, scale, vectorized);
      break;
    case 64:
      NgramEmbeddingGatherKernel<scalar_t, id_t, 64><<<blocks, 64, 0, stream>>>(
          weight, ids, out, rows, head_dim, vocab_start, vocab_end, scale, vectorized);
      break;
    case 128:
      NgramEmbeddingGatherKernel<scalar_t, id_t, 128><<<blocks, 128, 0, stream>>>(
          weight, ids, out, rows, head_dim, vocab_start, vocab_end, scale, vectorized);
      break;
    default:
      NgramEmbeddingGatherKernel<scalar_t, id_t, 256><<<blocks, 256, 0, stream>>>(
          weight, ids, out, rows, head_dim, vocab_start, vocab_end, scale, vectorized);
      break;
  }
}

template <typename id_t>
void LaunchNgramEmbeddingGatherFp8Cuda(const c10::Float8_e4m3fn* weight, const id_t* ids,
                                       at::BFloat16* out, int64_t rows, int64_t head_dim,
                                       int64_t vocab_start, int64_t vocab_end, float scale,
                                       bool vectorized, cudaStream_t stream) {
  const int64_t work = vectorized ? head_dim / 8 : head_dim;
  const unsigned int blocks = static_cast<unsigned int>(rows < 65535 ? rows : 65535);
  switch (PickThreads(work)) {
    case 32:
      NgramEmbeddingGatherFp8Kernel<id_t, 32><<<blocks, 32, 0, stream>>>(
          weight, ids, out, rows, head_dim, vocab_start, vocab_end, scale, vectorized);
      break;
    case 64:
      NgramEmbeddingGatherFp8Kernel<id_t, 64><<<blocks, 64, 0, stream>>>(
          weight, ids, out, rows, head_dim, vocab_start, vocab_end, scale, vectorized);
      break;
    case 128:
      NgramEmbeddingGatherFp8Kernel<id_t, 128><<<blocks, 128, 0, stream>>>(
          weight, ids, out, rows, head_dim, vocab_start, vocab_end, scale, vectorized);
      break;
    default:
      NgramEmbeddingGatherFp8Kernel<id_t, 256><<<blocks, 256, 0, stream>>>(
          weight, ids, out, rows, head_dim, vocab_start, vocab_end, scale, vectorized);
      break;
  }
}

}  // namespace

torch::Tensor NgramEmbeddingGather(const torch::Tensor& weight, const torch::Tensor& ids,
                                   int64_t vocab_start, int64_t vocab_end,
                                   double weight_scale) {
  TORCH_CHECK(weight.is_cpu() || weight.is_cuda(),
              "tinyops.ngram_embedding_gather: weight must be a CPU or CUDA tensor, got device ",
              weight.device());
  const bool is_fp8 = weight.scalar_type() == at::kFloat8_e4m3fn;
  TORCH_CHECK(is_fp8 || weight.scalar_type() == at::kFloat ||
                  weight.scalar_type() == at::kHalf || weight.scalar_type() == at::kBFloat16,
              "tinyops.ngram_embedding_gather: unsupported weight dtype ", weight.scalar_type(),
              " (expected float32, float16, bfloat16 or float8_e4m3fn)");
  TORCH_CHECK(weight.is_contiguous(),
              "tinyops.ngram_embedding_gather: weight must be contiguous");
  TORCH_CHECK(weight.dim() == 2,
              "tinyops.ngram_embedding_gather: weight must be 2-D (num_rows, head_dim), got ",
              weight.sizes());
  TORCH_CHECK(weight.size(1) > 0,
              "tinyops.ngram_embedding_gather: head_dim must be > 0, got ", weight.size(1));
  TORCH_CHECK(ids.is_cpu() || ids.is_cuda(),
              "tinyops.ngram_embedding_gather: ids must be a CPU or CUDA tensor, got device ",
              ids.device());
  // A CPU weight with CUDA ids is an offloaded host table (pinned zero-copy or
  // pageable when the device supports direct pageable access / staging).
  TORCH_CHECK(ids.is_cpu() ? weight.is_cpu() : (weight.is_cpu() || ids.device() == weight.device()),
              "tinyops.ngram_embedding_gather: ids must be on the same device as weight");
  TORCH_CHECK(ids.scalar_type() == at::kLong || ids.scalar_type() == at::kInt,
              "tinyops.ngram_embedding_gather: ids must be int32 or int64, got ",
              ids.scalar_type());
  TORCH_CHECK(ids.is_contiguous(), "tinyops.ngram_embedding_gather: ids must be contiguous");
  TORCH_CHECK(ids.dim() >= 1, "tinyops.ngram_embedding_gather: ids must have at least 1 dimension");
  TORCH_CHECK(ids.size(-1) > 0,
              "tinyops.ngram_embedding_gather: ids last dimension must be > 0");
  TORCH_CHECK(vocab_start >= 0,
              "tinyops.ngram_embedding_gather: vocab_start must be >= 0, got ", vocab_start);
  TORCH_CHECK(vocab_end >= vocab_start,
              "tinyops.ngram_embedding_gather: vocab_end (", vocab_end,
              ") must be >= vocab_start (", vocab_start, ")");
  TORCH_CHECK(vocab_end - vocab_start <= weight.size(0),
              "tinyops.ngram_embedding_gather: shard size (", vocab_end - vocab_start,
              ") exceeds weight rows (", weight.size(0), ")");

  const int64_t heads = ids.size(-1);
  const int64_t head_dim = weight.size(1);
  auto out_sizes = ids.sizes().vec();
  out_sizes.back() = heads * head_dim;
  const auto out_dtype = is_fp8 ? at::kBFloat16 : weight.scalar_type();
  torch::Tensor out = torch::empty(out_sizes, weight.options().dtype(out_dtype).device(ids.device()));
  const int64_t rows = ids.numel();
  if (rows == 0) {
    return out;
  }
  const float scale = static_cast<float>(weight_scale);

  if (ids.is_cpu()) {
    if (is_fp8) {
      const auto* w = reinterpret_cast<const c10::Float8_e4m3fn*>(weight.data_ptr());
      auto* o = reinterpret_cast<at::BFloat16*>(out.data_ptr());
      if (ids.scalar_type() == at::kInt) {
        NgramEmbeddingGatherFp8Cpu<int32_t>(w, ids.data_ptr<int32_t>(), o, rows, head_dim,
                                            vocab_start, vocab_end, scale);
      } else {
        NgramEmbeddingGatherFp8Cpu<int64_t>(w, ids.data_ptr<int64_t>(), o, rows, head_dim,
                                            vocab_start, vocab_end, scale);
      }
    } else {
      AT_DISPATCH_FLOATING_TYPES_AND2(
          at::kHalf, at::kBFloat16, weight.scalar_type(), "ngram_embedding_gather_cpu", [&] {
            if (ids.scalar_type() == at::kInt) {
              NgramEmbeddingGatherCpu<scalar_t, int32_t>(
                  weight.data_ptr<scalar_t>(), ids.data_ptr<int32_t>(), out.data_ptr<scalar_t>(),
                  rows, head_dim, vocab_start, vocab_end, scale);
            } else {
              NgramEmbeddingGatherCpu<scalar_t, int64_t>(
                  weight.data_ptr<scalar_t>(), ids.data_ptr<int64_t>(), out.data_ptr<scalar_t>(),
                  rows, head_dim, vocab_start, vocab_end, scale);
            }
          });
    }
    return out;
  }

  const c10::cuda::CUDAGuard device_guard(ids.device());
  const bool host_weight = weight.is_cpu();
  if (host_weight) {
    bool host_readable = weight.is_pinned();
    if (!host_readable) {
      int pageable = 0;
      const cudaError_t attr_err =
          cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, ids.get_device());
      host_readable = (attr_err == cudaSuccess && pageable != 0);
    }
    TORCH_CHECK(host_readable,
                "tinyops.ngram_embedding_gather: pageable CPU weight cannot be read by a CUDA "
                "kernel on this device; pin the table or call tinyops.ngram_embedding_gather "
                "(which stages pageable tables on the host)");
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (is_fp8) {
    const auto* w = reinterpret_cast<const c10::Float8_e4m3fn*>(weight.data_ptr());
    auto* o = reinterpret_cast<at::BFloat16*>(out.data_ptr());
    const bool vectorized = !host_weight && head_dim % 8 == 0 && IsAligned16(weight.data_ptr()) &&
                            IsAligned16(out.data_ptr());
    if (ids.scalar_type() == at::kInt) {
      LaunchNgramEmbeddingGatherFp8Cuda<int32_t>(w, ids.data_ptr<int32_t>(), o, rows, head_dim,
                                                 vocab_start, vocab_end, scale, vectorized, stream);
    } else {
      LaunchNgramEmbeddingGatherFp8Cuda<int64_t>(w, ids.data_ptr<int64_t>(), o, rows, head_dim,
                                                 vocab_start, vocab_end, scale, vectorized, stream);
    }
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, weight.scalar_type(), "ngram_embedding_gather_cuda", [&] {
          if constexpr (!std::is_same_v<scalar_t, double>) {
            if (ids.scalar_type() == at::kInt) {
              LaunchNgramEmbeddingGatherCuda<scalar_t, int32_t>(
                  weight.data_ptr<scalar_t>(), ids.data_ptr<int32_t>(), out.data_ptr<scalar_t>(),
                  rows, head_dim, vocab_start, vocab_end, scale, !host_weight, stream);
            } else {
              LaunchNgramEmbeddingGatherCuda<scalar_t, int64_t>(
                  weight.data_ptr<scalar_t>(), ids.data_ptr<int64_t>(), out.data_ptr<scalar_t>(),
                  rows, head_dim, vocab_start, vocab_end, scale, !host_weight, stream);
            }
          }
        });
  }
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  return out;
}

}  // namespace tinyops
