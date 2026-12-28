/*!
 * \file tinyops/ops/paged_kv_cache.cu
 * \brief FlashInfer-compatible ``append_paged_kv_cache`` and SGLang/vLLM-compatible
 *        ``reshape_and_cache_flash`` paged KV cache writes.
 */
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/convert.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

__device__ __forceinline__ int64_t LoadIndex(const void* p, bool is64, int64_t i) {
  if (is64) {
    return static_cast<const int64_t*>(p)[i];
  }
  return static_cast<const int32_t*>(p)[i];
}

inline int64_t ReadIndex(const void* p, bool is64, int64_t i) {
  if (is64) {
    return static_cast<const int64_t*>(p)[i];
  }
  return static_cast<const int32_t*>(p)[i];
}

// ---------------------------------------------------------------------------
// append_paged_kv_cache (flashinfer semantics)
// ---------------------------------------------------------------------------
struct AppendKvParams {
  int64_t num_heads;
  int64_t head_dim;
  int64_t page_size;
  int64_t page_stride;
  int64_t head_stride;
  int64_t token_stride;
  bool batch64;
  bool pos64;
  bool kv_indices64;
  bool kv_indptr64;
};

template <typename T, bool kVec16>
__global__ void AppendPagedKvCacheKernel(T* __restrict__ k_cache, T* __restrict__ v_cache,
                                         const T* __restrict__ append_key,
                                         const T* __restrict__ append_value,
                                         const void* __restrict__ batch_indices,
                                         const void* __restrict__ positions,
                                         const void* __restrict__ kv_indices,
                                         const void* __restrict__ kv_indptr,
                                         const AppendKvParams p, int64_t nnz) {
  constexpr int kVec = kVec16 ? static_cast<int>(16 / sizeof(T)) : 1;
  const int64_t row_elems = p.num_heads * p.head_dim;
  const int64_t row_vecs = row_elems / kVec;
  const int64_t total = nnz * row_vecs;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t i = idx / row_vecs;
    const int64_t vec = idx - i * row_vecs;
    const int64_t b = LoadIndex(batch_indices, p.batch64, i);
    const int64_t pos = LoadIndex(positions, p.pos64, i);
    const int64_t page_offset = pos / p.page_size;
    const int64_t entry = pos - page_offset * p.page_size;
    const int64_t page_iter = LoadIndex(kv_indptr, p.kv_indptr64, b) + page_offset;
    const int64_t phys = LoadIndex(kv_indices, p.kv_indices64, page_iter);
    const int64_t elem = vec * kVec;
    const int64_t head = elem / p.head_dim;
    const int64_t d = elem - head * p.head_dim;
    const int64_t dst =
        phys * p.page_stride + head * p.head_stride + entry * p.token_stride + d;
    const int64_t src = i * row_elems + elem;
    if constexpr (kVec16) {
      *reinterpret_cast<uint4*>(k_cache + dst) = *reinterpret_cast<const uint4*>(append_key + src);
      *reinterpret_cast<uint4*>(v_cache + dst) =
          *reinterpret_cast<const uint4*>(append_value + src);
    } else {
      k_cache[dst] = append_key[src];
      v_cache[dst] = append_value[src];
    }
  }
}

template <typename T>
void AppendPagedKvCacheCpu(const T* append_key, const T* append_value,
                           const void* batch_indices, bool batch64, const void* positions,
                           bool pos64, T* k_cache, T* v_cache, const void* kv_indices,
                           bool kv_indices64, const void* kv_indptr, bool kv_indptr64,
                           int64_t nnz, const AppendKvParams& p, int64_t num_pages,
                           int64_t batch_size, int64_t kv_num_pages) {
  const size_t row_bytes = static_cast<size_t>(p.head_dim) * sizeof(T);
  for (int64_t i = 0; i < nnz; ++i) {
    const int64_t b = ReadIndex(batch_indices, batch64, i);
    const int64_t pos = ReadIndex(positions, pos64, i);
    TORCH_CHECK(b >= 0 && b < batch_size, "tinyops.append_paged_kv_cache: batch index ", b,
                " out of range [0, ", batch_size, ")");
    TORCH_CHECK(pos >= 0, "tinyops.append_paged_kv_cache: position ", pos, " must be >= 0");
    const int64_t page_offset = pos / p.page_size;
    const int64_t entry = pos - page_offset * p.page_size;
    const int64_t page_iter = ReadIndex(kv_indptr, kv_indptr64, b) + page_offset;
    TORCH_CHECK(page_iter >= 0 && page_iter < kv_num_pages,
                "tinyops.append_paged_kv_cache: page iterator ", page_iter,
                " out of range [0, ", kv_num_pages, ")");
    const int64_t phys = ReadIndex(kv_indices, kv_indices64, page_iter);
    TORCH_CHECK(phys >= 0 && phys < num_pages, "tinyops.append_paged_kv_cache: physical page ",
                phys, " out of range [0, ", num_pages, ")");
    for (int64_t h = 0; h < p.num_heads; ++h) {
      const int64_t dst = phys * p.page_stride + h * p.head_stride + entry * p.token_stride;
      const int64_t src = (i * p.num_heads + h) * p.head_dim;
      std::memcpy(k_cache + dst, append_key + src, row_bytes);
      std::memcpy(v_cache + dst, append_value + src, row_bytes);
    }
  }
}

// ---------------------------------------------------------------------------
// reshape_and_cache_flash (sglang / vLLM semantics)
// ---------------------------------------------------------------------------
struct FlashKvParams {
  int64_t num_heads;
  int64_t head_dim;
  int64_t block_size;
  int64_t block_stride;
  int64_t token_stride;
  int64_t head_stride;
  bool slot64;
  bool swa64;
  bool has_swa;
  float k_scale;
  float v_scale;
  int64_t swa_num_slots;
};

template <typename T, typename TCache>
__device__ __forceinline__ void StoreFlashKv(TCache* dst, T src, float scale) {
  if constexpr (std::is_same_v<T, TCache>) {
    if (scale == 1.0f) {
      *dst = src;
      return;
    }
    *dst = ScalarConv<T>::FromFloat(ScalarConv<T>::ToFloat(src) / scale);
  } else {
    *dst = c10::Float8_e4m3fn(ScalarConv<T>::ToFloat(src) / scale);
  }
}

template <typename T, typename TCache, bool kVec16>
__global__ void ReshapeAndCacheFlashKernel(const T* __restrict__ key,
                                           const T* __restrict__ value,
                                           TCache* __restrict__ k_cache,
                                           TCache* __restrict__ v_cache,
                                           const void* __restrict__ slot_mapping,
                                           const void* __restrict__ swa_slot_mapping,
                                           const FlashKvParams p, int64_t num_tokens) {
  constexpr int kVec = kVec16 ? static_cast<int>(16 / sizeof(T)) : 1;
  const int64_t row_elems = p.num_heads * p.head_dim;
  const int64_t row_vecs = row_elems / kVec;
  const int64_t total = num_tokens * row_vecs;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t t = idx / row_vecs;
    const int64_t vec = idx - t * row_vecs;
    int64_t slot = LoadIndex(slot_mapping, p.slot64, t);
    if (p.has_swa) {
      if (slot < 0) {
        continue;
      }
      slot = LoadIndex(swa_slot_mapping, p.swa64, slot);
    }
    if (slot < 0) {
      continue;
    }
    const int64_t block = slot / p.block_size;
    const int64_t entry = slot - block * p.block_size;
    const int64_t elem = vec * kVec;
    const int64_t head = elem / p.head_dim;
    const int64_t d = elem - head * p.head_dim;
    const int64_t dst =
        block * p.block_stride + entry * p.token_stride + head * p.head_stride + d;
    const int64_t src = t * row_elems + elem;
    if constexpr (kVec16) {
      if constexpr (std::is_same_v<T, TCache>) {
        *reinterpret_cast<uint4*>(k_cache + dst) = *reinterpret_cast<const uint4*>(key + src);
        *reinterpret_cast<uint4*>(v_cache + dst) = *reinterpret_cast<const uint4*>(value + src);
      }
    } else {
      for (int j = 0; j < kVec; ++j) {
        StoreFlashKv(k_cache + dst + j, key[src + j], p.k_scale);
        StoreFlashKv(v_cache + dst + j, value[src + j], p.v_scale);
      }
    }
  }
}

template <typename T, typename TCache>
void ReshapeAndCacheFlashCpu(const T* key, const T* value, TCache* k_cache, TCache* v_cache,
                             const void* slot_mapping, const void* swa_slot_mapping,
                             const FlashKvParams& p, int64_t num_tokens, int64_t num_blocks) {
  for (int64_t t = 0; t < num_tokens; ++t) {
    int64_t slot = ReadIndex(slot_mapping, p.slot64, t);
    if (p.has_swa) {
      if (slot < 0) {
        continue;
      }
      TORCH_CHECK(slot < p.swa_num_slots, "tinyops.reshape_and_cache_flash: slot ", slot,
                  " out of range [0, ", p.swa_num_slots, ")");
      slot = ReadIndex(swa_slot_mapping, p.swa64, slot);
    }
    if (slot < 0) {
      continue;
    }
    const int64_t block = slot / p.block_size;
    const int64_t entry = slot - block * p.block_size;
    TORCH_CHECK(block >= 0 && block < num_blocks,
                "tinyops.reshape_and_cache_flash: block ", block, " out of range [0, ", num_blocks,
                ")");
    for (int64_t h = 0; h < p.num_heads; ++h) {
      const int64_t dst =
          block * p.block_stride + entry * p.token_stride + h * p.head_stride;
      const int64_t src = (t * p.num_heads + h) * p.head_dim;
      for (int64_t d = 0; d < p.head_dim; ++d) {
        if constexpr (std::is_same_v<T, TCache>) {
          if (p.k_scale == 1.0f && p.v_scale == 1.0f) {
            k_cache[dst + d] = key[src + d];
            v_cache[dst + d] = value[src + d];
          } else {
            k_cache[dst + d] = static_cast<TCache>(
                static_cast<float>(key[src + d]) / p.k_scale);
            v_cache[dst + d] = static_cast<TCache>(
                static_cast<float>(value[src + d]) / p.v_scale);
          }
        } else {
          k_cache[dst + d] =
              static_cast<TCache>(static_cast<float>(key[src + d]) / p.k_scale);
          v_cache[dst + d] =
              static_cast<TCache>(static_cast<float>(value[src + d]) / p.v_scale);
        }
      }
    }
  }
}

}  // namespace

void AppendPagedKvCache(const torch::Tensor& append_key, const torch::Tensor& append_value,
                        const torch::Tensor& batch_indices, const torch::Tensor& positions,
                        const torch::Tensor& k_cache, const torch::Tensor& v_cache,
                        const torch::Tensor& kv_indices, const torch::Tensor& kv_indptr,
                        const torch::Tensor& kv_last_page_len, int64_t kv_layout) {
  const char* op = "tinyops.append_paged_kv_cache";
  TORCH_CHECK(kv_layout == 0 || kv_layout == 1, op,
              ": kv_layout must be 0 (NHD) or 1 (HND), got ", kv_layout);
  TORCH_CHECK(k_cache.is_cpu() || k_cache.is_cuda(), op,
              ": expected a CPU or CUDA tensor, got device ", k_cache.device());
  TORCH_CHECK(k_cache.device() == v_cache.device() && k_cache.device() == append_key.device() &&
                  k_cache.device() == append_value.device() &&
                  k_cache.device() == batch_indices.device() &&
                  k_cache.device() == positions.device() &&
                  k_cache.device() == kv_indices.device() &&
                  k_cache.device() == kv_indptr.device() &&
                  k_cache.device() == kv_last_page_len.device(),
              op, ": all tensors must be on the same device");
  const auto dtype = k_cache.scalar_type();
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16, op,
              ": dtype must be float32, float16 or bfloat16, got ", dtype);
  TORCH_CHECK(v_cache.scalar_type() == dtype && append_key.scalar_type() == dtype &&
                  append_value.scalar_type() == dtype,
              op, ": append_key / append_value / v_cache must have the same dtype as k_cache");
  TORCH_CHECK(k_cache.dim() == 4 && v_cache.dim() == 4, op,
              ": k_cache / v_cache must be 4-D, got dims ", k_cache.dim(), " and ", v_cache.dim());
  TORCH_CHECK(k_cache.sizes() == v_cache.sizes(), op,
              ": k_cache and v_cache must have the same shape, got ", k_cache.sizes(), " and ",
              v_cache.sizes());
  TORCH_CHECK(k_cache.strides() == v_cache.strides(), op,
              ": k_cache and v_cache must have the same strides, got ", k_cache.strides(), " and ",
              v_cache.strides());
  TORCH_CHECK(k_cache.stride(3) == 1, op, ": cache last dimension must be contiguous, got stride ",
              k_cache.stride(3));
  const int64_t num_pages = k_cache.size(0);
  const int64_t page_size = kv_layout == 0 ? k_cache.size(1) : k_cache.size(2);
  const int64_t num_heads = kv_layout == 0 ? k_cache.size(2) : k_cache.size(1);
  const int64_t head_dim = k_cache.size(3);
  TORCH_CHECK(num_pages > 0 && page_size > 0 && num_heads > 0 && head_dim > 0, op,
              ": cache dimensions must be positive, got ", k_cache.sizes());
  TORCH_CHECK(append_key.dim() == 3 && append_value.dim() == 3, op,
              ": append_key / append_value must be 3-D (nnz, H, D), got dims ", append_key.dim(),
              " and ", append_value.dim());
  TORCH_CHECK(append_key.sizes() == append_value.sizes(), op,
              ": append_key and append_value must have the same shape, got ",
              append_key.sizes(), " and ", append_value.sizes());
  const int64_t nnz = append_key.size(0);
  TORCH_CHECK(append_key.size(1) == num_heads && append_key.size(2) == head_dim, op,
              ": append_key must have shape (", nnz, ", ", num_heads, ", ", head_dim, "), got ",
              append_key.sizes());
  TORCH_CHECK(append_key.is_contiguous() && append_value.is_contiguous(), op,
              ": append_key / append_value must be contiguous");
  for (const torch::Tensor* idx :
       {&batch_indices, &positions, &kv_indices, &kv_indptr, &kv_last_page_len}) {
    TORCH_CHECK(idx->dim() == 1, op, ": index tensors must be 1-D, got shape ", idx->sizes());
    TORCH_CHECK(idx->scalar_type() == at::kInt || idx->scalar_type() == at::kLong, op,
                ": index tensors must be int32 or int64, got ", idx->scalar_type());
    TORCH_CHECK(idx->is_contiguous(), op, ": index tensors must be contiguous");
  }
  TORCH_CHECK(batch_indices.size(0) == nnz && positions.size(0) == nnz, op,
              ": batch_indices / positions must have shape (", nnz, ",), got ",
              batch_indices.sizes(), " and ", positions.sizes());
  const int64_t batch_size = kv_last_page_len.size(0);
  TORCH_CHECK(kv_indptr.size(0) == batch_size + 1, op, ": kv_indptr must have shape (",
              batch_size + 1, ",), got ", kv_indptr.sizes());
  if (nnz == 0) {
    return;
  }
  AppendKvParams p{};
  p.num_heads = num_heads;
  p.head_dim = head_dim;
  p.page_size = page_size;
  p.page_stride = k_cache.stride(0);
  p.head_stride = kv_layout == 0 ? k_cache.stride(2) : k_cache.stride(1);
  p.token_stride = kv_layout == 0 ? k_cache.stride(1) : k_cache.stride(2);
  p.batch64 = batch_indices.scalar_type() == at::kLong;
  p.pos64 = positions.scalar_type() == at::kLong;
  p.kv_indices64 = kv_indices.scalar_type() == at::kLong;
  p.kv_indptr64 = kv_indptr.scalar_type() == at::kLong;
  const int64_t kv_num_pages = kv_indices.size(0);
  if (k_cache.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "append_paged_kv_cache_cpu",
                                    [&] {
                                      AppendPagedKvCacheCpu<scalar_t>(
                                          append_key.data_ptr<scalar_t>(),
                                          append_value.data_ptr<scalar_t>(),
                                          batch_indices.data_ptr(), p.batch64,
                                          positions.data_ptr(), p.pos64,
                                          k_cache.data_ptr<scalar_t>(),
                                          v_cache.data_ptr<scalar_t>(), kv_indices.data_ptr(),
                                          p.kv_indices64, kv_indptr.data_ptr(), p.kv_indptr64,
                                          nnz, p, num_pages, batch_size, kv_num_pages);
                                    });
    return;
  }
  const c10::cuda::CUDAGuard guard(k_cache.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "append_paged_kv_cache_cuda",
                                  [&] {
                                    using raw_t = typename DeviceType<scalar_t>::Type;
                                    constexpr int kVec = static_cast<int>(16 / sizeof(raw_t));
                                    const int64_t row_elems = num_heads * head_dim;
                                    const bool vec16 =
                                        head_dim % kVec == 0 && row_elems % kVec == 0 &&
                                        p.page_stride % kVec == 0 &&
                                        p.head_stride % kVec == 0 &&
                                        p.token_stride % kVec == 0 &&
                                        IsAligned16(k_cache.data_ptr()) &&
                                        IsAligned16(v_cache.data_ptr()) &&
                                        IsAligned16(append_key.data_ptr()) &&
                                        IsAligned16(append_value.data_ptr());
                                    const int64_t total_vecs =
                                        nnz * (row_elems / (vec16 ? kVec : 1));
                                    const unsigned int grid = NumBlocks(total_vecs);
                                    if (vec16) {
                                      AppendPagedKvCacheKernel<raw_t, true>
                                          <<<grid, kThreadsPerBlock, 0, stream>>>(
                                              reinterpret_cast<raw_t*>(k_cache.data_ptr()),
                                              reinterpret_cast<raw_t*>(v_cache.data_ptr()),
                                              reinterpret_cast<const raw_t*>(
                                                  append_key.data_ptr()),
                                              reinterpret_cast<const raw_t*>(
                                                  append_value.data_ptr()),
                                              batch_indices.data_ptr(), positions.data_ptr(),
                                              kv_indices.data_ptr(), kv_indptr.data_ptr(), p,
                                              nnz);
                                    } else {
                                      AppendPagedKvCacheKernel<raw_t, false>
                                          <<<grid, kThreadsPerBlock, 0, stream>>>(
                                              reinterpret_cast<raw_t*>(k_cache.data_ptr()),
                                              reinterpret_cast<raw_t*>(v_cache.data_ptr()),
                                              reinterpret_cast<const raw_t*>(
                                                  append_key.data_ptr()),
                                              reinterpret_cast<const raw_t*>(
                                                  append_value.data_ptr()),
                                              batch_indices.data_ptr(), positions.data_ptr(),
                                              kv_indices.data_ptr(), kv_indptr.data_ptr(), p,
                                              nnz);
                                    }
                                    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
                                  });
}

void ReshapeAndCacheFlash(const torch::Tensor& key, const torch::Tensor& value,
                          const torch::Tensor& key_cache, const torch::Tensor& value_cache,
                          const torch::Tensor& slot_mapping,
                          const std::optional<torch::Tensor>& swa_slot_mapping, double k_scale,
                          double v_scale) {
  const char* op = "tinyops.reshape_and_cache_flash";
  TORCH_CHECK(key.is_cpu() || key.is_cuda(), op, ": expected a CPU or CUDA tensor, got device ",
              key.device());
  TORCH_CHECK(key.device() == value.device() && key.device() == key_cache.device() &&
                  key.device() == value_cache.device() &&
                  key.device() == slot_mapping.device(),
              op, ": all tensors must be on the same device");
  const auto dtype = key.scalar_type();
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16, op,
              ": key / value must be float32, float16 or bfloat16, got ", dtype);
  TORCH_CHECK(value.scalar_type() == dtype, op,
              ": key and value must have the same dtype, got ", dtype, " and ",
              value.scalar_type());
  TORCH_CHECK(key_cache.scalar_type() == value_cache.scalar_type(), op,
              ": key_cache and value_cache must have the same dtype, got ",
              key_cache.scalar_type(), " and ", value_cache.scalar_type());
  const auto cache_dtype = key_cache.scalar_type();
  TORCH_CHECK(cache_dtype == dtype || cache_dtype == at::kFloat8_e4m3fn, op,
              ": cache dtype must match key/value or be float8_e4m3fn, got ", cache_dtype);
  TORCH_CHECK(k_scale > 0.0 && v_scale > 0.0, op, ": k_scale / v_scale must be positive");
  TORCH_CHECK(key.dim() == 3 && value.dim() == 3, op,
              ": key / value must be 3-D (T, H, D), got dims ", key.dim(), " and ", value.dim());
  TORCH_CHECK(key.sizes() == value.sizes(), op,
              ": key and value must have the same shape, got ", key.sizes(), " and ",
              value.sizes());
  TORCH_CHECK(key.is_contiguous() && value.is_contiguous(), op,
              ": key / value must be contiguous");
  const int64_t num_tokens = key.size(0);
  const int64_t num_heads = key.size(1);
  const int64_t head_dim = key.size(2);
  TORCH_CHECK(num_heads > 0 && head_dim > 0, op, ": H and D must be > 0");
  TORCH_CHECK(key_cache.dim() == 4 && value_cache.dim() == 4, op,
              ": key_cache / value_cache must be 4-D (num_blocks, block_size, H, D), got dims ",
              key_cache.dim(), " and ", value_cache.dim());
  TORCH_CHECK(key_cache.sizes() == value_cache.sizes(), op,
              ": key_cache and value_cache must have the same shape, got ", key_cache.sizes(),
              " and ", value_cache.sizes());
  TORCH_CHECK(key_cache.strides() == value_cache.strides(), op,
              ": key_cache and value_cache must have the same strides, got ",
              key_cache.strides(), " and ", value_cache.strides());
  const int64_t num_blocks = key_cache.size(0);
  const int64_t block_size = key_cache.size(1);
  TORCH_CHECK(num_blocks > 0 && block_size > 0, op, ": cache dimensions must be positive");
  TORCH_CHECK(key_cache.size(2) == num_heads && key_cache.size(3) == head_dim, op,
              ": key_cache must have shape (", num_blocks, ", ", block_size, ", ", num_heads,
              ", ", head_dim, "), got ", key_cache.sizes());
  TORCH_CHECK(key_cache.stride(3) == 1, op,
              ": cache last dimension must be contiguous, got stride ", key_cache.stride(3));
  TORCH_CHECK(slot_mapping.dim() == 1 && slot_mapping.size(0) == num_tokens, op,
              ": slot_mapping must have shape (", num_tokens, ",), got ", slot_mapping.sizes());
  TORCH_CHECK(slot_mapping.scalar_type() == at::kInt || slot_mapping.scalar_type() == at::kLong,
              op, ": slot_mapping must be int32 or int64, got ", slot_mapping.scalar_type());
  TORCH_CHECK(slot_mapping.is_contiguous(), op, ": slot_mapping must be contiguous");
  FlashKvParams p{};
  p.num_heads = num_heads;
  p.head_dim = head_dim;
  p.block_size = block_size;
  p.block_stride = key_cache.stride(0);
  p.token_stride = key_cache.stride(1);
  p.head_stride = key_cache.stride(2);
  p.slot64 = slot_mapping.scalar_type() == at::kLong;
  p.k_scale = static_cast<float>(k_scale);
  p.v_scale = static_cast<float>(v_scale);
  const void* swa_ptr = nullptr;
  if (swa_slot_mapping.has_value() && swa_slot_mapping->defined()) {
    const auto& swa = *swa_slot_mapping;
    TORCH_CHECK(swa.dim() == 1, op, ": swa_slot_mapping must be 1-D, got shape ", swa.sizes());
    TORCH_CHECK(swa.scalar_type() == at::kInt || swa.scalar_type() == at::kLong, op,
                ": swa_slot_mapping must be int32 or int64, got ", swa.scalar_type());
    TORCH_CHECK(swa.is_contiguous(), op, ": swa_slot_mapping must be contiguous");
    TORCH_CHECK(swa.device() == key.device(), op,
                ": swa_slot_mapping must be on the same device as key");
    p.has_swa = true;
    p.swa64 = swa.scalar_type() == at::kLong;
    p.swa_num_slots = swa.size(0);
    swa_ptr = swa.data_ptr();
  }
  if (num_tokens == 0) {
    return;
  }
  if (key.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "reshape_and_cache_flash_cpu",
                                    [&] {
                                      if (cache_dtype == at::kFloat8_e4m3fn) {
                                        ReshapeAndCacheFlashCpu<scalar_t, c10::Float8_e4m3fn>(
                                            key.data_ptr<scalar_t>(),
                                            value.data_ptr<scalar_t>(),
                                            key_cache.data_ptr<c10::Float8_e4m3fn>(),
                                            value_cache.data_ptr<c10::Float8_e4m3fn>(),
                                            slot_mapping.data_ptr(), swa_ptr, p, num_tokens,
                                            num_blocks);
                                      } else {
                                        ReshapeAndCacheFlashCpu<scalar_t, scalar_t>(
                                            key.data_ptr<scalar_t>(),
                                            value.data_ptr<scalar_t>(),
                                            key_cache.data_ptr<scalar_t>(),
                                            value_cache.data_ptr<scalar_t>(),
                                            slot_mapping.data_ptr(), swa_ptr, p, num_tokens,
                                            num_blocks);
                                      }
                                    });
    return;
  }
  const c10::cuda::CUDAGuard guard(key.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, dtype, "reshape_and_cache_flash_cuda", [&] {
        using raw_t = typename DeviceType<scalar_t>::Type;
        const int64_t row_elems = num_heads * head_dim;
        if (cache_dtype == at::kFloat8_e4m3fn) {
          const int64_t total = num_tokens * row_elems;
          const unsigned int grid = NumBlocks(total);
          ReshapeAndCacheFlashKernel<raw_t, c10::Float8_e4m3fn, false>
              <<<grid, kThreadsPerBlock, 0, stream>>>(
                  reinterpret_cast<const raw_t*>(key.data_ptr()),
                  reinterpret_cast<const raw_t*>(value.data_ptr()),
                  reinterpret_cast<c10::Float8_e4m3fn*>(key_cache.data_ptr()),
                  reinterpret_cast<c10::Float8_e4m3fn*>(value_cache.data_ptr()),
                  slot_mapping.data_ptr(), swa_ptr, p, num_tokens);
        } else {
          constexpr int kVec = static_cast<int>(16 / sizeof(raw_t));
          const bool vec16 =
              p.k_scale == 1.0f && p.v_scale == 1.0f && head_dim % kVec == 0 &&
              row_elems % kVec == 0 && p.block_stride % kVec == 0 &&
              p.token_stride % kVec == 0 && p.head_stride % kVec == 0 &&
              IsAligned16(key_cache.data_ptr()) && IsAligned16(value_cache.data_ptr()) &&
              IsAligned16(key.data_ptr()) && IsAligned16(value.data_ptr());
          const int64_t total_vecs = num_tokens * (row_elems / (vec16 ? kVec : 1));
          const unsigned int grid = NumBlocks(total_vecs);
          if (vec16) {
            ReshapeAndCacheFlashKernel<raw_t, raw_t, true>
                <<<grid, kThreadsPerBlock, 0, stream>>>(
                    reinterpret_cast<const raw_t*>(key.data_ptr()),
                    reinterpret_cast<const raw_t*>(value.data_ptr()),
                    reinterpret_cast<raw_t*>(key_cache.data_ptr()),
                    reinterpret_cast<raw_t*>(value_cache.data_ptr()),
                    slot_mapping.data_ptr(), swa_ptr, p, num_tokens);
          } else {
            ReshapeAndCacheFlashKernel<raw_t, raw_t, false>
                <<<grid, kThreadsPerBlock, 0, stream>>>(
                    reinterpret_cast<const raw_t*>(key.data_ptr()),
                    reinterpret_cast<const raw_t*>(value.data_ptr()),
                    reinterpret_cast<raw_t*>(key_cache.data_ptr()),
                    reinterpret_cast<raw_t*>(value_cache.data_ptr()),
                    slot_mapping.data_ptr(), swa_ptr, p, num_tokens);
          }
        }
        TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
      });
}

}  // namespace tinyops
