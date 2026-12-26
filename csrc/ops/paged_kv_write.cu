/*!
 * \file tinyops/ops/paged_kv_write.cu
 * \brief Batched scatter write of per-layer K/V tokens into paged KV caches.
 *
 * Writes ``ks[i]`` / ``vs[i]`` of shape (T, Hk, D) into
 * ``k_cache[layer_ids[i]]`` / ``v_cache[layer_ids[i]]`` at per-token
 * ``(block_ids[t], offsets[t])`` slots, for every layer in a single kernel
 * launch (up to ``kMaxPagedKvLayers`` layers per launch; larger lists are split
 * into multiple launches). Both K and V are copied by the same kernel.
 */
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include <ATen/Dispatch.h>

#include "tinyops/common.h"
#include "tinyops/convert.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

constexpr int kMaxPagedKvLayers = 32;
constexpr int kPagedKvThreads = 256;

__device__ __forceinline__ int64_t LoadPagedIndex(const void* p, bool is64, int64_t i) {
  if (is64) {
    return static_cast<const int64_t*>(p)[i];
  }
  return static_cast<const int32_t*>(p)[i];
}

inline int64_t ReadPagedIndex(const void* p, bool is64, int64_t i) {
  if (is64) {
    return static_cast<const int64_t*>(p)[i];
  }
  return static_cast<const int32_t*>(p)[i];
}

struct PagedKvWriteParams {
  int64_t num_tokens;
  int64_t layer_stride;
  int num_heads;
  int head_dim;
  int block_size;
  bool ids_are64;
  bool offsets_are64;
  int num_layers;
  int layer_ids[kMaxPagedKvLayers];
  const void* k_src[kMaxPagedKvLayers];
  const void* v_src[kMaxPagedKvLayers];
};

// Flat vector index ``idx`` covers (layer, token, element vector): each thread
// copies one 16-byte vector (or one element in the scalar fallback) of K and V.
template <typename T, bool kVec16>
__global__ void PagedKvWriteKernel(T* __restrict__ k_cache, T* __restrict__ v_cache,
                                   const PagedKvWriteParams p, const void* __restrict__ block_ids,
                                   const void* __restrict__ offsets, int64_t total_vecs) {
  constexpr int kVec = kVec16 ? static_cast<int>(16 / sizeof(T)) : 1;
  const int64_t row_vecs = (static_cast<int64_t>(p.num_heads) * p.head_dim) / kVec;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_vecs; idx += stride) {
    const int64_t tl = idx / row_vecs;
    const int vec = static_cast<int>(idx - tl * row_vecs);
    const int64_t layer = tl / p.num_tokens;
    const int64_t t = tl - layer * p.num_tokens;
    const int64_t phys = LoadPagedIndex(block_ids, p.ids_are64, t);
    const int64_t off = LoadPagedIndex(offsets, p.offsets_are64, t);
    const int elem = vec * kVec;
    const int head = elem / p.head_dim;
    const int d = elem - head * p.head_dim;
    const int64_t dst_off = static_cast<int64_t>(p.layer_ids[layer]) * p.layer_stride +
                            ((phys * p.num_heads + head) * p.block_size + off) * p.head_dim + d;
    const int64_t src_off = t * row_vecs * kVec + elem;
    if constexpr (kVec16) {
      const T* k_src = static_cast<const T*>(p.k_src[layer]) + src_off;
      const T* v_src = static_cast<const T*>(p.v_src[layer]) + src_off;
      *reinterpret_cast<uint4*>(k_cache + dst_off) = *reinterpret_cast<const uint4*>(k_src);
      *reinterpret_cast<uint4*>(v_cache + dst_off) = *reinterpret_cast<const uint4*>(v_src);
    } else {
      k_cache[dst_off] = static_cast<const T*>(p.k_src[layer])[src_off];
      v_cache[dst_off] = static_cast<const T*>(p.v_src[layer])[src_off];
    }
  }
}

template <typename scalar_t>
void PagedKvWriteCpu(const torch::Tensor& k_cache, const torch::Tensor& v_cache,
                     const std::vector<torch::Tensor>& ks, const std::vector<torch::Tensor>& vs,
                     const std::vector<int64_t>& layer_ids, const torch::Tensor& block_ids,
                     const torch::Tensor& offsets) {
  const int64_t num_blocks = k_cache.size(1);
  const int64_t num_heads = k_cache.size(2);
  const int64_t block_size = k_cache.size(3);
  const int64_t head_dim = k_cache.size(4);
  const int64_t num_tokens = ks[0].size(0);
  const bool ids64 = block_ids.scalar_type() == at::kLong;
  const bool offs64 = offsets.scalar_type() == at::kLong;
  const void* ids_ptr = block_ids.data_ptr();
  const void* offs_ptr = offsets.data_ptr();
  const int64_t layer_stride = num_blocks * num_heads * block_size * head_dim;
  const size_t row_bytes = static_cast<size_t>(head_dim) * sizeof(scalar_t);
  scalar_t* kc = k_cache.data_ptr<scalar_t>();
  scalar_t* vc = v_cache.data_ptr<scalar_t>();
  for (size_t i = 0; i < ks.size(); ++i) {
    const scalar_t* kp = ks[i].data_ptr<scalar_t>();
    const scalar_t* vp = vs[i].data_ptr<scalar_t>();
    scalar_t* kc_layer = kc + layer_ids[i] * layer_stride;
    scalar_t* vc_layer = vc + layer_ids[i] * layer_stride;
    for (int64_t t = 0; t < num_tokens; ++t) {
      const int64_t phys = ReadPagedIndex(ids_ptr, ids64, t);
      const int64_t off = ReadPagedIndex(offs_ptr, offs64, t);
      TORCH_CHECK(phys >= 0 && phys < num_blocks, "tinyops.paged_kv_write: block id ", phys,
                  " out of range [0, ", num_blocks, ")");
      TORCH_CHECK(off >= 0 && off < block_size, "tinyops.paged_kv_write: offset ", off,
                  " out of range [0, ", block_size, ")");
      for (int64_t h = 0; h < num_heads; ++h) {
        const int64_t dst = ((phys * num_heads + h) * block_size + off) * head_dim;
        const int64_t src = (t * num_heads + h) * head_dim;
        std::memcpy(kc_layer + dst, kp + src, row_bytes);
        std::memcpy(vc_layer + dst, vp + src, row_bytes);
      }
    }
  }
}

template <typename T>
void LaunchPagedKvWriteCuda(const torch::Tensor& k_cache, const torch::Tensor& v_cache,
                            const std::vector<torch::Tensor>& ks,
                            const std::vector<torch::Tensor>& vs,
                            const std::vector<int64_t>& layer_ids, const torch::Tensor& block_ids,
                            const torch::Tensor& offsets, cudaStream_t stream) {
  const int64_t num_blocks = k_cache.size(1);
  const int64_t num_heads = k_cache.size(2);
  const int64_t block_size = k_cache.size(3);
  const int64_t head_dim = k_cache.size(4);
  const int64_t num_tokens = ks[0].size(0);
  const int64_t layer_stride = num_blocks * num_heads * block_size * head_dim;
  constexpr int kVec16 = static_cast<int>(16 / sizeof(T));
  bool vec16 = head_dim % kVec16 == 0 && IsAligned16(k_cache.data_ptr()) &&
               IsAligned16(v_cache.data_ptr());
  for (size_t i = 0; i < ks.size() && vec16; ++i) {
    vec16 = IsAligned16(ks[i].data_ptr()) && IsAligned16(vs[i].data_ptr());
  }
  const int64_t row_elems = num_heads * head_dim;
  const int64_t total_layers = static_cast<int64_t>(ks.size());
  T* kc = reinterpret_cast<T*>(k_cache.data_ptr());
  T* vc = reinterpret_cast<T*>(v_cache.data_ptr());
  for (int64_t base = 0; base < total_layers; base += kMaxPagedKvLayers) {
    const int count =
        static_cast<int>(std::min<int64_t>(kMaxPagedKvLayers, total_layers - base));
    PagedKvWriteParams p{};
    p.num_tokens = num_tokens;
    p.layer_stride = layer_stride;
    p.num_heads = static_cast<int>(num_heads);
    p.head_dim = static_cast<int>(head_dim);
    p.block_size = static_cast<int>(block_size);
    p.ids_are64 = block_ids.scalar_type() == at::kLong;
    p.offsets_are64 = offsets.scalar_type() == at::kLong;
    p.num_layers = count;
    for (int j = 0; j < count; ++j) {
      const size_t i = static_cast<size_t>(base + j);
      p.layer_ids[j] = static_cast<int>(layer_ids[i]);
      p.k_src[j] = ks[i].data_ptr();
      p.v_src[j] = vs[i].data_ptr();
    }
    const int64_t total_vecs = static_cast<int64_t>(count) * num_tokens * (row_elems / (vec16 ? kVec16 : 1));
    const unsigned int grid = NumBlocks(total_vecs, kPagedKvThreads);
    if (vec16) {
      PagedKvWriteKernel<T, true><<<grid, kPagedKvThreads, 0, stream>>>(
          kc, vc, p, block_ids.data_ptr(), offsets.data_ptr(), total_vecs);
    } else {
      PagedKvWriteKernel<T, false><<<grid, kPagedKvThreads, 0, stream>>>(
          kc, vc, p, block_ids.data_ptr(), offsets.data_ptr(), total_vecs);
    }
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  }
}

}  // namespace

void PagedKvWrite(const torch::Tensor& k_cache, const torch::Tensor& v_cache,
                  const std::vector<torch::Tensor>& ks, const std::vector<torch::Tensor>& vs,
                  const std::vector<int64_t>& layer_ids, const torch::Tensor& block_ids,
                  const torch::Tensor& offsets) {
  TORCH_CHECK(k_cache.dim() == 5 && v_cache.dim() == 5,
              "tinyops.paged_kv_write: k_cache / v_cache must be 5-D "
              "(num_layers, num_blocks, Hk, block_size, D), got ",
              k_cache.sizes(), " and ", v_cache.sizes());
  TORCH_CHECK(k_cache.sizes() == v_cache.sizes(),
              "tinyops.paged_kv_write: k_cache and v_cache must have the same shape, got ",
              k_cache.sizes(), " vs ", v_cache.sizes());
  const auto dtype = k_cache.scalar_type();
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16,
              "tinyops.paged_kv_write: dtype must be float32, float16 or bfloat16");
  TORCH_CHECK(v_cache.scalar_type() == dtype,
              "tinyops.paged_kv_write: k_cache and v_cache must have the same dtype");
  TORCH_CHECK(k_cache.device() == v_cache.device(),
              "tinyops.paged_kv_write: k_cache and v_cache must be on the same device");
  TORCH_CHECK(k_cache.is_cpu() || k_cache.is_cuda(),
              "tinyops.paged_kv_write: expected a CPU or CUDA tensor, got device ",
              k_cache.device());
  TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(),
              "tinyops.paged_kv_write: k_cache and v_cache must be contiguous");
  TORCH_CHECK(ks.size() == vs.size() && ks.size() == layer_ids.size(),
              "tinyops.paged_kv_write: ks, vs and layer_ids must have the same length, got ",
              ks.size(), ", ", vs.size(), " and ", layer_ids.size());
  if (ks.empty()) {
    return;
  }
  const int64_t num_cache_layers = k_cache.size(0);
  const int64_t num_blocks = k_cache.size(1);
  const int64_t num_heads = k_cache.size(2);
  const int64_t block_size = k_cache.size(3);
  const int64_t head_dim = k_cache.size(4);
  TORCH_CHECK(num_blocks > 0 && num_heads > 0 && block_size > 0 && head_dim > 0,
              "tinyops.paged_kv_write: cache dimensions must be positive, got ", k_cache.sizes());
  const int64_t num_tokens = ks[0].dim() == 3 ? ks[0].size(0) : -1;
  for (size_t i = 0; i < ks.size(); ++i) {
    TORCH_CHECK(layer_ids[i] >= 0 && layer_ids[i] < num_cache_layers,
                "tinyops.paged_kv_write: layer id ", layer_ids[i], " out of range [0, ",
                num_cache_layers, ")");
    for (const torch::Tensor* t : {&ks[i], &vs[i]}) {
      TORCH_CHECK(t->dim() == 3, "tinyops.paged_kv_write: ks / vs must be 3-D (T, Hk, D), got ",
                  t->sizes());
      TORCH_CHECK(t->size(0) == num_tokens && t->size(1) == num_heads &&
                      t->size(2) == head_dim,
                  "tinyops.paged_kv_write: ks / vs must have shape (", num_tokens, ", ", num_heads,
                  ", ", head_dim, "), got ", t->sizes());
      TORCH_CHECK(t->scalar_type() == dtype,
                  "tinyops.paged_kv_write: ks / vs must have the same dtype as the cache");
      TORCH_CHECK(t->device() == k_cache.device(),
                  "tinyops.paged_kv_write: ks / vs must be on the same device as the cache");
      TORCH_CHECK(t->is_contiguous(), "tinyops.paged_kv_write: ks / vs must be contiguous");
    }
  }
  for (const torch::Tensor* idx : {&block_ids, &offsets}) {
    TORCH_CHECK(idx->dim() == 1 && idx->size(0) == num_tokens,
                "tinyops.paged_kv_write: block_ids / offsets must be 1-D (", num_tokens,
                ",), got ", idx->sizes());
    TORCH_CHECK(idx->scalar_type() == at::kInt || idx->scalar_type() == at::kLong,
                "tinyops.paged_kv_write: block_ids / offsets must be int32 or int64");
    TORCH_CHECK(idx->device() == k_cache.device(),
                "tinyops.paged_kv_write: block_ids / offsets must be on the same device as the cache");
    TORCH_CHECK(idx->is_contiguous(), "tinyops.paged_kv_write: block_ids / offsets must be contiguous");
  }
  if (num_tokens == 0) {
    return;
  }
  if (k_cache.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "paged_kv_write_cpu", [&] {
      PagedKvWriteCpu<scalar_t>(k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets);
    });
    return;
  }
  c10::cuda::CUDAGuard guard(k_cache.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "paged_kv_write_cuda", [&] {
    using raw_t = typename DeviceType<scalar_t>::Type;
    LaunchPagedKvWriteCuda<raw_t>(k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets, stream);
  });
}

}  // namespace tinyops
