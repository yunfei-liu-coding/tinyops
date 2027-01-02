/*!
 * \file tinyops/ops/fused_qwen4.cu
 * \brief Qwen4 fused operators: QK GemmaRMSNorm+partial M-RoPE+gate, mHC
 * boundary norm+mix, RoPE+QK-norm+paged-KV store, GDN in_proj split, sampler.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

__host__ __device__ __forceinline__ int64_t LoadIdx(const void* ptr, int64_t idx, bool is_i64) {
  if (is_i64) {
    return static_cast<const int64_t*>(ptr)[idx];
  }
  return static_cast<const int32_t*>(ptr)[idx];
}

__host__ __device__ __forceinline__ float WarpReduceSum(float v) {
#ifdef __CUDA_ARCH__
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
#endif
  return v;
}

__host__ __device__ __forceinline__ float RsqrtF(float x) {
#ifdef __CUDA_ARCH__
  return rsqrtf(x);
#else
  return 1.0f / std::sqrt(x);
#endif
}

template <typename T>
__host__ __device__ __forceinline__ float LoadT(const T* p, int64_t i) {
  return static_cast<float>(p[i]);
}

template <typename T>
__host__ __device__ __forceinline__ void StoreT(T* p, int64_t i, float v) {
  p[i] = static_cast<T>(v);
}

template <typename T>
__host__ __device__ __forceinline__ float RoundT(float v) {
  if constexpr (std::is_same_v<T, float>) {
    return v;
  } else {
    return static_cast<float>(static_cast<T>(v));
  }
}

// ---------------------------------------------------------------------------
// fused_qk_gemma_rmsnorm_rope_gate
// ---------------------------------------------------------------------------
template <typename T>
__host__ __device__ __forceinline__ void SyncWarp() {
#ifdef __CUDA_ARCH__
  __syncwarp();
#endif
}

template <typename T>
__host__ __device__ __forceinline__ void NormRopeGemmaHead(
    const T* x, const T* w, const float* cos_sin_cache, const int64_t* pos,
    const void* axis_map, bool map_i64, int64_t head_dim, int64_t rotary_dim, float eps, T* out,
    T* smem_row, int64_t lane, int64_t num_lanes) {
  float ss = 0.0f;
  for (int64_t d = lane; d < head_dim; d += num_lanes) {
    const float xv = LoadT(x, d);
    ss += xv * xv;
  }
  ss = WarpReduceSum(ss);
  const float nf = RsqrtF(ss / static_cast<float>(head_dim) + eps);
  for (int64_t d = lane; d < head_dim; d += num_lanes) {
    const float wf = LoadT(w, d);
    smem_row[d] = static_cast<T>(LoadT(x, d) * nf * (1.0f + wf));
  }
  SyncWarp<T>();
  const int64_t half = rotary_dim / 2;
  for (int64_t d = lane; d < head_dim; d += num_lanes) {
    if (d < rotary_dim) {
      const int64_t p = d < half ? (d + half) : (d - half);
      const int64_t pair = d < half ? d : (d - half);
      const int64_t axis = axis_map != nullptr ? LoadIdx(axis_map, pair, map_i64) : 0;
      const float* cs = cos_sin_cache + pos[axis] * rotary_dim;
      const float c = cs[pair];
      const float s = cs[half + pair];
      const float x1 = LoadT(smem_row, d);
      const float x2 = LoadT(smem_row, p);
      const float val = d < half ? (x1 * c - x2 * s) : (x1 * c + x2 * s);
      StoreT(out, d, val);
    } else {
      out[d] = smem_row[d];
    }
  }
  SyncWarp<T>();
}

template <typename T>
void FusedQkCpu(const T* q_gate, const T* k, const T* q_weight, const T* k_weight,
                const float* cos_sin_cache, const torch::Tensor& positions,
                const torch::Tensor& axis_map_opt, bool has_axis_map, bool has_gate,
                int64_t tokens, int64_t num_q_heads, int64_t num_kv_heads, int64_t head_dim,
                int64_t rotary_dim, float eps, int64_t q_row_stride, int64_t k_row_stride,
                T* q_out, T* k_out, T* gate_out) {
  const bool pos_i64 = positions.scalar_type() == at::kLong;
  const bool pos_2d = positions.dim() == 2;
  const int64_t num_axes = pos_2d ? positions.size(0) : 1;
  const int64_t pos_stride = pos_2d ? positions.stride(0) : 1;
  const bool map_i64 = has_axis_map && axis_map_opt.scalar_type() == at::kLong;
  const int32_t* map_ptr =
      has_axis_map ? reinterpret_cast<const int32_t*>(axis_map_opt.data_ptr()) : nullptr;
  const int64_t q_stride = (has_gate ? 2 : 1) * head_dim;
  std::vector<T> smem(static_cast<size_t>(head_dim));
  for (int64_t t = 0; t < tokens; ++t) {
    int64_t pos[3];
    for (int a = 0; a < 3; ++a) {
      if (pos_2d) {
        const int64_t ax = a < num_axes ? a : 0;
        pos[a] = LoadIdx(positions.data_ptr(), ax * pos_stride + t, pos_i64);
      } else {
        pos[a] = LoadIdx(positions.data_ptr(), t, pos_i64);
      }
    }
    for (int64_t h = 0; h < num_q_heads; ++h) {
      const T* x = q_gate + t * q_row_stride + h * q_stride;
      T* o = q_out + (t * num_q_heads + h) * head_dim;
      // CPU sequential version: compute norm then rope.
      float ss = 0.0f;
      for (int64_t d = 0; d < head_dim; ++d) {
        const float xv = LoadT(x, d);
        ss += xv * xv;
      }
      const float nf = RsqrtF(ss / static_cast<float>(head_dim) + eps);
      for (int64_t d = 0; d < head_dim; ++d) {
        smem[static_cast<size_t>(d)] =
            static_cast<T>(LoadT(x, d) * nf * (1.0f + LoadT(q_weight, d)));
      }
      const int64_t half = rotary_dim / 2;
      for (int64_t d = 0; d < head_dim; ++d) {
        if (d < rotary_dim) {
          const int64_t p = d < half ? (d + half) : (d - half);
          const int64_t pair = d < half ? d : (d - half);
          const int64_t axis = has_axis_map ? LoadIdx(map_ptr, pair, map_i64) : 0;
          const float* cs = cos_sin_cache + pos[axis] * rotary_dim;
          const float c = cs[pair];
          const float s = cs[half + pair];
          const float x1 = LoadT(smem.data(), d);
          const float x2 = LoadT(smem.data(), p);
          StoreT(o, d, d < half ? (x1 * c - x2 * s) : (x1 * c + x2 * s));
        } else {
          o[d] = smem[static_cast<size_t>(d)];
        }
      }
      if (has_gate && gate_out != nullptr) {
        const T* g = x + head_dim;
        T* go = gate_out + (t * num_q_heads + h) * head_dim;
        for (int64_t d = 0; d < head_dim; ++d) {
          go[d] = g[d];
        }
      }
    }
    for (int64_t h = 0; h < num_kv_heads; ++h) {
      const T* x = k + t * k_row_stride + h * head_dim;
      T* o = k_out + (t * num_kv_heads + h) * head_dim;
      float ss = 0.0f;
      for (int64_t d = 0; d < head_dim; ++d) {
        const float xv = LoadT(x, d);
        ss += xv * xv;
      }
      const float nf = RsqrtF(ss / static_cast<float>(head_dim) + eps);
      for (int64_t d = 0; d < head_dim; ++d) {
        smem[static_cast<size_t>(d)] =
            static_cast<T>(LoadT(x, d) * nf * (1.0f + LoadT(k_weight, d)));
      }
      const int64_t half = rotary_dim / 2;
      for (int64_t d = 0; d < head_dim; ++d) {
        if (d < rotary_dim) {
          const int64_t p = d < half ? (d + half) : (d - half);
          const int64_t pair = d < half ? d : (d - half);
          const int64_t axis = has_axis_map ? LoadIdx(map_ptr, pair, map_i64) : 0;
          const float* cs = cos_sin_cache + pos[axis] * rotary_dim;
          const float c = cs[pair];
          const float s = cs[half + pair];
          const float x1 = LoadT(smem.data(), d);
          const float x2 = LoadT(smem.data(), p);
          StoreT(o, d, d < half ? (x1 * c - x2 * s) : (x1 * c + x2 * s));
        } else {
          o[d] = smem[static_cast<size_t>(d)];
        }
      }
    }
  }
}

template <typename T>
__global__ void FusedQkKernel(const T* __restrict__ q_gate, const T* __restrict__ k,
                              const T* __restrict__ q_weight, const T* __restrict__ k_weight,
                              const float* __restrict__ cos_sin_cache,
                              const void* __restrict__ positions, bool pos_i64, int64_t pos_stride,
                              int64_t num_axes, const void* __restrict__ axis_map, bool has_map,
                              bool map_i64, bool has_gate, int64_t tokens, int64_t num_q_heads,
                              int64_t num_kv_heads, int64_t head_dim, int64_t rotary_dim,
                              float eps, int64_t q_row_stride, int64_t k_row_stride,
                              T* __restrict__ q_out, T* __restrict__ k_out,
                              T* __restrict__ gate_out) {
  extern __shared__ unsigned char smem_raw[];
  const int64_t t = blockIdx.x;
  if (t >= tokens) {
    return;
  }
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  T* smem_rows = reinterpret_cast<T*>(smem_raw);
  T* my_row = smem_rows + warp * head_dim;
  int64_t pos[3];
  for (int a = 0; a < 3; ++a) {
    if (num_axes > 1) {
      const int64_t ax = a < num_axes ? a : 0;
      pos[a] = LoadIdx(positions, ax * pos_stride + t, pos_i64);
    } else {
      pos[a] = LoadIdx(positions, t, pos_i64);
    }
  }
  const void* map_ptr = has_map ? axis_map : nullptr;
  const int64_t q_stride = (has_gate ? 2 : 1) * head_dim;
  const int64_t total_heads = num_q_heads + num_kv_heads;
  // One warp per head; grid.y splits the heads across blocks so small-token
  // decode batches (tokens=1) still use multiple SMs.
  const int64_t idx = static_cast<int64_t>(blockIdx.y) * 4 + warp;
  if (idx >= total_heads) {
    return;
  }
  if (idx < num_q_heads) {
    const T* x = q_gate + t * q_row_stride + idx * q_stride;
    T* o = q_out + (t * num_q_heads + idx) * head_dim;
    NormRopeGemmaHead<T>(x, q_weight, cos_sin_cache, pos, map_ptr, map_i64, head_dim,
                         rotary_dim, eps, o, my_row, lane, 32);
    if (has_gate) {
      const T* g = x + head_dim;
      T* go = gate_out + (t * num_q_heads + idx) * head_dim;
      for (int64_t d = lane; d < head_dim; d += 32) {
        go[d] = g[d];
      }
    }
  } else {
    const int64_t h = idx - num_q_heads;
    const T* x = k + t * k_row_stride + h * head_dim;
    T* o = k_out + (t * num_kv_heads + h) * head_dim;
    NormRopeGemmaHead<T>(x, k_weight, cos_sin_cache, pos, map_ptr, map_i64, head_dim,
                         rotary_dim, eps, o, my_row, lane, 32);
  }
}

// ---------------------------------------------------------------------------
// rope_norm_store_kv
// ---------------------------------------------------------------------------
template <typename T>
__host__ __device__ __forceinline__ float RowNormScalar(float ss, int64_t dim, float eps) {
  return RsqrtF(ss / static_cast<float>(dim) + eps);
}

template <typename T, typename TCache>
__host__ __device__ __forceinline__ void StoreCacheValue(TCache* p, float v, float scale) {
  if constexpr (std::is_same_v<TCache, c10::Float8_e4m3fn>) {
    *p = c10::Float8_e4m3fn(v * scale);
  } else {
    *p = static_cast<TCache>(v * scale);
  }
}

template <typename T>
void RopeNormStoreKvCpu(const T* q, const T* k, const T* v, const float* cos, const float* sin,
                        const T* q_weight, const T* k_weight, bool has_qw, bool has_kw,
                        const void* block_ids, bool b_i64, const void* offsets, bool o_i64,
                        int64_t tokens, int64_t hq, int64_t hk, int64_t dim, int64_t rot,
                        float eps, int64_t policy, float k_scale, float v_scale,
                        int64_t block_size, int64_t num_blocks, T* q_out, T* k_out,
                        void* k_cache, void* v_cache, int cache_code) {
  const int64_t half = rot / 2;
  std::vector<float> row(static_cast<size_t>(dim));
  std::vector<float> tmp(static_cast<size_t>(dim));
  auto load_row = [&](const T* src, std::vector<float>& dst) {
    for (int64_t d = 0; d < dim; ++d) {
      dst[static_cast<size_t>(d)] = LoadT(src, d);
    }
  };
  auto rope_inplace = [&](std::vector<float>& r, int64_t t) {
    for (int64_t j = 0; j < rot; ++j) {
      tmp[static_cast<size_t>(j)] = r[static_cast<size_t>(j)];
    }
    for (int64_t j = 0; j < half; ++j) {
      const float c0 = cos[t * rot + j];
      const float s0 = sin[t * rot + j];
      const float c1 = cos[t * rot + j + half];
      const float s1 = sin[t * rot + j + half];
      const float x0 = tmp[static_cast<size_t>(j)];
      const float x1 = tmp[static_cast<size_t>(j + half)];
      r[static_cast<size_t>(j)] = RoundT<T>(x0 * c0 - x1 * s0);
      r[static_cast<size_t>(j + half)] = RoundT<T>(x1 * c1 + x0 * s1);
    }
    for (int64_t d = rot; d < dim; ++d) {
      r[static_cast<size_t>(d)] = RoundT<T>(r[static_cast<size_t>(d)]);
    }
  };
  auto norm_inplace = [&](std::vector<float>& r, const T* w, bool has_w) {
    float ss = 0.0f;
    for (int64_t d = 0; d < dim; ++d) {
      const float xv = r[static_cast<size_t>(d)];
      ss += xv * xv;
    }
    const float nf = RowNormScalar<T>(ss, dim, eps);
    for (int64_t d = 0; d < dim; ++d) {
      const float wf = has_w ? LoadT(w, d) : 1.0f;
      r[static_cast<size_t>(d)] = RoundT<T>(r[static_cast<size_t>(d)] * nf * wf);
    }
  };
  auto process_row = [&](const T* src, T* out, const T* w, bool has_w, int64_t t) {
    load_row(src, row);
    if (policy == 1) {
      rope_inplace(row, t);
      norm_inplace(row, w, has_w);
    } else if (policy == 2) {
      norm_inplace(row, w, has_w);
      rope_inplace(row, t);
    } else {
      rope_inplace(row, t);
    }
    for (int64_t d = 0; d < dim; ++d) {
      StoreT(out, d, row[static_cast<size_t>(d)]);
    }
  };
  auto store_cache = [&](void* cache, int64_t slot_index, const T* src, float scale) {
    for (int64_t d = 0; d < dim; ++d) {
      const float val = LoadT(src, d);
      if (cache_code == 0) {
        StoreCacheValue<T, float>(static_cast<float*>(cache) + slot_index * dim + d, val, scale);
      } else if (cache_code == 1) {
        StoreCacheValue<T, at::Half>(static_cast<at::Half*>(cache) + slot_index * dim + d, val,
                                     scale);
      } else if (cache_code == 2) {
        StoreCacheValue<T, at::BFloat16>(
            static_cast<at::BFloat16*>(cache) + slot_index * dim + d, val, scale);
      } else {
        StoreCacheValue<T, c10::Float8_e4m3fn>(
            static_cast<c10::Float8_e4m3fn*>(cache) + slot_index * dim + d, val, scale);
      }
    }
  };
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t h = 0; h < hq; ++h) {
      process_row(q + (t * hq + h) * dim, q_out + (t * hq + h) * dim, q_weight, has_qw, t);
    }
    const int64_t blk = LoadIdx(block_ids, t, b_i64);
    const int64_t off = LoadIdx(offsets, t, o_i64);
    for (int64_t h = 0; h < hk; ++h) {
      const T* krow = k + (t * hk + h) * dim;
      T* kout = k_out + (t * hk + h) * dim;
      process_row(krow, kout, k_weight, has_kw, t);
      if (blk >= 0 && blk < num_blocks && off >= 0 && off < block_size) {
        const int64_t slot = (blk * hk + h) * block_size + off;
        store_cache(k_cache, slot, kout, k_scale);
        store_cache(v_cache, slot, v + (t * hk + h) * dim, v_scale);
      }
    }
  }
}

template <typename T, typename TC>
__global__ void RopeNormStoreKvKernel(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
    const float* __restrict__ cos, const float* __restrict__ sin, const T* __restrict__ q_weight,
    const T* __restrict__ k_weight, bool has_qw, bool has_kw,
    const void* __restrict__ block_ids, bool b_i64, const void* __restrict__ offsets, bool o_i64,
    int64_t hq, int64_t hk, int64_t dim, int64_t rot, float eps, int64_t policy, float k_scale,
    float v_scale, int64_t block_size, int64_t num_blocks, T* __restrict__ q_out,
    T* __restrict__ k_out, TC* __restrict__ k_cache, TC* __restrict__ v_cache) {
  extern __shared__ unsigned char smem_raw[];
  const int64_t t = blockIdx.x;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  T* smem_rows = reinterpret_cast<T*>(smem_raw);
  T* my_row = smem_rows + warp * dim;
  const int64_t half = rot / 2;

  auto process = [&](const T* src, T* out, const T* w, bool has_w) {
    float ss = 0.0f;
    if (policy == 2) {
      for (int64_t d = lane; d < dim; d += 32) {
        const float xv = LoadT(src, d);
        ss += xv * xv;
      }
      ss = WarpReduceSum(ss);
      const float nf = RsqrtF(ss / static_cast<float>(dim) + eps);
      for (int64_t d = lane; d < dim; d += 32) {
        const float wf = has_w ? LoadT(w, d) : 1.0f;
        my_row[d] = static_cast<T>(LoadT(src, d) * nf * wf);
      }
      __syncwarp();
      for (int64_t d = lane; d < dim; d += 32) {
        if (d < rot) {
          const int64_t p = d < half ? (d + half) : (d - half);
          const int64_t j = d < half ? d : (d - half);
          const float c = d < half ? cos[t * rot + j] : cos[t * rot + j + half];
          const float s = d < half ? sin[t * rot + j] : sin[t * rot + j + half];
          const float x1 = LoadT(my_row, d);
          const float x2 = LoadT(my_row, p);
          StoreT(out, d, d < half ? (x1 * c - x2 * s) : (x1 * c + x2 * s));
        } else {
          out[d] = my_row[d];
        }
      }
      __syncwarp();
      return;
    }
    if (policy == 0) {
      for (int64_t d = lane; d < dim; d += 32) {
        my_row[d] = src[d];
      }
      __syncwarp();
    } else {
      // policy == 1: RoPE then RMSNorm
      for (int64_t d = lane; d < dim; d += 32) {
        if (d < rot) {
          const int64_t p = d < half ? (d + half) : (d - half);
          const int64_t j = d < half ? d : (d - half);
          const float c = d < half ? cos[t * rot + j] : cos[t * rot + j + half];
          const float s = d < half ? sin[t * rot + j] : sin[t * rot + j + half];
          const float x1 = LoadT(src, d);
          const float x2 = LoadT(src, p);
          my_row[d] = static_cast<T>(d < half ? (x1 * c - x2 * s) : (x1 * c + x2 * s));
        } else {
          my_row[d] = src[d];
        }
      }
      __syncwarp();
    }
    if (policy == 1) {
      for (int64_t d = lane; d < dim; d += 32) {
        const float xv = LoadT(my_row, d);
        ss += xv * xv;
      }
      ss = WarpReduceSum(ss);
      const float nf = RsqrtF(ss / static_cast<float>(dim) + eps);
      for (int64_t d = lane; d < dim; d += 32) {
        const float wf = has_w ? LoadT(w, d) : 1.0f;
        StoreT(out, d, LoadT(my_row, d) * nf * wf);
      }
      __syncwarp();
      return;
    }
    // policy == 0 or 2 tail: rope from my_row
    if (policy == 0) {
      for (int64_t d = lane; d < dim; d += 32) {
        if (d < rot) {
          const int64_t p = d < half ? (d + half) : (d - half);
          const int64_t j = d < half ? d : (d - half);
          const float c = d < half ? cos[t * rot + j] : cos[t * rot + j + half];
          const float s = d < half ? sin[t * rot + j] : sin[t * rot + j + half];
          const float x1 = LoadT(my_row, d);
          const float x2 = LoadT(my_row, p);
          StoreT(out, d, d < half ? (x1 * c - x2 * s) : (x1 * c + x2 * s));
        } else {
          out[d] = my_row[d];
        }
      }
      __syncwarp();
    }
  };

  for (int64_t h = warp; h < hq; h += 4) {
    process(q + (t * hq + h) * dim, q_out + (t * hq + h) * dim, q_weight, has_qw);
  }
  const int64_t blk = LoadIdx(block_ids, t, b_i64);
  const int64_t off = LoadIdx(offsets, t, o_i64);
  const bool valid_cache = blk >= 0 && blk < num_blocks && off >= 0 && off < block_size;
  for (int64_t h = warp; h < hk; h += 4) {
    const T* krow = k + (t * hk + h) * dim;
    T* kout = k_out + (t * hk + h) * dim;
    process(krow, kout, k_weight, has_kw);
    if (valid_cache) {
      const int64_t slot = (blk * hk + h) * block_size + off;
      TC* kc = k_cache + slot * dim;
      TC* vc = v_cache + slot * dim;
      const T* vrow = v + (t * hk + h) * dim;
      for (int64_t d = lane; d < dim; d += 32) {
        StoreCacheValue<T, TC>(kc + d, LoadT(kout, d), k_scale);
        StoreCacheValue<T, TC>(vc + d, LoadT(vrow, d), v_scale);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// fused_qkvzba_split_reshape_cat
// ---------------------------------------------------------------------------
template <typename T>
void QkvzbaCpu(const T* qkvz, const T* ba, int64_t tokens, int64_t num_heads_qk,
               int64_t num_heads_v, int64_t head_qk, int64_t head_v, T* mixed_qkv, T* z, T* b,
               T* a) {
  const int64_t vpg = num_heads_v / num_heads_qk;
  const int64_t qkvz_dim = 2 * head_qk + 2 * vpg * head_v;
  const int64_t ba_dim = 2 * vpg;
  const int64_t qkv_dim = 2 * num_heads_qk * head_qk + num_heads_v * head_v;
  for (int64_t t = 0; t < tokens; ++t) {
    const T* qz = qkvz + t * num_heads_qk * qkvz_dim;
    const T* bz = ba + t * num_heads_qk * ba_dim;
    T* oq = mixed_qkv + t * qkv_dim;
    T* oz = z + t * num_heads_v * head_v;
    T* ob = b + t * num_heads_v;
    T* oa = a + t * num_heads_v;
    for (int64_t i = 0; i < num_heads_qk; ++i) {
      const T* src = qz + i * qkvz_dim;
      const T* bsrc = bz + i * ba_dim;
      T* qdst = oq + i * head_qk;
      T* kdst = oq + num_heads_qk * head_qk + i * head_qk;
      T* vdst = oq + 2 * num_heads_qk * head_qk + i * vpg * head_v;
      T* zdst = oz + i * vpg * head_v;
      for (int64_t d = 0; d < head_qk; ++d) {
        qdst[d] = src[d];
        kdst[d] = src[head_qk + d];
      }
      for (int64_t d = 0; d < vpg * head_v; ++d) {
        vdst[d] = src[2 * head_qk + d];
        zdst[d] = src[2 * head_qk + vpg * head_v + d];
      }
      for (int64_t j = 0; j < vpg; ++j) {
        ob[i * vpg + j] = bsrc[j];
        oa[i * vpg + j] = bsrc[vpg + j];
      }
    }
  }
}

template <typename T>
__global__ void QkvzbaKernel(const T* __restrict__ qkvz, const T* __restrict__ ba,
                             int64_t tokens, int64_t num_heads_qk, int64_t num_heads_v,
                             int64_t head_qk, int64_t head_v, T* __restrict__ mixed_qkv,
                             T* __restrict__ z, T* __restrict__ b, T* __restrict__ a) {
  const int64_t t = blockIdx.x;
  if (t >= tokens) {
    return;
  }
  const int64_t vpg = num_heads_v / num_heads_qk;
  const int64_t qkvz_dim = 2 * head_qk + 2 * vpg * head_v;
  const int64_t ba_dim = 2 * vpg;
  const int64_t qkv_dim = 2 * num_heads_qk * head_qk + num_heads_v * head_v;
  const T* qz = qkvz + t * num_heads_qk * qkvz_dim;
  const T* bz = ba + t * num_heads_qk * ba_dim;
  T* oq = mixed_qkv + t * qkv_dim;
  T* oz = z + t * num_heads_v * head_v;
  T* ob = b + t * num_heads_v;
  T* oa = a + t * num_heads_v;
  const int64_t tid = threadIdx.x;
  const int64_t threads = blockDim.x;
  const int64_t q_part = num_heads_qk * head_qk;
  for (int64_t e = tid; e < qkv_dim; e += threads) {
    if (e < q_part) {
      const int64_t i = e / head_qk;
      const int64_t d = e % head_qk;
      oq[e] = qz[i * qkvz_dim + d];
    } else if (e < 2 * q_part) {
      const int64_t e2 = e - q_part;
      const int64_t i = e2 / head_qk;
      const int64_t d = e2 % head_qk;
      oq[e] = qz[i * qkvz_dim + head_qk + d];
    } else {
      const int64_t e3 = e - 2 * q_part;
      const int64_t head_idx = e3 / head_v;
      const int64_t d = e3 % head_v;
      const int64_t i = head_idx / vpg;
      const int64_t j = head_idx % vpg;
      oq[e] = qz[i * qkvz_dim + 2 * head_qk + j * head_v + d];
    }
  }
  const int64_t z_elems = num_heads_v * head_v;
  for (int64_t e = tid; e < z_elems; e += threads) {
    const int64_t head_idx = e / head_v;
    const int64_t d = e % head_v;
    const int64_t i = head_idx / vpg;
    const int64_t j = head_idx % vpg;
    oz[e] = qz[i * qkvz_dim + 2 * head_qk + vpg * head_v + j * head_v + d];
  }
  for (int64_t e = tid; e < num_heads_v; e += threads) {
    const int64_t i = e / vpg;
    const int64_t j = e % vpg;
    ob[e] = bz[i * ba_dim + j];
    oa[e] = bz[i * ba_dim + vpg + j];
  }
}

// Vectorized variant used when every head slice is a multiple of 8 elements:
// each thread copies one 16-byte vector and the grid spreads across both tokens
// and vector chunks so small batches still use many SMs.
template <typename T>
__global__ void QkvzbaVecKernel(const T* __restrict__ qkvz, const T* __restrict__ ba,
                                int64_t tokens, int64_t num_heads_qk, int64_t num_heads_v,
                                int64_t head_qk, int64_t head_v, T* __restrict__ mixed_qkv,
                                T* __restrict__ z, T* __restrict__ b, T* __restrict__ a) {
  const int64_t t = blockIdx.x;
  if (t >= tokens) {
    return;
  }
  constexpr int kVecElems = static_cast<int>(16 / sizeof(T));
  const int64_t vpg = num_heads_v / num_heads_qk;
  const int64_t qkvz_dim = 2 * head_qk + 2 * vpg * head_v;
  const int64_t ba_dim = 2 * vpg;
  const int64_t qkv_dim = 2 * num_heads_qk * head_qk + num_heads_v * head_v;
  const int64_t qv = head_qk / kVecElems;
  const int64_t vv = head_v / kVecElems;
  const int64_t q_vec = num_heads_qk * qv;
  const int64_t v_vec = num_heads_v * vv;
  const int64_t total_vec = 2 * q_vec + 2 * v_vec;
  const T* qz = qkvz + t * num_heads_qk * qkvz_dim;
  const T* bz = ba + t * num_heads_qk * ba_dim;
  T* oq = mixed_qkv + t * qkv_dim;
  T* oz = z + t * num_heads_v * head_v;
  T* ob = b + t * num_heads_v;
  T* oa = a + t * num_heads_v;
  const int64_t stride = static_cast<int64_t>(gridDim.y) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
       idx < total_vec; idx += stride) {
    const T* src;
    T* dst;
    if (idx < q_vec) {
      const int64_t i = idx / qv;
      const int64_t d = idx % qv;
      src = qz + i * qkvz_dim + d * kVecElems;
      dst = oq + i * head_qk + d * kVecElems;
    } else if (idx < 2 * q_vec) {
      const int64_t e = idx - q_vec;
      const int64_t i = e / qv;
      const int64_t d = e % qv;
      src = qz + i * qkvz_dim + head_qk + d * kVecElems;
      dst = oq + num_heads_qk * head_qk + i * head_qk + d * kVecElems;
    } else if (idx < 2 * q_vec + v_vec) {
      const int64_t e = idx - 2 * q_vec;
      const int64_t head_idx = e / vv;
      const int64_t d = e % vv;
      const int64_t i = head_idx / vpg;
      const int64_t j = head_idx % vpg;
      src = qz + i * qkvz_dim + 2 * head_qk + j * head_v + d * kVecElems;
      dst = oq + 2 * num_heads_qk * head_qk + head_idx * head_v + d * kVecElems;
    } else {
      const int64_t e = idx - 2 * q_vec - v_vec;
      const int64_t head_idx = e / vv;
      const int64_t d = e % vv;
      const int64_t i = head_idx / vpg;
      const int64_t j = head_idx % vpg;
      src = qz + i * qkvz_dim + 2 * head_qk + vpg * head_v + j * head_v + d * kVecElems;
      dst = oz + head_idx * head_v + d * kVecElems;
    }
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
  }
  if (blockIdx.y == 0) {
    for (int64_t e = threadIdx.x; e < num_heads_v; e += blockDim.x) {
      const int64_t i = e / vpg;
      const int64_t j = e % vpg;
      ob[e] = bz[i * ba_dim + j];
      oa[e] = bz[i * ba_dim + vpg + j];
    }
  }
}

// ---------------------------------------------------------------------------
// fused_sampler
// ---------------------------------------------------------------------------
constexpr int kMaxTopk = 1024;
constexpr int kSamplerThreads = 256;

__host__ __device__ __forceinline__ uint64_t SplitMix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

__host__ __device__ __forceinline__ float HashGumbel(int64_t seed, int64_t row, int64_t col) {
  const uint64_t h = SplitMix64(static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL +
                                static_cast<uint64_t>(row) * 0xBF58476D1CE4E5B9ULL +
                                static_cast<uint64_t>(col));
  double u = static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
  if (u < 1e-12) u = 1e-12;
  if (u > 1.0 - 1e-12) u = 1.0 - 1e-12;
  const float uf = static_cast<float>(u);
#ifdef __CUDA_ARCH__
  return -logf(-logf(uf));
#else
  return -std::log(-std::log(uf));
#endif
}

__host__ __device__ __forceinline__ float GumbelValue(const float* noise, bool has_noise,
                                                      int64_t row, int64_t col, int64_t v,
                                                      int64_t seed) {
  if (has_noise) {
    return noise[row * v + col];
  }
  return HashGumbel(seed, row, col);
}

__host__ __device__ __forceinline__ bool BetterVal(float va, int64_t ia, float vb, int64_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

template <typename T>
void FusedSamplerCpu(const torch::Tensor& logits, const T* logits_dense, int logit_code,
                     const uint8_t* mask, bool has_mask, const float* noise, bool has_noise,
                     double repetition_penalty, double temperature, int64_t topk, double topp,
                     int64_t seed, int64_t batch, int64_t vocab, int32_t* out) {
  const int64_t mask_bytes = (vocab + 7) / 8;
  const float rep = static_cast<float>(repetition_penalty);
  const float temp = static_cast<float>(temperature);
  const bool topk_on = topk > 0 && topk < vocab;
  const bool topp_on = topp > 0.0 && topp < 1.0;
  std::vector<float> scores(static_cast<size_t>(vocab));
  std::vector<int64_t> surv_idx;
  std::vector<float> surv_s;
  std::vector<uint8_t> used(static_cast<size_t>(vocab));
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t v = 0; v < vocab; ++v) {
      float val = LoadT(logits_dense, b * vocab + v);
      if (rep > 0.0f && has_mask && ((mask[b * mask_bytes + (v >> 3)] >> (v & 7)) & 1u)) {
        val = val > 0.0f ? (val / rep) : (val * rep);
      }
      if (temp > 0.0f) {
        val /= temp;
      }
      scores[static_cast<size_t>(v)] = val;
    }
    if (temp <= 0.0f) {
      float best_v = -std::numeric_limits<float>::infinity();
      int64_t best_i = 0;
      for (int64_t v = 0; v < vocab; ++v) {
        float val = scores[static_cast<size_t>(v)];
        if (val != val) val = -std::numeric_limits<float>::infinity();
        if (v == 0 || BetterVal(val, v, best_v, best_i)) {
          best_v = val;
          best_i = v;
        }
      }
      out[b] = static_cast<int32_t>(best_i);
      continue;
    }
    std::fill(used.begin(), used.end(), 0);
    surv_idx.clear();
    surv_s.clear();
    auto select_best = [&]() -> int64_t {
      float best_v = -std::numeric_limits<float>::infinity();
      int64_t best_i = -1;
      for (int64_t v = 0; v < vocab; ++v) {
        if (used[static_cast<size_t>(v)]) continue;
        float val = scores[static_cast<size_t>(v)];
        if (val != val) val = -std::numeric_limits<float>::infinity();
        if (best_i < 0 || BetterVal(val, v, best_v, best_i)) {
          best_v = val;
          best_i = v;
        }
      }
      return best_i;
    };
    auto gumbel = [&](int64_t col) -> float {
      if (has_noise) return noise[b * vocab + col];
      return HashGumbel(seed, b, col);
    };
    auto sample_survivors = [&](int64_t cutoff) -> int32_t {
      if (cutoff <= 0) return 0;
      float best_val = -std::numeric_limits<float>::infinity();
      int64_t best_idx = surv_idx[0];
      for (int64_t i = 0; i < cutoff; ++i) {
        const float val = surv_s[static_cast<size_t>(i)] + gumbel(surv_idx[static_cast<size_t>(i)]);
        if (i == 0 || BetterVal(val, surv_idx[static_cast<size_t>(i)], best_val, best_idx)) {
          best_val = val;
          best_idx = surv_idx[static_cast<size_t>(i)];
        }
      }
      return static_cast<int32_t>(best_idx);
    };
    if (topk_on) {
      for (int64_t k = 0; k < topk; ++k) {
        const int64_t idx = select_best();
        if (idx < 0) break;
        used[static_cast<size_t>(idx)] = 1;
        surv_idx.push_back(idx);
        surv_s.push_back(scores[static_cast<size_t>(idx)]);
      }
      const int64_t n = static_cast<int64_t>(surv_idx.size());
      int64_t cutoff = n;
      if (topp_on && n > 0) {
        const float max_s = surv_s[0];
        float sum_exp = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
          sum_exp += std::exp(surv_s[static_cast<size_t>(i)] - max_s);
        }
        float cum = 0.0f;
        cutoff = n;
        const float topp_f = static_cast<float>(topp);
        for (int64_t i = 0; i < n; ++i) {
          cum += std::exp(surv_s[static_cast<size_t>(i)] - max_s) / sum_exp;
          if (cum >= topp_f) {
            cutoff = i + 1;
            break;
          }
        }
      }
      out[b] = sample_survivors(cutoff);
      continue;
    }
    if (topp_on) {
      float max_s = -std::numeric_limits<float>::infinity();
      for (int64_t v = 0; v < vocab; ++v) {
        float val = scores[static_cast<size_t>(v)];
        if (val != val) val = -std::numeric_limits<float>::infinity();
        max_s = std::max(max_s, val);
      }
      float sum_exp = 0.0f;
      for (int64_t v = 0; v < vocab; ++v) {
        float val = scores[static_cast<size_t>(v)];
        if (val != val) val = -std::numeric_limits<float>::infinity();
        sum_exp += std::exp(val - max_s);
      }
      float cum = 0.0f;
      const float topp_f = static_cast<float>(topp);
      float best_val = -std::numeric_limits<float>::infinity();
      int64_t best_idx = 0;
      bool has_best = false;
      for (int64_t step = 0; step < vocab; ++step) {
        const int64_t idx = select_best();
        if (idx < 0) break;
        used[static_cast<size_t>(idx)] = 1;
        float val = scores[static_cast<size_t>(idx)];
        if (val != val) val = -std::numeric_limits<float>::infinity();
        const float p = std::exp(val - max_s) / sum_exp;
        cum += p;
        const float sample_val = val + gumbel(idx);
        if (!has_best || BetterVal(sample_val, idx, best_val, best_idx)) {
          best_val = sample_val;
          best_idx = idx;
          has_best = true;
        }
        if (cum >= topp_f) break;
      }
      out[b] = has_best ? static_cast<int32_t>(best_idx) : 0;
      continue;
    }
    // no topk / topp: gumbel-max over all logits
    float best_val = -std::numeric_limits<float>::infinity();
    int64_t best_idx = 0;
    for (int64_t v = 0; v < vocab; ++v) {
      float val = scores[static_cast<size_t>(v)];
      if (val != val) val = -std::numeric_limits<float>::infinity();
      const float sample_val = val + gumbel(v);
      if (v == 0 || BetterVal(sample_val, v, best_val, best_idx)) {
        best_val = sample_val;
        best_idx = v;
      }
    }
    out[b] = static_cast<int32_t>(best_idx);
  }
  (void)logits;
  (void)logit_code;
}

template <typename T>
__global__ void FusedSamplerKernel(const T* __restrict__ logits, int logit_code,
                                   const uint8_t* __restrict__ penalty_mask, bool has_mask,
                                   float rep, float temp, int64_t topk, float topp,
                                   const float* __restrict__ gumbel_noise, bool has_noise,
                                   int64_t seed, int64_t batch, int64_t vocab,
                                   float* __restrict__ work, int32_t* __restrict__ out) {
  extern __shared__ unsigned char smem_raw[];
  const int64_t b = blockIdx.x;
  if (b >= batch) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int threads = blockDim.x;
  float* surv_s = reinterpret_cast<float*>(smem_raw);  // kMaxTopk
  int64_t* surv_i = reinterpret_cast<int64_t*>(surv_s + kMaxTopk);  // kMaxTopk
  const int64_t words = (vocab + 31) / 32;
  const int64_t words_even = (words + 1) & ~static_cast<int64_t>(1);
  uint32_t* mask = reinterpret_cast<uint32_t*>(surv_i + kMaxTopk);
  float* red_v = reinterpret_cast<float*>(mask + words_even);
  int64_t* red_i = reinterpret_cast<int64_t*>(red_v + threads);
  float* scratch = reinterpret_cast<float*>(red_i + threads);  // 4 floats
  int* iscratch = reinterpret_cast<int*>(scratch + 4);  // 4 ints

  const int64_t mask_bytes = (vocab + 7) / 8;
  for (int64_t v = tid; v < vocab; v += threads) {
    float val = LoadT(logits, b * vocab + v);
    if (rep > 0.0f && has_mask &&
        ((penalty_mask[b * mask_bytes + (v >> 3)] >> (v & 7)) & 1u)) {
      val = val > 0.0f ? (val / rep) : (val * rep);
    }
    if (temp > 0.0f) {
      val /= temp;
    }
    work[b * vocab + v] = val;
  }
  for (int64_t w = tid; w < words; w += threads) {
    mask[w] = 0u;
  }
  __syncthreads();

  const bool topk_on = topk > 0 && topk < vocab;
  const bool topp_on = topp > 0.0f && topp < 1.0f;

  auto block_max = [&](bool skip_masked, float add_gumbel) -> void {
    float best_v = -INFINITY;
    int64_t best_i = INT64_MAX;
    for (int64_t v = tid; v < vocab; v += threads) {
      if (skip_masked && ((mask[v >> 5] >> (v & 31)) & 1u)) {
        continue;
      }
      float val = work[b * vocab + v];
      if (val != val) val = -INFINITY;
      if (add_gumbel > 0.0f) {
        val += GumbelValue(gumbel_noise, has_noise, b, v, vocab, seed);
      }
      if (BetterVal(val, v, best_v, best_i)) {
        best_v = val;
        best_i = v;
      }
    }
    red_v[tid] = best_v;
    red_i[tid] = best_i;
    __syncthreads();
    for (int offset = threads / 2; offset > 0; offset >>= 1) {
      if (tid < offset) {
        if (BetterVal(red_v[tid + offset], red_i[tid + offset], red_v[tid], red_i[tid])) {
          red_v[tid] = red_v[tid + offset];
          red_i[tid] = red_i[tid + offset];
        }
      }
      __syncthreads();
    }
  };

  if (temp <= 0.0f) {
    block_max(false, 0.0f);
    if (tid == 0) {
      out[b] = static_cast<int32_t>(red_i[0] == INT64_MAX ? 0 : red_i[0]);
    }
    return;
  }

  auto gumbel_at = [&](int64_t col) -> float {
    return GumbelValue(gumbel_noise, has_noise, b, col, vocab, seed);
  };

  if (topk_on) {
    int64_t n = 0;
    for (int64_t k = 0; k < topk; ++k) {
      block_max(true, 0.0f);
      const int64_t pick = red_i[0];
      if (pick == INT64_MAX) {
        break;
      }
      if (tid == 0) {
        surv_s[k] = work[b * vocab + pick];
        surv_i[k] = pick;
        mask[pick >> 5] |= (1u << (pick & 31));
      }
      n = k + 1;
      __syncthreads();
    }
    if (tid == 0) {
      int64_t cutoff = n;
      if (topp_on && n > 0) {
        const float max_s = surv_s[0];
        float sum_exp = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
          sum_exp += expf(surv_s[i] - max_s);
        }
        float cum = 0.0f;
        cutoff = n;
        for (int64_t i = 0; i < n; ++i) {
          cum += expf(surv_s[i] - max_s) / sum_exp;
          if (cum >= topp) {
            cutoff = i + 1;
            break;
          }
        }
      }
      if (cutoff <= 0) {
        out[b] = 0;
      } else {
        float best_val = -INFINITY;
        int64_t best_idx = surv_i[0];
        for (int64_t i = 0; i < cutoff; ++i) {
          const float val = surv_s[i] + gumbel_at(surv_i[i]);
          if (i == 0 || BetterVal(val, surv_i[i], best_val, best_idx)) {
            best_val = val;
            best_idx = surv_i[i];
          }
        }
        out[b] = static_cast<int32_t>(best_idx);
      }
    }
    return;
  }

  if (topp_on) {
    // Global max and exp-sum for normalization.
    float best_v = -INFINITY;
    for (int64_t v = tid; v < vocab; v += threads) {
      float val = work[b * vocab + v];
      if (val != val) val = -INFINITY;
      best_v = val > best_v ? val : best_v;
    }
    red_v[tid] = best_v;
    red_i[tid] = 0;
    __syncthreads();
    for (int offset = threads / 2; offset > 0; offset >>= 1) {
      if (tid < offset) {
        red_v[tid] = red_v[tid] > red_v[tid + offset] ? red_v[tid] : red_v[tid + offset];
      }
      __syncthreads();
    }
    const float max_s = red_v[0];
    float local_sum = 0.0f;
    for (int64_t v = tid; v < vocab; v += threads) {
      float val = work[b * vocab + v];
      if (val != val) val = -INFINITY;
      local_sum += expf(val - max_s);
    }
    red_v[tid] = local_sum;
    __syncthreads();
    for (int offset = threads / 2; offset > 0; offset >>= 1) {
      if (tid < offset) {
        red_v[tid] += red_v[tid + offset];
      }
      __syncthreads();
    }
    const float sum_exp = red_v[0];
    if (tid == 0) {
      scratch[0] = 0.0f;   // cum
      scratch[1] = -INFINITY;  // best sample value
      iscratch[0] = 0;     // best idx
      iscratch[1] = 0;     // has best
      iscratch[2] = 0;     // stop
    }
    __syncthreads();
    for (int64_t step = 0; step < vocab; ++step) {
      block_max(true, 0.0f);
      const int64_t pick = red_i[0];
      if (pick == INT64_MAX) {
        break;
      }
      if (tid == 0) {
        mask[pick >> 5] |= (1u << (pick & 31));
        float val = work[b * vocab + pick];
        if (val != val) val = -INFINITY;
        scratch[0] += expf(val - max_s) / sum_exp;
        const float sample_val = val + gumbel_at(pick);
        if (!iscratch[1] || BetterVal(sample_val, pick, scratch[1], iscratch[0])) {
          scratch[1] = sample_val;
          iscratch[0] = static_cast<int>(pick);
          iscratch[1] = 1;
        }
        if (scratch[0] >= topp) {
          iscratch[2] = 1;
        }
      }
      __syncthreads();
      if (iscratch[2]) {
        break;
      }
    }
    if (tid == 0) {
      out[b] = iscratch[1] ? iscratch[0] : 0;
    }
    return;
  }

  // No topk / topp: gumbel-max over all logits.
  block_max(false, 1.0f);
  if (tid == 0) {
    out[b] = static_cast<int32_t>(red_i[0] == INT64_MAX ? 0 : red_i[0]);
  }
  (void)logit_code;
}

}  // namespace

std::vector<torch::Tensor> FusedQkGemmaRmsnormRopeGate(
    const torch::Tensor& q_gate, const torch::Tensor& k, const torch::Tensor& q_weight,
    const torch::Tensor& k_weight, const torch::Tensor& cos_sin_cache,
    const torch::Tensor& positions, double eps, int64_t num_q_heads, int64_t num_kv_heads,
    int64_t head_dim, int64_t rotary_dim, bool has_gate,
    const std::optional<torch::Tensor>& mrope_axis_map) {
  const char* op = "fused_qk_gemma_rmsnorm_rope_gate";
  TORCH_CHECK(q_gate.is_cpu() || q_gate.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  const auto device = q_gate.device();
  TORCH_CHECK(k.device() == device && q_weight.device() == device && k_weight.device() == device &&
                  cos_sin_cache.device() == device && positions.device() == device,
              "tinyops.", op, ": device mismatch");
  TORCH_CHECK(q_gate.scalar_type() == at::kFloat || q_gate.scalar_type() == at::kHalf ||
                  q_gate.scalar_type() == at::kBFloat16,
              "tinyops.", op, ": dtype must be float32/float16/bfloat16");
  TORCH_CHECK(k.scalar_type() == q_gate.scalar_type() && q_weight.scalar_type() == q_gate.scalar_type() &&
                  k_weight.scalar_type() == q_gate.scalar_type(),
              "tinyops.", op, ": all inputs must share dtype");
  TORCH_CHECK(q_gate.dim() == 2 && k.dim() == 2 && q_gate.stride(1) == 1 && k.stride(1) == 1,
              "tinyops.", op, ": q_gate and k must be 2-D with contiguous last dim");
  TORCH_CHECK(q_weight.dim() == 1 && q_weight.is_contiguous() && k_weight.dim() == 1 &&
                  k_weight.is_contiguous() && q_weight.numel() == head_dim &&
                  k_weight.numel() == head_dim,
              "tinyops.", op, ": weights must be contiguous (head_dim,)");
  TORCH_CHECK(num_q_heads > 0 && num_kv_heads > 0 && head_dim > 0,
              "tinyops.", op, ": head counts/dim must be positive");
  TORCH_CHECK(rotary_dim > 0 && rotary_dim % 2 == 0 && rotary_dim <= head_dim,
              "tinyops.", op, ": invalid rotary_dim");
  const int64_t tokens = q_gate.size(0);
  const int64_t q_stride = (has_gate ? 2 : 1) * head_dim;
  TORCH_CHECK(q_gate.size(1) == num_q_heads * q_stride,
              "tinyops.", op, ": q_gate.shape[1] must be num_q_heads * (1 + has_gate) * head_dim");
  TORCH_CHECK(k.size(0) == tokens && k.size(1) == num_kv_heads * head_dim,
              "tinyops.", op, ": k shape mismatch");
  TORCH_CHECK(cos_sin_cache.dim() == 2 && cos_sin_cache.scalar_type() == at::kFloat &&
                  cos_sin_cache.is_contiguous() && cos_sin_cache.size(1) == rotary_dim,
              "tinyops.", op, ": cos_sin_cache must be contiguous fp32 (cap, rotary_dim)");
  TORCH_CHECK(positions.dim() == 1 || (positions.dim() == 2 && positions.size(0) <= 3),
              "tinyops.", op, ": positions must be (T,) or (num_axes, T)");
  TORCH_CHECK(positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong,
              "tinyops.", op, ": positions must be int32/int64");
  TORCH_CHECK(positions.stride(-1) == 1 && positions.size(-1) == tokens,
              "tinyops.", op, ": positions must be contiguous over tokens");
  const bool has_map = mrope_axis_map.has_value();
  if (has_map) {
    const auto& map = *mrope_axis_map;
    TORCH_CHECK(map.device() == device && map.dim() == 1 && map.numel() == rotary_dim / 2 &&
                    (map.scalar_type() == at::kInt || map.scalar_type() == at::kLong) &&
                    map.is_contiguous(),
                "tinyops.", op, ": mrope_axis_map must be contiguous int (rotary_dim / 2,)");
  } else if (positions.dim() == 2) {
    TORCH_CHECK(false, "tinyops.", op, ": mrope_axis_map is required for 2-D positions");
  }
  auto q_out = torch::empty({tokens, num_q_heads * head_dim}, q_gate.options());
  auto k_out = torch::empty({tokens, num_kv_heads * head_dim}, k.options());
  std::vector<torch::Tensor> result;
  result.push_back(q_out);
  result.push_back(k_out);
  torch::Tensor gate_out;
  if (has_gate) {
    gate_out = torch::empty({tokens, num_q_heads, head_dim}, q_gate.options());
  }
  if (tokens == 0) {
    if (has_gate) {
      result.push_back(gate_out);
    }
    return result;
  }
  const float eps_f = static_cast<float>(eps);
  const int64_t num_axes = positions.dim() == 2 ? positions.size(0) : 1;
  const int64_t pos_stride = positions.dim() == 2 ? positions.stride(0) : 1;
  const bool pos_i64 = positions.scalar_type() == at::kLong;
  torch::Tensor map_tensor = has_map ? *mrope_axis_map : torch::Tensor();
  if (q_gate.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    const size_t smem = 4 * static_cast<size_t>(head_dim) * q_gate.element_size();
    const dim3 grid(static_cast<unsigned int>(tokens),
                    static_cast<unsigned int>((num_q_heads + num_kv_heads + 3) / 4));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, q_gate.scalar_type(), "fused_qk_gemma_rmsnorm_rope_gate", [&] {
      FusedQkKernel<scalar_t><<<grid, 128, smem,
                                at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const scalar_t*>(q_gate.data_ptr()),
          reinterpret_cast<const scalar_t*>(k.data_ptr()),
          reinterpret_cast<const scalar_t*>(q_weight.data_ptr()),
          reinterpret_cast<const scalar_t*>(k_weight.data_ptr()), cos_sin_cache.data_ptr<float>(),
          positions.data_ptr(), pos_i64, pos_stride, num_axes,
          has_map ? map_tensor.data_ptr() : nullptr, has_map,
          has_map && map_tensor.scalar_type() == at::kLong, has_gate, tokens, num_q_heads,
          num_kv_heads, head_dim, rotary_dim, eps_f, q_gate.stride(0), k.stride(0),
          reinterpret_cast<scalar_t*>(q_out.data_ptr()),
          reinterpret_cast<scalar_t*>(k_out.data_ptr()),
          has_gate ? reinterpret_cast<scalar_t*>(gate_out.data_ptr()) : nullptr);
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, q_gate.scalar_type(), "fused_qk_gemma_rmsnorm_rope_gate", [&] {
      FusedQkCpu<scalar_t>(
          reinterpret_cast<const scalar_t*>(q_gate.data_ptr()),
          reinterpret_cast<const scalar_t*>(k.data_ptr()),
          reinterpret_cast<const scalar_t*>(q_weight.data_ptr()),
          reinterpret_cast<const scalar_t*>(k_weight.data_ptr()), cos_sin_cache.data_ptr<float>(),
          positions, map_tensor, has_map, has_gate, tokens, num_q_heads, num_kv_heads, head_dim,
          rotary_dim, eps_f, q_gate.stride(0), k.stride(0),
          reinterpret_cast<scalar_t*>(q_out.data_ptr()),
          reinterpret_cast<scalar_t*>(k_out.data_ptr()),
          has_gate ? reinterpret_cast<scalar_t*>(gate_out.data_ptr()) : nullptr);
    });
  }
  if (has_gate) {
    result.push_back(gate_out);
  }
  return result;
}

std::tuple<torch::Tensor, torch::Tensor> FusedHcMix(const torch::Tensor& x,
                                                    const torch::Tensor& norm_weight,
                                                    const torch::Tensor& w_down,
                                                    const torch::Tensor& w_up, int64_t hc,
                                                    double eps) {
  TORCH_CHECK(x.dim() >= 1 && hc > 0 && x.size(-1) % hc == 0,
              "tinyops.fused_hc_mix: x last dim must be divisible by hc");
  const int64_t hidden = x.size(-1) / hc;
  auto normed = GroupedGemmaRmsNorm(x, norm_weight, hidden, eps);
  auto mixed = HcMix(normed, w_down, w_up, hc);
  return {normed, mixed};
}

std::vector<torch::Tensor> RopeNormStoreKv(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& cos, const torch::Tensor& sin, const torch::Tensor& k_cache,
    const torch::Tensor& v_cache, const torch::Tensor& block_ids, const torch::Tensor& offsets,
    const std::optional<torch::Tensor>& q_weight, const std::optional<torch::Tensor>& k_weight,
    double eps, int64_t qk_norm_policy, double k_scale, double v_scale) {
  const char* op = "rope_norm_store_kv";
  TORCH_CHECK(q.is_cpu() || q.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  const auto device = q.device();
  TORCH_CHECK(k.device() == device && v.device() == device && cos.device() == device &&
                  sin.device() == device && k_cache.device() == device &&
                  v_cache.device() == device && block_ids.device() == device &&
                  offsets.device() == device,
              "tinyops.", op, ": device mismatch");
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3, "tinyops.", op,
              ": q/k/v must be 3-D (T, heads, D)");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
              "tinyops.", op, ": q/k/v must be contiguous");
  TORCH_CHECK(q.scalar_type() == at::kFloat || q.scalar_type() == at::kHalf ||
                  q.scalar_type() == at::kBFloat16,
              "tinyops.", op, ": q/k/v must be float32/float16/bfloat16");
  TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(),
              "tinyops.", op, ": q/k/v must share dtype");
  const int64_t tokens = q.size(0);
  const int64_t hq = q.size(1);
  const int64_t dim = q.size(2);
  const int64_t hk = k.size(1);
  TORCH_CHECK(k.size(0) == tokens && k.size(2) == dim && v.sizes() == k.sizes(),
              "tinyops.", op, ": k/v shape mismatch");
  TORCH_CHECK(hq > 0 && hk > 0 && dim > 0, "tinyops.", op, ": invalid head shape");
  TORCH_CHECK(cos.scalar_type() == at::kFloat && sin.scalar_type() == at::kFloat &&
                  cos.is_contiguous() && sin.is_contiguous(),
              "tinyops.", op, ": cos/sin must be contiguous fp32");
  TORCH_CHECK(cos.dim() == 2 || (cos.dim() == 3 && cos.size(1) == 1),
              "tinyops.", op, ": cos/sin must be (T, R) or (T, 1, R)");
  TORCH_CHECK(sin.sizes() == cos.sizes(), "tinyops.", op, ": cos/sin shapes must match");
  const int64_t rot = cos.size(-1);
  TORCH_CHECK(rot > 0 && rot % 2 == 0 && rot <= dim, "tinyops.", op,
              ": cos/sin rotary width must be even and <= head_dim");
  TORCH_CHECK(cos.size(0) == tokens, "tinyops.", op, ": cos/sin token count mismatch");
  TORCH_CHECK(qk_norm_policy >= 0 && qk_norm_policy <= 2, "tinyops.", op,
              ": qk_norm_policy must be 0, 1 or 2");
  TORCH_CHECK(k_cache.dim() == 4 && v_cache.dim() == 4 && k_cache.sizes() == v_cache.sizes(),
              "tinyops.", op, ": k_cache/v_cache must be 4-D with equal shape");
  TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), "tinyops.", op,
              ": k_cache/v_cache must be contiguous");
  const int64_t num_blocks = k_cache.size(0);
  TORCH_CHECK(k_cache.size(1) == hk && k_cache.size(3) == dim,
              "tinyops.", op, ": k_cache must be (num_blocks, Hk, block_size, D)");
  const int64_t block_size = k_cache.size(2);
  const auto cache_dtype = k_cache.scalar_type();
  int cache_code = 0;
  if (cache_dtype == at::kFloat) {
    cache_code = 0;
  } else if (cache_dtype == at::kHalf) {
    cache_code = 1;
  } else if (cache_dtype == at::kBFloat16) {
    cache_code = 2;
  } else if (cache_dtype == at::kFloat8_e4m3fn) {
    cache_code = 3;
  } else {
    TORCH_CHECK(false, "tinyops.", op, ": cache dtype must be float32/float16/bfloat16/float8_e4m3fn");
  }
  TORCH_CHECK(v_cache.scalar_type() == cache_dtype, "tinyops.", op,
              ": k_cache and v_cache must share dtype");
  TORCH_CHECK(block_ids.scalar_type() == at::kInt || block_ids.scalar_type() == at::kLong,
              "tinyops.", op, ": block_ids must be int32/int64");
  TORCH_CHECK(offsets.scalar_type() == at::kInt || offsets.scalar_type() == at::kLong,
              "tinyops.", op, ": offsets must be int32/int64");
  TORCH_CHECK(block_ids.dim() == 1 && block_ids.size(0) == tokens && block_ids.is_contiguous(),
              "tinyops.", op, ": block_ids must be contiguous (T,)");
  TORCH_CHECK(offsets.dim() == 1 && offsets.size(0) == tokens && offsets.is_contiguous(),
              "tinyops.", op, ": offsets must be contiguous (T,)");
  const bool has_qw = q_weight.has_value();
  const bool has_kw = k_weight.has_value();
  if (has_qw) {
    TORCH_CHECK(q_weight->device() == device && q_weight->dim() == 1 &&
                    q_weight->numel() == dim && q_weight->is_contiguous() &&
                    q_weight->scalar_type() == q.scalar_type(),
                "tinyops.", op, ": q_weight must be contiguous (D,) with q's dtype");
  }
  if (has_kw) {
    TORCH_CHECK(k_weight->device() == device && k_weight->dim() == 1 &&
                    k_weight->numel() == dim && k_weight->is_contiguous() &&
                    k_weight->scalar_type() == q.scalar_type(),
                "tinyops.", op, ": k_weight must be contiguous (D,) with q's dtype");
  }
  if (qk_norm_policy != 0) {
    TORCH_CHECK(has_qw && has_kw, "tinyops.", op,
                ": q_weight and k_weight are required when qk_norm_policy != 0");
  }
  auto q_out = torch::empty_like(q);
  auto k_out = torch::empty_like(k);
  std::vector<torch::Tensor> result = {q_out, k_out};
  if (tokens == 0) {
    return result;
  }
  const float eps_f = static_cast<float>(eps);
  const bool b_i64 = block_ids.scalar_type() == at::kLong;
  const bool o_i64 = offsets.scalar_type() == at::kLong;
  const void* qw_ptr = has_qw ? q_weight->data_ptr() : nullptr;
  const void* kw_ptr = has_kw ? k_weight->data_ptr() : nullptr;
  if (q.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    const size_t smem = 4 * static_cast<size_t>(dim) * q.element_size();
    const dim3 grid(static_cast<unsigned int>(tokens));
    auto launch = [&](auto tag_t, auto tag_cache) {
      using T = decltype(tag_t);
      using TC = decltype(tag_cache);
      RopeNormStoreKvKernel<T, TC><<<grid, 128, smem, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const T*>(q.data_ptr()), reinterpret_cast<const T*>(k.data_ptr()),
          reinterpret_cast<const T*>(v.data_ptr()), cos.data_ptr<float>(), sin.data_ptr<float>(),
          reinterpret_cast<const T*>(qw_ptr), reinterpret_cast<const T*>(kw_ptr), has_qw, has_kw,
          block_ids.data_ptr(), b_i64, offsets.data_ptr(), o_i64, hq, hk, dim, rot, eps_f,
          qk_norm_policy, static_cast<float>(k_scale), static_cast<float>(v_scale), block_size,
          num_blocks, reinterpret_cast<T*>(q_out.data_ptr()), reinterpret_cast<T*>(k_out.data_ptr()),
          reinterpret_cast<TC*>(k_cache.data_ptr()), reinterpret_cast<TC*>(v_cache.data_ptr()));
    };
    if (cache_code == 3) {
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, q.scalar_type(), "rope_norm_store_kv", [&] {
        launch(scalar_t{}, c10::Float8_e4m3fn{});
      });
    } else if (cache_code == 0) {
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, q.scalar_type(), "rope_norm_store_kv", [&] {
        launch(scalar_t{}, float{});
      });
    } else if (cache_code == 1) {
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, q.scalar_type(), "rope_norm_store_kv", [&] {
        launch(scalar_t{}, at::Half{});
      });
    } else {
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, q.scalar_type(), "rope_norm_store_kv", [&] {
        launch(scalar_t{}, at::BFloat16{});
      });
    }
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, q.scalar_type(), "rope_norm_store_kv", [&] {
      RopeNormStoreKvCpu<scalar_t>(
          reinterpret_cast<const scalar_t*>(q.data_ptr()),
          reinterpret_cast<const scalar_t*>(k.data_ptr()),
          reinterpret_cast<const scalar_t*>(v.data_ptr()), cos.data_ptr<float>(),
          sin.data_ptr<float>(), reinterpret_cast<const scalar_t*>(qw_ptr),
          reinterpret_cast<const scalar_t*>(kw_ptr), has_qw, has_kw, block_ids.data_ptr(), b_i64,
          offsets.data_ptr(), o_i64, tokens, hq, hk, dim, rot, eps_f, qk_norm_policy,
          static_cast<float>(k_scale), static_cast<float>(v_scale), block_size, num_blocks,
          reinterpret_cast<scalar_t*>(q_out.data_ptr()),
          reinterpret_cast<scalar_t*>(k_out.data_ptr()), k_cache.data_ptr(), v_cache.data_ptr(),
          cache_code);
    });
  }
  return result;
}

std::vector<torch::Tensor> FusedQkvzbaSplitReshapeCat(const torch::Tensor& mixed_qkvz,
                                                      const torch::Tensor& mixed_ba,
                                                      int64_t num_heads_qk, int64_t num_heads_v,
                                                      int64_t head_qk, int64_t head_v) {
  const char* op = "fused_qkvzba_split_reshape_cat";
  TORCH_CHECK(mixed_qkvz.is_cpu() || mixed_qkvz.is_cuda(), "tinyops.", op,
              ": expected CPU or CUDA tensor");
  const auto device = mixed_qkvz.device();
  TORCH_CHECK(mixed_ba.device() == device, "tinyops.", op, ": device mismatch");
  TORCH_CHECK(mixed_qkvz.dim() == 2 && mixed_ba.dim() == 2 && mixed_qkvz.is_contiguous() &&
                  mixed_ba.is_contiguous(),
              "tinyops.", op, ": mixed_qkvz/mixed_ba must be contiguous 2-D");
  TORCH_CHECK(mixed_qkvz.scalar_type() == at::kFloat || mixed_qkvz.scalar_type() == at::kHalf ||
                  mixed_qkvz.scalar_type() == at::kBFloat16,
              "tinyops.", op, ": dtype must be float32/float16/bfloat16");
  TORCH_CHECK(mixed_ba.scalar_type() == mixed_qkvz.scalar_type(), "tinyops.", op,
              ": mixed_qkvz and mixed_ba must share dtype");
  TORCH_CHECK(num_heads_qk > 0 && num_heads_v > 0 && head_qk > 0 && head_v > 0 &&
                  num_heads_v % num_heads_qk == 0,
              "tinyops.", op, ": invalid head configuration");
  const int64_t tokens = mixed_qkvz.size(0);
  const int64_t vpg = num_heads_v / num_heads_qk;
  const int64_t qkvz_dim = 2 * head_qk + 2 * vpg * head_v;
  const int64_t ba_dim = 2 * vpg;
  TORCH_CHECK(mixed_qkvz.size(1) == num_heads_qk * qkvz_dim, "tinyops.", op,
              ": mixed_qkvz.shape[1] must be num_heads_qk * (2 * head_qk + 2 * vpg * head_v)");
  TORCH_CHECK(mixed_ba.size(0) == tokens && mixed_ba.size(1) == num_heads_qk * ba_dim,
              "tinyops.", op, ": mixed_ba shape mismatch");
  const int64_t qkv_dim = 2 * num_heads_qk * head_qk + num_heads_v * head_v;
  auto mixed_qkv = torch::empty({tokens, qkv_dim}, mixed_qkvz.options());
  auto z = torch::empty({tokens, num_heads_v, head_v}, mixed_qkvz.options());
  auto b = torch::empty({tokens, num_heads_v}, mixed_ba.options());
  auto a = torch::empty({tokens, num_heads_v}, mixed_ba.options());
  std::vector<torch::Tensor> result = {mixed_qkv, z, b, a};
  if (tokens == 0) {
    return result;
  }
  if (mixed_qkvz.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    const int64_t vec_elems = static_cast<int64_t>(16 / mixed_qkvz.element_size());
    const bool vec_ok = (head_qk % vec_elems == 0) && (head_v % vec_elems == 0) &&
                        (reinterpret_cast<uintptr_t>(mixed_qkvz.data_ptr()) % 16 == 0) &&
                        (reinterpret_cast<uintptr_t>(mixed_ba.data_ptr()) % 16 == 0) &&
                        (reinterpret_cast<uintptr_t>(mixed_qkv.data_ptr()) % 16 == 0) &&
                        (reinterpret_cast<uintptr_t>(z.data_ptr()) % 16 == 0);
    const int64_t vec_per_token = (2 * num_heads_qk * (head_qk / vec_elems) +
                                   2 * num_heads_v * (head_v / vec_elems));
    const unsigned int chunks =
        vec_ok ? static_cast<unsigned int>((vec_per_token + 127) / 128) : 1u;
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, mixed_qkvz.scalar_type(), "fused_qkvzba_split_reshape_cat", [&] {
      if (vec_ok) {
        const dim3 grid(static_cast<unsigned int>(tokens), chunks);
        QkvzbaVecKernel<scalar_t><<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const scalar_t*>(mixed_qkvz.data_ptr()),
            reinterpret_cast<const scalar_t*>(mixed_ba.data_ptr()), tokens, num_heads_qk,
            num_heads_v, head_qk, head_v, reinterpret_cast<scalar_t*>(mixed_qkv.data_ptr()),
            reinterpret_cast<scalar_t*>(z.data_ptr()), reinterpret_cast<scalar_t*>(b.data_ptr()),
            reinterpret_cast<scalar_t*>(a.data_ptr()));
      } else {
        QkvzbaKernel<scalar_t><<<static_cast<unsigned int>(tokens), 128, 0,
                                 at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const scalar_t*>(mixed_qkvz.data_ptr()),
            reinterpret_cast<const scalar_t*>(mixed_ba.data_ptr()), tokens, num_heads_qk,
            num_heads_v, head_qk, head_v, reinterpret_cast<scalar_t*>(mixed_qkv.data_ptr()),
            reinterpret_cast<scalar_t*>(z.data_ptr()), reinterpret_cast<scalar_t*>(b.data_ptr()),
            reinterpret_cast<scalar_t*>(a.data_ptr()));
      }
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, mixed_qkvz.scalar_type(), "fused_qkvzba_split_reshape_cat", [&] {
      QkvzbaCpu<scalar_t>(
          reinterpret_cast<const scalar_t*>(mixed_qkvz.data_ptr()),
          reinterpret_cast<const scalar_t*>(mixed_ba.data_ptr()), tokens, num_heads_qk,
          num_heads_v, head_qk, head_v, reinterpret_cast<scalar_t*>(mixed_qkv.data_ptr()),
          reinterpret_cast<scalar_t*>(z.data_ptr()), reinterpret_cast<scalar_t*>(b.data_ptr()),
          reinterpret_cast<scalar_t*>(a.data_ptr()));
    });
  }
  return result;
}

torch::Tensor FusedSampler(const torch::Tensor& logits,
                           const std::optional<torch::Tensor>& penalty_mask,
                           double repetition_penalty, double temperature, int64_t topk,
                           double topp, const std::optional<torch::Tensor>& gumbel_noise,
                           int64_t seed) {
  const char* op = "fused_sampler";
  TORCH_CHECK(logits.is_cpu() || logits.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  const auto device = logits.device();
  TORCH_CHECK(logits.dim() == 2 && logits.is_contiguous(),
              "tinyops.", op, ": logits must be contiguous 2-D (B, V)");
  const int64_t batch = logits.size(0);
  const int64_t vocab = logits.size(1);
  TORCH_CHECK(vocab > 0, "tinyops.", op, ": vocab must be positive");
  TORCH_CHECK(repetition_penalty >= 0.0, "tinyops.", op, ": repetition_penalty must be non-negative");
  TORCH_CHECK(temperature >= 0.0, "tinyops.", op, ": temperature must be non-negative");
  TORCH_CHECK(topk >= 0 && topk <= kMaxTopk, "tinyops.", op, ": topk must be in [0, ",
              kMaxTopk, "]");
  TORCH_CHECK(topp >= 0.0 && topp <= 1.0, "tinyops.", op, ": topp must be in [0, 1]");
  TORCH_CHECK(!(temperature == 0.0 && topp > 0.0 && topp < 1.0), "tinyops.", op,
              ": topp requires temperature > 0");
  const int64_t mask_bytes = (vocab + 7) / 8;
  const uint8_t* mask_ptr = nullptr;
  bool has_mask = false;
  if (penalty_mask.has_value()) {
    const auto& mask = *penalty_mask;
    TORCH_CHECK(mask.device() == device && mask.scalar_type() == at::kByte &&
                    mask.is_contiguous() && mask.dim() == 2 && mask.size(0) == batch &&
                    mask.size(1) >= mask_bytes,
                "tinyops.", op, ": penalty_mask must be contiguous uint8 (B, ceil(V / 8))");
    mask_ptr = mask.data_ptr<uint8_t>();
    has_mask = true;
  }
  if (repetition_penalty > 0.0) {
    TORCH_CHECK(has_mask, "tinyops.", op, ": penalty_mask is required when repetition_penalty > 0");
  }
  const float* noise_ptr = nullptr;
  bool has_noise = false;
  if (gumbel_noise.has_value()) {
    const auto& noise = *gumbel_noise;
    TORCH_CHECK(noise.device() == device && noise.scalar_type() == at::kFloat &&
                    noise.is_contiguous() && noise.sizes() == logits.sizes(),
                "tinyops.", op, ": gumbel_noise must be contiguous fp32 (B, V)");
    noise_ptr = noise.data_ptr<float>();
    has_noise = true;
  }
  auto out = torch::empty({batch, 1}, logits.options().dtype(at::kInt));
  if (batch == 0) {
    return out;
  }
  if (logits.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    auto work = torch::empty({batch, vocab}, logits.options().dtype(at::kFloat));
    const int64_t words = (vocab + 31) / 32;
    const int64_t words_even = (words + 1) & ~static_cast<int64_t>(1);
    const size_t smem = static_cast<size_t>(kMaxTopk) * (sizeof(float) + sizeof(int64_t)) +
                        static_cast<size_t>(words_even) * sizeof(uint32_t) +
                        static_cast<size_t>(kSamplerThreads) * (sizeof(float) + sizeof(int64_t)) +
                        32;
    TORCH_CHECK(smem <= 48 * 1024, "tinyops.", op, ": vocab too large for sampler shared memory");
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, logits.scalar_type(), "fused_sampler", [&] {
      FusedSamplerKernel<scalar_t><<<static_cast<unsigned int>(batch), kSamplerThreads, smem,
                                    at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const scalar_t*>(logits.data_ptr()), 0, mask_ptr, has_mask,
          static_cast<float>(repetition_penalty), static_cast<float>(temperature), topk,
          static_cast<float>(topp), noise_ptr, has_noise, seed, batch, vocab,
          work.data_ptr<float>(), out.data_ptr<int32_t>());
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    const int logit_code = 0;
    (void)logit_code;
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, logits.scalar_type(), "fused_sampler", [&] {
      FusedSamplerCpu(logits, reinterpret_cast<const scalar_t*>(logits.data_ptr()),
                      logit_code, mask_ptr, has_mask, noise_ptr, has_noise, repetition_penalty,
                      temperature, topk, topp, seed, batch, vocab, out.data_ptr<int32_t>());
    });
  }
  return out;
}

}  // namespace tinyops
