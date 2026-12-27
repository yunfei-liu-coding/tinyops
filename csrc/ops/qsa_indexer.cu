/*!
 * \file tinyops/ops/qsa_indexer.cu
 * \brief Qwen4 QSA indexer prep kernels (mirror sglang kernels/ops/attention/qsa_indexer.py).
 *
 * qsa_index_q_norm_rope_store: per token, GemmaRMSNorm + M-RoPE for every index
 * query head (padded heads zero-filled), raw token-K store into the state buffer
 * and RoPE-position store.
 *
 * qsa_index_k_compress_store: per completed compress group, fp32 mean over the
 * raw keys (rounded to the compute dtype), GemmaRMSNorm, M-RoPE at the group's
 * start position, store into the compressed-K buffer.
 *
 * Every eager rounding boundary of sglang's CUDA kernels is reproduced
 * (EagerRound<T> between RoPE sub-operations, norm rounding before RoPE).
 */
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

__host__ __device__ __forceinline__ float RsqrtF(float x) {
#ifdef __CUDA_ARCH__
  return rsqrtf(x);
#else
  return 1.0f / std::sqrt(x);
#endif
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

template <typename T>
__host__ __device__ __forceinline__ float LoadF(const T& v) {
  return static_cast<float>(v);
}

template <typename T>
__host__ __device__ __forceinline__ T CastT(float v) {
  return static_cast<T>(v);
}

template <typename T>
__host__ __device__ __forceinline__ float EagerRound(float x) {
  if constexpr (std::is_same_v<T, float>) {
    return x;
  } else {
    return static_cast<float>(static_cast<T>(x));
  }
}

__host__ __device__ __forceinline__ int64_t LoadIdx(const void* ptr, int64_t i, bool is_i64) {
  if (is_i64) {
    return static_cast<const int64_t*>(ptr)[i];
  }
  return static_cast<const int32_t*>(ptr)[i];
}

// Apply (M)RoPE to a normed row in `row` (compute dtype T) and write to `out`
// (storage dtype TOut), matching sglang qsa_mrope_apply step by step.
template <typename T, typename TOut>
__host__ __device__ __forceinline__ void RopeApplyElement(
    const T* row, const float* cos_sin_row, int32_t d, int32_t half, int32_t rotary_dim,
    bool is_neox, const int32_t* axis_map, const int64_t* pos, const float* cos_sin_cache,
    TOut* out, int32_t D) {
  // cos_sin_row is unused; kept for interface symmetry with scalar loops.
  (void)cos_sin_row;
  if (is_neox) {
    if (d < half) {
      const int32_t p = d + half;
      const int64_t axis = axis_map[d];
      const float* cs = cos_sin_cache + pos[axis] * rotary_dim;
      const float c = EagerRound<T>(cs[d]);
      const float s = EagerRound<T>(cs[half + d]);
      const float nd = LoadF(row[d]);
      const float np = LoadF(row[p]);
      out[d] = CastT<TOut>(EagerRound<T>(EagerRound<T>(nd * c) - EagerRound<T>(np * s)));
    } else if (d < rotary_dim) {
      const int32_t p = d - half;
      const int64_t axis = axis_map[p];
      const float* cs = cos_sin_cache + pos[axis] * rotary_dim;
      const float c = EagerRound<T>(cs[p]);
      const float s = EagerRound<T>(cs[half + p]);
      const float nd = LoadF(row[d]);
      const float np = LoadF(row[p]);
      out[d] = CastT<TOut>(EagerRound<T>(EagerRound<T>(nd * c) + EagerRound<T>(np * s)));
    } else {
      out[d] = CastT<TOut>(LoadF(row[d]));
    }
  } else {
    if (d < rotary_dim) {
      const int32_t p = d / 2;
      const int64_t axis = axis_map[p];
      const float* cs = cos_sin_cache + pos[axis] * rotary_dim;
      const float c = EagerRound<T>(cs[p]);
      const float s = EagerRound<T>(cs[half + p]);
      const int32_t q = (d % 2 == 0) ? d + 1 : d - 1;
      const float nd = LoadF(row[d]);
      const float nq = LoadF(row[q]);
      const float t1 = EagerRound<T>(nd * c);
      const float t2 = EagerRound<T>(nq * s);
      out[d] = CastT<TOut>(EagerRound<T>((d % 2 == 0) ? (t1 - t2) : (t1 + t2)));
    } else {
      out[d] = CastT<TOut>(LoadF(row[d]));
    }
  }
  (void)D;
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename T, typename TOut>
void QsaIndexQNormRopeStoreCpu(
    const T* qk, const torch::Tensor& positions, const float* cos_sin_cache,
    const torch::Tensor& axis_map, const T* weight, const torch::Tensor& cache_loc,
    T* key_state_buffer, int64_t* rope_position_buffer, TOut* q_out, int64_t tokens,
    int64_t slots, int64_t num_q_heads, int64_t q_heads_padded, int64_t head_dim,
    int64_t rotary_dim, float eps, bool is_neox) {
  const bool pos_i64 = positions.scalar_type() == at::kLong;
  const bool pos_2d = positions.dim() == 2;
  const int64_t num_axes = pos_2d ? positions.size(0) : 1;
  const int64_t pos_stride = pos_2d ? positions.stride(0) : 1;
  const bool map_i64 = axis_map.scalar_type() == at::kLong;
  const bool loc_i64 = cache_loc.scalar_type() == at::kLong;
  const int64_t half = rotary_dim / 2;
  std::vector<int32_t> axes(static_cast<size_t>(half));
  for (int64_t d = 0; d < half; ++d) {
    axes[d] = static_cast<int32_t>(LoadIdx(axis_map.data_ptr(), d, map_i64));
  }
  std::vector<T> normed(static_cast<size_t>(head_dim));
  for (int64_t t = 0; t < tokens; ++t) {
    int64_t pos[3];
    for (int a = 0; a < 3; ++a) {
      const int64_t ax = a < num_axes ? a : 0;
      const int64_t idx = ax * pos_stride + t;
      pos[a] = LoadIdx(positions.data_ptr(), idx, pos_i64);
    }
    const T* row_base = qk + t * (num_q_heads + 1) * head_dim;
    for (int64_t h = 0; h < q_heads_padded; ++h) {
      TOut* out_row = q_out + (t * q_heads_padded + h) * head_dim;
      if (h >= num_q_heads) {
        for (int64_t d = 0; d < head_dim; ++d) {
          out_row[d] = CastT<TOut>(0.0f);
        }
        continue;
      }
      const T* x = row_base + h * head_dim;
      float ss = 0.0f;
      for (int64_t d = 0; d < head_dim; ++d) {
        const float xv = LoadF(x[d]);
        ss += xv * xv;
      }
      const float nf = RsqrtF(ss / static_cast<float>(head_dim) + eps);
      for (int64_t d = 0; d < head_dim; ++d) {
        const float wf = LoadF(weight[d]);
        normed[d] = CastT<T>(LoadF(x[d]) * nf * (1.0f + wf));
      }
      for (int64_t d = 0; d < head_dim; ++d) {
        RopeApplyElement<T, TOut>(normed.data(), nullptr, static_cast<int32_t>(d),
                                  static_cast<int32_t>(half), static_cast<int32_t>(rotary_dim),
                                  is_neox, axes.data(), pos, cos_sin_cache, out_row,
                                  static_cast<int32_t>(head_dim));
      }
    }
    const int64_t loc = LoadIdx(cache_loc.data_ptr(), t, loc_i64);
    if (loc >= 0 && loc < slots) {
      const T* krow = row_base + num_q_heads * head_dim;
      T* dst = key_state_buffer + loc * head_dim;
      for (int64_t d = 0; d < head_dim; ++d) {
        dst[d] = krow[d];
      }
      for (int a = 0; a < 3; ++a) {
        rope_position_buffer[loc * 3 + a] = pos[a];
      }
    }
  }
}

template <typename T, typename TOut>
void QsaIndexKCompressStoreCpu(
    const T* key_state_buffer, const torch::Tensor& group_locs,
    const int64_t* rope_position_buffer, const float* cos_sin_cache,
    const torch::Tensor& axis_map, const T* weight, const torch::Tensor& write_locs,
    TOut* compressed, int64_t groups, int64_t slots, int64_t head_dim, int64_t compress_ratio,
    int64_t rotary_dim, float eps, bool is_neox) {
  const bool loc_i64 = group_locs.scalar_type() == at::kLong;
  const bool write_i64 = write_locs.scalar_type() == at::kLong;
  const bool map_i64 = axis_map.scalar_type() == at::kLong;
  const int64_t half = rotary_dim / 2;
  std::vector<int32_t> axes(static_cast<size_t>(half));
  for (int64_t d = 0; d < half; ++d) {
    axes[d] = static_cast<int32_t>(LoadIdx(axis_map.data_ptr(), d, map_i64));
  }
  std::vector<T> normed(static_cast<size_t>(head_dim));
  for (int64_t g = 0; g < groups; ++g) {
    const int64_t base = g * compress_ratio;
    const int64_t loc0 = LoadIdx(group_locs.data_ptr(), base, loc_i64);
    for (int64_t d = 0; d < head_dim; ++d) {
      float acc = 0.0f;
      for (int64_t r = 0; r < compress_ratio; ++r) {
        const int64_t loc = LoadIdx(group_locs.data_ptr(), base + r, loc_i64);
        TORCH_CHECK(loc >= 0 && loc < slots, "qsa_index_k_compress_store: slot out of range");
        const float v = LoadF(key_state_buffer[loc * head_dim + d]);
        acc = (r == 0) ? v : acc + v;
      }
      const T m = CastT<T>(acc / static_cast<float>(compress_ratio));
      normed[d] = m;
    }
    float ss = 0.0f;
    for (int64_t d = 0; d < head_dim; ++d) {
      const float v = LoadF(normed[d]);
      ss += v * v;
    }
    const float nf = RsqrtF(ss / static_cast<float>(head_dim) + eps);
    for (int64_t d = 0; d < head_dim; ++d) {
      const float wf = LoadF(weight[d]);
      normed[d] = CastT<T>(LoadF(normed[d]) * nf * (1.0f + wf));
    }
    int64_t pos[3];
    for (int a = 0; a < 3; ++a) {
      pos[a] = rope_position_buffer[loc0 * 3 + a];
    }
    const int64_t write_loc = LoadIdx(write_locs.data_ptr(), g, write_i64);
    TOut* out_row = compressed + write_loc * head_dim;
    for (int64_t d = 0; d < head_dim; ++d) {
      RopeApplyElement<T, TOut>(normed.data(), nullptr, static_cast<int32_t>(d),
                                static_cast<int32_t>(half), static_cast<int32_t>(rotary_dim),
                                is_neox, axes.data(), pos, cos_sin_cache, out_row,
                                static_cast<int32_t>(head_dim));
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA
// ---------------------------------------------------------------------------
template <typename T, typename TOut, int kThreads>
__global__ void QsaIndexQNormRopeStoreKernel(
    const T* __restrict__ qk, const void* __restrict__ positions, const float* __restrict__ cos_sin_cache,
    const void* __restrict__ axis_map, const T* __restrict__ weight,
    const void* __restrict__ cache_loc, T* __restrict__ key_state_buffer,
    int64_t* __restrict__ rope_position_buffer, TOut* __restrict__ q_out, int64_t tokens,
    int64_t slots, int64_t num_q_heads, int64_t q_heads_padded, int64_t head_dim,
    int64_t rotary_dim, float eps, bool is_neox, bool pos_i64, int64_t pos_stride,
    int64_t num_axes, bool map_i64, bool loc_i64) {
  extern __shared__ unsigned char smem_raw[];
  const int64_t token = blockIdx.x;
  if (token >= tokens) {
    return;
  }
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int num_warps = kThreads / 32;
  T* smem_rows = reinterpret_cast<T*>(smem_raw);  // num_warps * head_dim
  T* my_row = smem_rows + warp * head_dim;

  int64_t pos[3];
  for (int a = 0; a < 3; ++a) {
    const int64_t ax = a < num_axes ? a : 0;
    pos[a] = LoadIdx(positions, ax * pos_stride + token, pos_i64);
  }
  const int32_t half = static_cast<int32_t>(rotary_dim / 2);
  const T* row_base = qk + token * (num_q_heads + 1) * head_dim;

  for (int64_t h = warp; h < q_heads_padded; h += num_warps) {
    TOut* out_row = q_out + (token * q_heads_padded + h) * head_dim;
    if (h >= num_q_heads) {
      for (int64_t d = lane; d < head_dim; d += 32) {
        out_row[d] = CastT<TOut>(0.0f);
      }
      continue;
    }
    const T* x = row_base + h * head_dim;
    float ss = 0.0f;
    for (int64_t d = lane; d < head_dim; d += 32) {
      const float xv = LoadF(x[d]);
      ss += xv * xv;
    }
    ss = WarpReduceSum(ss);
    const float nf = RsqrtF(ss / static_cast<float>(head_dim) + eps);
    for (int64_t d = lane; d < head_dim; d += 32) {
      const float wf = LoadF(weight[d]);
      my_row[d] = CastT<T>(LoadF(x[d]) * nf * (1.0f + wf));
    }
    __syncwarp();
    const bool neox = is_neox;
    const float* cos_cache = cos_sin_cache;
    for (int64_t d = lane; d < head_dim; d += 32) {
      if (neox) {
        if (d < half) {
          const int64_t p = d + half;
          const int64_t axis = LoadIdx(axis_map, d, map_i64);
          const float* cs = cos_cache + pos[axis] * rotary_dim;
          const float c = EagerRound<T>(cs[d]);
          const float s = EagerRound<T>(cs[half + d]);
          const float nd = LoadF(my_row[d]);
          const float np = LoadF(my_row[p]);
          out_row[d] = CastT<TOut>(EagerRound<T>(EagerRound<T>(nd * c) - EagerRound<T>(np * s)));
        } else if (d < rotary_dim) {
          const int64_t p = d - half;
          const int64_t axis = LoadIdx(axis_map, p, map_i64);
          const float* cs = cos_cache + pos[axis] * rotary_dim;
          const float c = EagerRound<T>(cs[p]);
          const float s = EagerRound<T>(cs[half + p]);
          const float nd = LoadF(my_row[d]);
          const float np = LoadF(my_row[p]);
          out_row[d] = CastT<TOut>(EagerRound<T>(EagerRound<T>(nd * c) + EagerRound<T>(np * s)));
        } else {
          out_row[d] = CastT<TOut>(LoadF(my_row[d]));
        }
      } else {
        if (d < rotary_dim) {
          const int64_t p = d / 2;
          const int64_t axis = LoadIdx(axis_map, p, map_i64);
          const float* cs = cos_cache + pos[axis] * rotary_dim;
          const float c = EagerRound<T>(cs[p]);
          const float s = EagerRound<T>(cs[half + p]);
          const int64_t q = (d % 2 == 0) ? d + 1 : d - 1;
          const float nd = LoadF(my_row[d]);
          const float nq = LoadF(my_row[q]);
          const float t1 = EagerRound<T>(nd * c);
          const float t2 = EagerRound<T>(nq * s);
          out_row[d] = CastT<TOut>(EagerRound<T>((d % 2 == 0) ? (t1 - t2) : (t1 + t2)));
        } else {
          out_row[d] = CastT<TOut>(LoadF(my_row[d]));
        }
      }
    }
    __syncwarp();
  }

  if (warp == 0) {
    const int64_t loc = LoadIdx(cache_loc, token, loc_i64);
    if (loc >= 0 && loc < slots) {
      const T* krow = row_base + num_q_heads * head_dim;
      T* dst = key_state_buffer + loc * head_dim;
      for (int64_t d = lane; d < head_dim; d += 32) {
        dst[d] = krow[d];
      }
      if (lane < 3) {
        rope_position_buffer[loc * 3 + lane] = pos[lane];
      }
    }
  }
}

template <typename T, typename TOut>
__global__ void QsaIndexKCompressStoreKernel(
    const T* __restrict__ key_state_buffer, const void* __restrict__ group_locs,
    const int64_t* __restrict__ rope_position_buffer, const float* __restrict__ cos_sin_cache,
    const void* __restrict__ axis_map, const T* __restrict__ weight,
    const void* __restrict__ write_locs, TOut* __restrict__ compressed, int64_t groups,
    int64_t slots, int64_t head_dim, int64_t compress_ratio, int64_t rotary_dim, float eps,
    bool is_neox, bool loc_i64, bool write_i64, bool map_i64) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t group = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  if (group >= groups) {
    return;
  }
  extern __shared__ unsigned char smem_raw[];
  T* smem_rows = reinterpret_cast<T*>(smem_raw);  // 4 * head_dim
  T* my_row = smem_rows + warp * head_dim;

  const int64_t base = group * compress_ratio;
  const int64_t loc0 = LoadIdx(group_locs, base, loc_i64);
  const int32_t half = static_cast<int32_t>(rotary_dim / 2);
  for (int64_t d = lane; d < head_dim; d += 32) {
    float acc = 0.0f;
    for (int64_t r = 0; r < compress_ratio; ++r) {
      const int64_t loc = LoadIdx(group_locs, base + r, loc_i64);
      if (loc < 0 || loc >= slots) {
        continue;
      }
      const float v = LoadF(key_state_buffer[loc * head_dim + d]);
      acc = (r == 0) ? v : acc + v;
    }
    my_row[d] = CastT<T>(acc / static_cast<float>(compress_ratio));
  }
  __syncwarp();
  float ss = 0.0f;
  for (int64_t d = lane; d < head_dim; d += 32) {
    const float v = LoadF(my_row[d]);
    ss += v * v;
  }
  ss = WarpReduceSum(ss);
  const float nf = RsqrtF(ss / static_cast<float>(head_dim) + eps);
  for (int64_t d = lane; d < head_dim; d += 32) {
    const float wf = LoadF(weight[d]);
    my_row[d] = CastT<T>(LoadF(my_row[d]) * nf * (1.0f + wf));
  }
  __syncwarp();
  int64_t pos[3];
  for (int a = 0; a < 3; ++a) {
    pos[a] = rope_position_buffer[loc0 * 3 + a];
  }
  const int64_t write_loc = LoadIdx(write_locs, group, write_i64);
  TOut* out_row = compressed + write_loc * head_dim;
  for (int64_t d = lane; d < head_dim; d += 32) {
    if (is_neox) {
      if (d < half) {
        const int64_t p = d + half;
        const int64_t axis = LoadIdx(axis_map, d, map_i64);
        const float* cs = cos_sin_cache + pos[axis] * rotary_dim;
        const float c = EagerRound<T>(cs[d]);
        const float s = EagerRound<T>(cs[half + d]);
        const float nd = LoadF(my_row[d]);
        const float np = LoadF(my_row[p]);
        out_row[d] = CastT<TOut>(EagerRound<T>(EagerRound<T>(nd * c) - EagerRound<T>(np * s)));
      } else if (d < rotary_dim) {
        const int64_t p = d - half;
        const int64_t axis = LoadIdx(axis_map, p, map_i64);
        const float* cs = cos_sin_cache + pos[axis] * rotary_dim;
        const float c = EagerRound<T>(cs[p]);
        const float s = EagerRound<T>(cs[half + p]);
        const float nd = LoadF(my_row[d]);
        const float np = LoadF(my_row[p]);
        out_row[d] = CastT<TOut>(EagerRound<T>(EagerRound<T>(nd * c) + EagerRound<T>(np * s)));
      } else {
        out_row[d] = CastT<TOut>(LoadF(my_row[d]));
      }
    } else {
      if (d < rotary_dim) {
        const int64_t p = d / 2;
        const int64_t axis = LoadIdx(axis_map, p, map_i64);
        const float* cs = cos_sin_cache + pos[axis] * rotary_dim;
        const float c = EagerRound<T>(cs[p]);
        const float s = EagerRound<T>(cs[half + p]);
        const int64_t q = (d % 2 == 0) ? d + 1 : d - 1;
        const float nd = LoadF(my_row[d]);
        const float nq = LoadF(my_row[q]);
        const float t1 = EagerRound<T>(nd * c);
        const float t2 = EagerRound<T>(nq * s);
        out_row[d] = CastT<TOut>(EagerRound<T>((d % 2 == 0) ? (t1 - t2) : (t1 + t2)));
      } else {
        out_row[d] = CastT<TOut>(LoadF(my_row[d]));
      }
    }
  }
}

template <typename T, typename TOut>
void LaunchQsaIndexQ(const torch::Tensor& qk, const torch::Tensor& positions,
                     const torch::Tensor& cos_sin_cache, const torch::Tensor& axis_map,
                     const torch::Tensor& weight, const torch::Tensor& cache_loc,
                     const torch::Tensor& key_state_buffer,
                     const torch::Tensor& rope_position_buffer, const torch::Tensor& q_out,
                     int64_t num_q_heads, int64_t q_heads_padded,
                     int64_t head_dim, int64_t rotary_dim, float eps, bool is_neox,
                     cudaStream_t stream) {
  const int64_t tokens = qk.size(0);
  const bool pos_i64 = positions.scalar_type() == at::kLong;
  const int64_t num_axes = positions.dim() == 2 ? positions.size(0) : 1;
  const int64_t pos_stride = positions.dim() == 2 ? positions.stride(0) : 1;
  const size_t smem = 4 * static_cast<size_t>(head_dim) * sizeof(T);
  QsaIndexQNormRopeStoreKernel<T, TOut, 128><<<static_cast<unsigned int>(tokens), 128, smem, stream>>>(
      reinterpret_cast<const T*>(qk.data_ptr()), positions.data_ptr(),
      cos_sin_cache.data_ptr<float>(), axis_map.data_ptr(),
      reinterpret_cast<const T*>(weight.data_ptr()),
      cache_loc.data_ptr(), reinterpret_cast<T*>(key_state_buffer.data_ptr()),
      rope_position_buffer.data_ptr<int64_t>(), reinterpret_cast<TOut*>(q_out.data_ptr()), tokens,
      key_state_buffer.size(0), num_q_heads, q_heads_padded, head_dim, rotary_dim, eps, is_neox,
      pos_i64, pos_stride, num_axes, axis_map.scalar_type() == at::kLong,
      cache_loc.scalar_type() == at::kLong);
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
}

template <typename T, typename TOut>
void LaunchQsaIndexK(const torch::Tensor& key_state_buffer, const torch::Tensor& group_locs,
                     const torch::Tensor& rope_position_buffer, const torch::Tensor& cos_sin_cache,
                     const torch::Tensor& axis_map, const torch::Tensor& weight,
                     const torch::Tensor& write_locs, const torch::Tensor& compressed,
                     int64_t groups,
                     int64_t head_dim, int64_t compress_ratio, int64_t rotary_dim, float eps,
                     bool is_neox, cudaStream_t stream) {
  const size_t smem = 4 * static_cast<size_t>(head_dim) * sizeof(T);
  const int blocks = static_cast<int>((groups + 3) / 4);
  QsaIndexKCompressStoreKernel<T, TOut><<<blocks, 128, smem, stream>>>(
      reinterpret_cast<const T*>(key_state_buffer.data_ptr()), group_locs.data_ptr(),
      rope_position_buffer.data_ptr<int64_t>(), cos_sin_cache.data_ptr<float>(),
      axis_map.data_ptr(), reinterpret_cast<const T*>(weight.data_ptr()), write_locs.data_ptr(),
      reinterpret_cast<TOut*>(compressed.data_ptr()), groups, key_state_buffer.size(0), head_dim,
      compress_ratio, rotary_dim, eps, is_neox, group_locs.scalar_type() == at::kLong,
      write_locs.scalar_type() == at::kLong, axis_map.scalar_type() == at::kLong);
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
}

void CheckIndexTensor(const torch::Tensor& t, const char* name, const torch::Device& device) {
  TORCH_CHECK(t.is_cpu() || t.is_cuda(), "tinyops.qsa_indexer: ", name,
              " must be on CPU or CUDA, got ", t.device());
  TORCH_CHECK(t.device() == device, "tinyops.qsa_indexer: ", name, " must be on ", device,
              ", got ", t.device());
  TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong,
              "tinyops.qsa_indexer: ", name, " must be int32/int64, got ", t.scalar_type());
  TORCH_CHECK(t.is_contiguous(), "tinyops.qsa_indexer: ", name, " must be contiguous");
}

bool IsFloatOrHalf(const at::ScalarType dt) {
  return dt == at::kFloat || dt == at::kHalf || dt == at::kBFloat16;
}

}  // namespace

torch::Tensor QsaIndexQNormRopeStore(
    const torch::Tensor& qk, const torch::Tensor& positions, const torch::Tensor& cos_sin_cache,
    const torch::Tensor& axis_map, const torch::Tensor& weight, const torch::Tensor& cache_loc,
    const torch::Tensor& key_state_buffer, const torch::Tensor& rope_position_buffer,
    int64_t num_q_heads, int64_t rotary_dim, double eps, bool is_neox_style,
    const std::optional<int64_t>& q_heads_padded_opt,
    const std::optional<at::ScalarType>& out_dtype_opt) {
  TORCH_CHECK(qk.is_cpu() || qk.is_cuda(), "tinyops.qsa_index_q_norm_rope_store: expected CPU or CUDA tensor");
  const auto device = qk.device();
  TORCH_CHECK(IsFloatOrHalf(qk.scalar_type()),
              "tinyops.qsa_index_q_norm_rope_store: qk must be float32/float16/bfloat16, got ",
              qk.scalar_type());
  TORCH_CHECK(qk.dim() == 2 && qk.is_contiguous(), "tinyops.qsa_index_q_norm_rope_store: qk must be contiguous 2-D");
  TORCH_CHECK(weight.dim() == 1 && weight.is_contiguous() && weight.device() == device &&
                  weight.scalar_type() == qk.scalar_type(),
              "tinyops.qsa_index_q_norm_rope_store: weight must be contiguous 1-D with qk's dtype/device");
  const int64_t head_dim = weight.size(0);
  const int64_t tokens = qk.size(0);
  TORCH_CHECK(num_q_heads > 0, "tinyops.qsa_index_q_norm_rope_store: num_q_heads must be positive");
  TORCH_CHECK(qk.size(1) == (num_q_heads + 1) * head_dim,
              "tinyops.qsa_index_q_norm_rope_store: qk.shape[1] must be (num_q_heads + 1) * head_dim");
  TORCH_CHECK(rotary_dim > 0 && rotary_dim % 2 == 0 && rotary_dim <= head_dim,
              "tinyops.qsa_index_q_norm_rope_store: invalid rotary_dim ", rotary_dim);
  TORCH_CHECK(cos_sin_cache.dim() == 2 && cos_sin_cache.is_contiguous() &&
                  cos_sin_cache.scalar_type() == at::kFloat && cos_sin_cache.device() == device &&
                  cos_sin_cache.size(1) == rotary_dim,
              "tinyops.qsa_index_q_norm_rope_store: cos_sin_cache must be contiguous fp32 (cap, rotary_dim)");
  TORCH_CHECK(axis_map.dim() == 1 && axis_map.numel() == rotary_dim / 2,
              "tinyops.qsa_index_q_norm_rope_store: axis_map must have rotary_dim / 2 entries");
  CheckIndexTensor(axis_map, "axis_map", device);
  TORCH_CHECK(positions.dim() == 1 || (positions.dim() == 2 && positions.size(0) <= 3),
              "tinyops.qsa_index_q_norm_rope_store: positions must be (T,) or (num_axes, T)");
  TORCH_CHECK(positions.device() == device, "tinyops.qsa_index_q_norm_rope_store: positions device mismatch");
  TORCH_CHECK(positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong,
              "tinyops.qsa_index_q_norm_rope_store: positions must be int32/int64");
  TORCH_CHECK(positions.stride(-1) == 1, "tinyops.qsa_index_q_norm_rope_store: positions must be contiguous over T");
  TORCH_CHECK(positions.size(-1) == tokens, "tinyops.qsa_index_q_norm_rope_store: positions length must match tokens");
  CheckIndexTensor(cache_loc, "cache_loc", device);
  TORCH_CHECK(cache_loc.dim() == 1 && cache_loc.numel() == tokens,
              "tinyops.qsa_index_q_norm_rope_store: cache_loc must be (T,)");
  TORCH_CHECK(key_state_buffer.dim() == 2 && key_state_buffer.size(1) == head_dim &&
                  key_state_buffer.is_contiguous() && key_state_buffer.device() == device &&
                  key_state_buffer.scalar_type() == qk.scalar_type(),
              "tinyops.qsa_index_q_norm_rope_store: key_state_buffer must be contiguous (slots, D) with qk dtype");
  TORCH_CHECK(rope_position_buffer.dim() == 2 && rope_position_buffer.size(1) == 3 &&
                  rope_position_buffer.scalar_type() == at::kLong &&
                  rope_position_buffer.is_contiguous() && rope_position_buffer.device() == device,
              "tinyops.qsa_index_q_norm_rope_store: rope_position_buffer must be contiguous int64 (slots, 3)");
  const int64_t q_heads_padded = q_heads_padded_opt.value_or(num_q_heads);
  TORCH_CHECK(q_heads_padded >= num_q_heads,
              "tinyops.qsa_index_q_norm_rope_store: q_heads_padded must be >= num_q_heads");
  const at::ScalarType out_dtype = out_dtype_opt.value_or(qk.scalar_type());
  TORCH_CHECK(out_dtype == qk.scalar_type() || out_dtype == at::kFloat8_e4m3fn,
              "tinyops.qsa_index_q_norm_rope_store: out_dtype must match qk.dtype or float8_e4m3fn");

  auto q_out = torch::empty({tokens, q_heads_padded, head_dim},
                            qk.options().dtype(out_dtype));
  if (tokens == 0) {
    return q_out;
  }
  const float eps_f = static_cast<float>(eps);

  auto run = [&](auto tag_in, auto tag_out) {
    using T = decltype(tag_in);
    using TOut = decltype(tag_out);
    if (qk.is_cuda()) {
      LaunchQsaIndexQ<T, TOut>(qk, positions, cos_sin_cache, axis_map, weight, cache_loc,
                               key_state_buffer, rope_position_buffer, q_out, num_q_heads,
                               q_heads_padded, head_dim, rotary_dim, eps_f, is_neox_style,
                               at::cuda::getCurrentCUDAStream());
    } else {
      QsaIndexQNormRopeStoreCpu<T, TOut>(
          reinterpret_cast<const T*>(qk.data_ptr()), positions, cos_sin_cache.data_ptr<float>(),
          axis_map, reinterpret_cast<const T*>(weight.data_ptr()), cache_loc,
          reinterpret_cast<T*>(key_state_buffer.data_ptr()),
          rope_position_buffer.data_ptr<int64_t>(), reinterpret_cast<TOut*>(q_out.data_ptr()),
          tokens, key_state_buffer.size(0), num_q_heads, q_heads_padded, head_dim, rotary_dim,
          eps_f, is_neox_style);
    }
  };
  std::optional<c10::cuda::CUDAGuard> guard;
  if (qk.is_cuda()) {
    guard.emplace(qk.device());
  }
  if (out_dtype == at::kFloat8_e4m3fn) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, qk.scalar_type(),
                                    "qsa_index_q_norm_rope_store", [&] {
                                      run(scalar_t{}, c10::Float8_e4m3fn{});
                                    });
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, qk.scalar_type(),
                                    "qsa_index_q_norm_rope_store", [&] {
                                      run(scalar_t{}, scalar_t{});
                                    });
  }
  return q_out;
}

void QsaIndexKCompressStore(
    const torch::Tensor& key_state_buffer, const torch::Tensor& group_locs,
    const torch::Tensor& rope_position_buffer, const torch::Tensor& cos_sin_cache,
    const torch::Tensor& axis_map, const torch::Tensor& weight, const torch::Tensor& write_locs,
    const torch::Tensor& compressed_k_buffer, int64_t compress_ratio, int64_t rotary_dim,
    double eps, bool is_neox_style) {
  TORCH_CHECK(key_state_buffer.is_cpu() || key_state_buffer.is_cuda(),
              "tinyops.qsa_index_k_compress_store: expected CPU or CUDA tensor");
  const auto device = key_state_buffer.device();
  TORCH_CHECK(IsFloatOrHalf(key_state_buffer.scalar_type()),
              "tinyops.qsa_index_k_compress_store: key_state_buffer must be float32/float16/bfloat16");
  TORCH_CHECK(key_state_buffer.dim() == 2 && key_state_buffer.is_contiguous(),
              "tinyops.qsa_index_k_compress_store: key_state_buffer must be contiguous 2-D");
  const int64_t head_dim = key_state_buffer.size(1);
  const int64_t slots = key_state_buffer.size(0);
  TORCH_CHECK(weight.dim() == 1 && weight.numel() == head_dim && weight.is_contiguous() &&
                  weight.device() == device && weight.scalar_type() == key_state_buffer.scalar_type(),
              "tinyops.qsa_index_k_compress_store: weight must match key_state_buffer (D,)");
  TORCH_CHECK(compress_ratio > 0 && compress_ratio <= 16,
              "tinyops.qsa_index_k_compress_store: invalid compress_ratio ", compress_ratio);
  TORCH_CHECK(rotary_dim > 0 && rotary_dim % 2 == 0 && rotary_dim <= head_dim,
              "tinyops.qsa_index_k_compress_store: invalid rotary_dim ", rotary_dim);
  CheckIndexTensor(group_locs, "group_locs", device);
  TORCH_CHECK(group_locs.dim() == 2 && group_locs.size(1) == compress_ratio,
              "tinyops.qsa_index_k_compress_store: group_locs must be (groups, compress_ratio)");
  CheckIndexTensor(write_locs, "write_locs", device);
  TORCH_CHECK(write_locs.dim() == 1 && write_locs.size(0) == group_locs.size(0),
              "tinyops.qsa_index_k_compress_store: write_locs must be (groups,)");
  TORCH_CHECK(rope_position_buffer.dim() == 2 && rope_position_buffer.size(0) == slots &&
                  rope_position_buffer.size(1) == 3 && rope_position_buffer.scalar_type() == at::kLong &&
                  rope_position_buffer.is_contiguous() && rope_position_buffer.device() == device,
              "tinyops.qsa_index_k_compress_store: rope_position_buffer must be contiguous int64 (slots, 3)");
  TORCH_CHECK(cos_sin_cache.dim() == 2 && cos_sin_cache.is_contiguous() &&
                  cos_sin_cache.scalar_type() == at::kFloat && cos_sin_cache.device() == device &&
                  cos_sin_cache.size(1) == rotary_dim,
              "tinyops.qsa_index_k_compress_store: cos_sin_cache must be contiguous fp32 (cap, rotary_dim)");
  CheckIndexTensor(axis_map, "axis_map", device);
  TORCH_CHECK(axis_map.dim() == 1 && axis_map.numel() == rotary_dim / 2,
              "tinyops.qsa_index_k_compress_store: axis_map must have rotary_dim / 2 entries");
  TORCH_CHECK(compressed_k_buffer.dim() == 2 && compressed_k_buffer.size(1) == head_dim &&
                  compressed_k_buffer.is_contiguous() && compressed_k_buffer.device() == device,
              "tinyops.qsa_index_k_compress_store: compressed_k_buffer must be contiguous (slots, D)");
  const bool out_fp8 = compressed_k_buffer.scalar_type() == at::kFloat8_e4m3fn;
  TORCH_CHECK(out_fp8 || compressed_k_buffer.scalar_type() == key_state_buffer.scalar_type(),
              "tinyops.qsa_index_k_compress_store: compressed_k_buffer dtype must match key_state_buffer or be float8_e4m3fn");
  const int64_t groups = group_locs.size(0);
  if (groups == 0) {
    return;
  }
  const float eps_f = static_cast<float>(eps);
  std::optional<c10::cuda::CUDAGuard> guard;
  if (key_state_buffer.is_cuda()) {
    guard.emplace(device);
  }
  auto run = [&](auto tag_in, auto tag_out) {
    using T = decltype(tag_in);
    using TOut = decltype(tag_out);
    if (key_state_buffer.is_cuda()) {
      LaunchQsaIndexK<T, TOut>(key_state_buffer, group_locs, rope_position_buffer, cos_sin_cache,
                               axis_map, weight, write_locs, compressed_k_buffer, groups, head_dim,
                               compress_ratio, rotary_dim, eps_f, is_neox_style,
                               at::cuda::getCurrentCUDAStream());
    } else {
      QsaIndexKCompressStoreCpu<T, TOut>(
          reinterpret_cast<const T*>(key_state_buffer.data_ptr()), group_locs,
          rope_position_buffer.data_ptr<int64_t>(), cos_sin_cache.data_ptr<float>(), axis_map,
          reinterpret_cast<const T*>(weight.data_ptr()), write_locs,
          reinterpret_cast<TOut*>(compressed_k_buffer.data_ptr()), groups, slots, head_dim,
          compress_ratio, rotary_dim, eps_f, is_neox_style);
    }
  };
  if (out_fp8) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, key_state_buffer.scalar_type(),
                                    "qsa_index_k_compress_store", [&] {
                                      run(scalar_t{}, c10::Float8_e4m3fn{});
                                    });
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, key_state_buffer.scalar_type(),
                                    "qsa_index_k_compress_store", [&] {
                                      run(scalar_t{}, scalar_t{});
                                    });
  }
}

}  // namespace tinyops
