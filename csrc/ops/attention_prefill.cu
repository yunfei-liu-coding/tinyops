/*!
 * \file tinyops/attention_prefill.cu
 * \brief Causal / non-causal GQA attention prefill (padded & ragged) in a
 *        FlashAttention-style tiled online-softmax kernel.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include <ATen/Dispatch.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

// ---------------------------------------------------------------------------
// Type conversion helpers (float / __half / __nv_bfloat16)
// ---------------------------------------------------------------------------
template <typename T>
struct Conv;

template <>
struct Conv<float> {
  static __device__ __forceinline__ float ToFloat(float x) { return x; }
  static __device__ __forceinline__ float FromFloat(float x) { return x; }
};

template <>
struct Conv<__half> {
  static __device__ __forceinline__ float ToFloat(__half x) { return __half2float(x); }
  static __device__ __forceinline__ __half FromFloat(float x) { return __float2half_rn(x); }
  static __device__ __forceinline__ void Unpack2(uint32_t raw, float& a, float& b) {
    __half2 h = *reinterpret_cast<const __half2*>(&raw);
    float2 f = __half22float2(h);
    a = f.x;
    b = f.y;
  }
  static __device__ __forceinline__ void Unpack4(uint2 raw, float out[4]) {
    Unpack2(raw.x, out[0], out[1]);
    Unpack2(raw.y, out[2], out[3]);
  }
  static __device__ __forceinline__ void Unpack8(uint4 raw, float out[8]) {
    Unpack2(raw.x, out[0], out[1]);
    Unpack2(raw.y, out[2], out[3]);
    Unpack2(raw.z, out[4], out[5]);
    Unpack2(raw.w, out[6], out[7]);
  }
  static __device__ __forceinline__ void PackStore2(__half* dst, float a, float b) {
    *reinterpret_cast<__half2*>(dst) = __floats2half2_rn(a, b);
  }
};

template <>
struct Conv<__nv_bfloat16> {
  static __device__ __forceinline__ float ToFloat(__nv_bfloat16 x) { return __bfloat162float(x); }
  static __device__ __forceinline__ __nv_bfloat16 FromFloat(float x) {
    return __float2bfloat16_rn(x);
  }
  static __device__ __forceinline__ void Unpack2(uint32_t raw, float& a, float& b) {
    __nv_bfloat162 h = *reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f = __bfloat1622float2(h);
    a = f.x;
    b = f.y;
  }
  static __device__ __forceinline__ void Unpack4(uint2 raw, float out[4]) {
    Unpack2(raw.x, out[0], out[1]);
    Unpack2(raw.y, out[2], out[3]);
  }
  static __device__ __forceinline__ void Unpack8(uint4 raw, float out[8]) {
    Unpack2(raw.x, out[0], out[1]);
    Unpack2(raw.y, out[2], out[3]);
    Unpack2(raw.z, out[4], out[5]);
    Unpack2(raw.w, out[6], out[7]);
  }
  static __device__ __forceinline__ void PackStore2(__nv_bfloat16* dst, float a, float b) {
    *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(a, b);
  }
};

__device__ __forceinline__ int64_t LoadIndex(const void* p, bool is64, int64_t i) {
  if (is64) {
    return static_cast<const int64_t*>(p)[i];
  }
  return static_cast<const int32_t*>(p)[i];
}

struct AttentionPrefillParams {
  int64_t seq_q_len;
  int64_t seq_k_len;
  int Hq;
  int Hk;
  int group;
  int num_batches;
  int heads_per_cta;
  bool is_ragged;
  bool is_causal;
  bool idx_is64;
  bool is_paged;
  bool bt_is64;
  bool pl_is64;
  int64_t block_size;
  int64_t max_blocks;
  bool split_k;
  int num_kv_splits;
  int64_t total_q;
  float sm_scale;
  const float* sink;
  const void* k_cache;
  const void* v_cache;
  const void* block_tables;
  const void* prefix_lens;
  float* partial_out;
  float* partial_m;
  float* partial_l;
};

// Per-sequence key/value row pointers: prefix keys come straight from the paged
// KV cache (no host gather), suffix keys from the contiguous ragged suffix rows.
template <typename T>
__device__ __forceinline__ void KvRowPtrs(const AttentionPrefillParams& p, int64_t b, int hkv,
                                          int64_t prefix_len, int64_t k_row, const T* k_base,
                                          const T* v_base, int64_t kv_row_stride, int64_t D,
                                          const T*& k_ptr, const T*& v_ptr) {
  if (p.is_paged && k_row < prefix_len) {
    const int64_t blk =
        LoadIndex(p.block_tables, p.bt_is64, b * p.max_blocks + k_row / p.block_size);
    const int64_t off = k_row % p.block_size;
    const int64_t base = ((blk * p.Hk + hkv) * p.block_size + off) * D;
    k_ptr = reinterpret_cast<const T*>(p.k_cache) + base;
    v_ptr = reinterpret_cast<const T*>(p.v_cache) + base;
  } else {
    const int64_t row = k_row - prefix_len;
    k_ptr = k_base + row * kv_row_stride;
    v_ptr = v_base + row * kv_row_stride;
  }
}

// ---------------------------------------------------------------------------
// CUDA kernel
// ---------------------------------------------------------------------------
template <typename T, int kD, int kBQ, int kBK>
__global__ void __launch_bounds__(128) AttentionPrefillKernel(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
    T* __restrict__ out, const AttentionPrefillParams p, const void* __restrict__ cu_q,
    const void* __restrict__ cu_k) {
  constexpr int kThreads = 128;
  constexpr int kWarps = 4;
  constexpr int kRowsPerWarp = kBQ / kWarps;
  constexpr int kKeysPerLane = kBK / 32;
  constexpr int kDPerLane = (kD + 31) / 32;
  constexpr bool kIsFloat = std::is_same_v<T, float>;
  constexpr int kQPad = kBQ + (kIsFloat ? 4 : 8);
  constexpr int kKPad = kBK + 2;
  constexpr int kPPad = kBQ + 4;

  // ---- locate (batch, q tile) ----
  int64_t b = 0;
  int64_t q_seq_start = 0;
  int64_t q_local_start = 0;
  int64_t q_len = 0;
  int64_t k_seq_start = 0;
  int64_t k_len = 0;
  int64_t prefix_len = 0;
  if (p.is_ragged) {
    int64_t tile = blockIdx.x;
    int found = -1;
    for (int bi = 0; bi < p.num_batches; ++bi) {
      const int64_t s = LoadIndex(cu_q, p.idx_is64, bi);
      const int64_t e = LoadIndex(cu_q, p.idx_is64, bi + 1);
      const int64_t len = e - s;
      const int64_t nt = (len + kBQ - 1) / kBQ;
      if (tile < nt) {
        found = bi;
        q_seq_start = s;
        q_local_start = tile * kBQ;
        q_len = len;
        break;
      }
      tile -= nt;
    }
    if (found < 0) {
      return;
    }
    b = found;
    if (p.is_paged) {
      prefix_len = LoadIndex(p.prefix_lens, p.pl_is64, b);
      k_seq_start = q_seq_start;  // suffix KV rows align with the query rows
      k_len = prefix_len + q_len;
    } else {
      const void* cu_k_use = (cu_k != nullptr) ? cu_k : cu_q;
      const int64_t ks = LoadIndex(cu_k_use, p.idx_is64, b);
      const int64_t ke = LoadIndex(cu_k_use, p.idx_is64, b + 1);
      k_seq_start = ks;
      k_len = ke - ks;
    }
  } else {
    b = blockIdx.z;
    // Heaviest (largest q_local_start) tiles first to reduce causal tail latency.
    q_local_start = static_cast<int64_t>(gridDim.x - 1 - blockIdx.x) * kBQ;
    q_len = p.seq_q_len;
    k_seq_start = 0;
    k_len = p.seq_k_len;
  }
  const int hq = static_cast<int>(blockIdx.y);
  const int hkv = hq / p.group;

  const T* q_base;
  const T* k_base;
  const T* v_base;
  T* o_base;
  int64_t q_row_stride;
  int64_t kv_row_stride;
  int64_t o_row_stride;
  if (p.is_ragged) {
    q_base = q + ((q_seq_start + q_local_start) * p.Hq + hq) * kD;
    k_base = k + (k_seq_start * p.Hk + hkv) * kD;
    v_base = v + (k_seq_start * p.Hk + hkv) * kD;
    o_base = out + ((q_seq_start + q_local_start) * p.Hq + hq) * kD;
    q_row_stride = static_cast<int64_t>(p.Hq) * kD;
    kv_row_stride = static_cast<int64_t>(p.Hk) * kD;
    o_row_stride = static_cast<int64_t>(p.Hq) * kD;
  } else {
    q_base = q + ((b * p.Hq + hq) * p.seq_q_len + q_local_start) * kD;
    k_base = k + (b * p.Hk + hkv) * p.seq_k_len * kD;
    v_base = v + (b * p.Hk + hkv) * p.seq_k_len * kD;
    o_base = out + ((b * p.Hq + hq) * p.seq_q_len + q_local_start) * kD;
    q_row_stride = kD;
    kv_row_stride = kD;
    o_row_stride = kD;
  }

  // ---- causal key limit (bottom-right aligned when q_len != k_len) ----
  int64_t k_limit;
  if (p.is_causal) {
    const int64_t q_last = std::min(q_local_start + kBQ, q_len) - 1;
    if (q_last < 0) {
      k_limit = 0;
    } else {
      const int64_t lim = q_last + (k_len - q_len) + 1;
      k_limit = std::min(k_len, lim);
      if (k_limit < 0) {
        k_limit = 0;
      }
    }
  } else {
    k_limit = k_len;
  }
  const int num_kv_tiles = static_cast<int>((k_limit + kBK - 1) / kBK);
  int tile_begin = 0;
  int tile_end = num_kv_tiles;
  const int split = p.split_k ? static_cast<int>(blockIdx.z) : 0;
  if (p.split_k) {
    const int tiles_per_split = (num_kv_tiles + p.num_kv_splits - 1) / p.num_kv_splits;
    tile_begin = split * tiles_per_split;
    tile_end = min(num_kv_tiles, tile_begin + tiles_per_split);
  }

  // ---- shared memory ----
  extern __shared__ char smem_raw[];
  T* sQ = reinterpret_cast<T*>(smem_raw);
  T* sK = sQ + kD * kQPad;
  T* sV = sK + kD * kKPad;
  float* sP = reinterpret_cast<float*>(sV + kBK * kD);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_base_warp = warp * kRowsPerWarp;

  if (p.split_k && tile_begin >= tile_end) {
    // Empty split (fewer KV tiles than splits): publish neutral partials.
    for (int r = 0; r < kRowsPerWarp; ++r) {
      const int row = row_base_warp + r;
      if (q_local_start + row >= q_len) {
        continue;
      }
      const int64_t row_global = q_seq_start + q_local_start + row;
      const int64_t idx =
          (static_cast<int64_t>(split) * p.total_q + row_global) * p.Hq + hq;
      p.partial_m[idx] = -INFINITY;
      p.partial_l[idx] = 0.f;
    }
    return;
  }

  // ---- load Q tile (transposed: sQ[d][row]) ----
  if constexpr (kIsFloat) {
    constexpr int kQChunks = kD / 4;
    constexpr int kQTasks = kBQ * kQChunks;
    for (int t = tid; t < kQTasks; t += kThreads) {
      const int row = t % kBQ;
      const int d0 = (t / kBQ) * 4;
      float4 val = make_float4(0.f, 0.f, 0.f, 0.f);
      if (q_local_start + row < q_len) {
        val = *reinterpret_cast<const float4*>(q_base + static_cast<int64_t>(row) * q_row_stride + d0);
      }
      sQ[(d0 + 0) * kQPad + row] = val.x;
      sQ[(d0 + 1) * kQPad + row] = val.y;
      sQ[(d0 + 2) * kQPad + row] = val.z;
      sQ[(d0 + 3) * kQPad + row] = val.w;
    }
  } else {
    constexpr int kPairs = kBQ / 2;
    constexpr int kChunks = kD / 8;
    constexpr int kTasks = kPairs * kChunks;
    for (int t = tid; t < kTasks; t += kThreads) {
      const int pr = t % kPairs;
      const int d0 = (t / kPairs) * 8;
      uint4 ra = make_uint4(0u, 0u, 0u, 0u);
      uint4 rb = make_uint4(0u, 0u, 0u, 0u);
      if (q_local_start + 2 * pr < q_len) {
        ra = *reinterpret_cast<const uint4*>(
            q_base + static_cast<int64_t>(2 * pr) * q_row_stride + d0);
      }
      if (q_local_start + 2 * pr + 1 < q_len) {
        rb = *reinterpret_cast<const uint4*>(
            q_base + static_cast<int64_t>(2 * pr + 1) * q_row_stride + d0);
      }
      float fa[8];
      float fb[8];
      Conv<T>::Unpack8(ra, fa);
      Conv<T>::Unpack8(rb, fb);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        Conv<T>::PackStore2(&sQ[(d0 + i) * kQPad + 2 * pr], fa[i], fb[i]);
      }
    }
  }

  // ---- online softmax state ----
  float m[kRowsPerWarp];
  float l[kRowsPerWarp];
  float o[kRowsPerWarp][kDPerLane];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    m[r] = -INFINITY;
    l[r] = 0.f;
#pragma unroll
    for (int dd = 0; dd < kDPerLane; ++dd) {
      o[r][dd] = 0.f;
    }
  }

  for (int tile = tile_begin; tile < tile_end; ++tile) {
    const int64_t k_tile_start = static_cast<int64_t>(tile) * kBK;
    __syncthreads();

    // ---- load K tile (transposed: sK[d][kk]) and V tile (sV[kk][d]) ----
    if constexpr (kIsFloat) {
      constexpr int kChunks = kD / 4;
      constexpr int kTasks = kBK * kChunks;
      for (int t = tid; t < kTasks; t += kThreads) {
        const int kk = t % kBK;
        const int d0 = (t / kBK) * 4;
        const int64_t k_row = k_tile_start + kk;
        float4 val = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k_row < k_limit) {
          const T* k_ptr;
          const T* v_ptr;
          KvRowPtrs<T>(p, b, hkv, prefix_len, k_row, k_base, v_base, kv_row_stride, kD, k_ptr,
                       v_ptr);
          val = *reinterpret_cast<const float4*>(k_ptr + d0);
        }
        sK[(d0 + 0) * kKPad + kk] = val.x;
        sK[(d0 + 1) * kKPad + kk] = val.y;
        sK[(d0 + 2) * kKPad + kk] = val.z;
        sK[(d0 + 3) * kKPad + kk] = val.w;
      }
    } else {
      constexpr int kPairs = kBK / 2;
      constexpr int kChunks = kD / 8;
      constexpr int kTasks = kPairs * kChunks;
      for (int t = tid; t < kTasks; t += kThreads) {
        const int pr = t % kPairs;
        const int d0 = (t / kPairs) * 8;
        const int64_t k_row0 = k_tile_start + 2 * pr;
        const int64_t k_row1 = k_row0 + 1;
        uint4 ra = make_uint4(0u, 0u, 0u, 0u);
        uint4 rb = make_uint4(0u, 0u, 0u, 0u);
        if (k_row0 < k_limit) {
          const T* k_ptr;
          const T* v_ptr;
          KvRowPtrs<T>(p, b, hkv, prefix_len, k_row0, k_base, v_base, kv_row_stride, kD, k_ptr,
                       v_ptr);
          ra = *reinterpret_cast<const uint4*>(k_ptr + d0);
        }
        if (k_row1 < k_limit) {
          const T* k_ptr;
          const T* v_ptr;
          KvRowPtrs<T>(p, b, hkv, prefix_len, k_row1, k_base, v_base, kv_row_stride, kD, k_ptr,
                       v_ptr);
          rb = *reinterpret_cast<const uint4*>(k_ptr + d0);
        }
        float fa[8];
        float fb[8];
        Conv<T>::Unpack8(ra, fa);
        Conv<T>::Unpack8(rb, fb);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          Conv<T>::PackStore2(&sK[(d0 + i) * kKPad + 2 * pr], fa[i], fb[i]);
        }
      }
    }
    {
      constexpr int kVElems = 16 / sizeof(T);
      constexpr int kChunks = kD / kVElems;
      constexpr int kTasks = kBK * kChunks;
      for (int t = tid; t < kTasks; t += kThreads) {
        const int kk = t / kChunks;
        const int d0 = (t % kChunks) * kVElems;
        const int64_t k_row = k_tile_start + kk;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (k_row < k_limit) {
          const T* k_ptr;
          const T* v_ptr;
          KvRowPtrs<T>(p, b, hkv, prefix_len, k_row, k_base, v_base, kv_row_stride, kD, k_ptr,
                       v_ptr);
          raw = *reinterpret_cast<const uint4*>(v_ptr + d0);
        }
        *reinterpret_cast<uint4*>(&sV[kk * kD + d0]) = raw;
      }
    }
    __syncthreads();

    // ---- QK^T scores (complete dot products held per lane) ----
    float acc[kRowsPerWarp][kKeysPerLane];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
      for (int j = 0; j < kKeysPerLane; ++j) {
        acc[r][j] = 0.f;
      }
    }
    for (int d = 0; d < kD; ++d) {
      float qv[kRowsPerWarp];
      float kv[kKeysPerLane];
      if constexpr (kIsFloat) {
        if constexpr (kRowsPerWarp == 2) {
          const float2 t = *reinterpret_cast<const float2*>(&sQ[d * kQPad + row_base_warp]);
          qv[0] = t.x;
          qv[1] = t.y;
        } else {
#pragma unroll
          for (int r4 = 0; r4 < kRowsPerWarp / 4; ++r4) {
            const float4 t =
                *reinterpret_cast<const float4*>(&sQ[d * kQPad + row_base_warp + r4 * 4]);
            qv[r4 * 4 + 0] = t.x;
            qv[r4 * 4 + 1] = t.y;
            qv[r4 * 4 + 2] = t.z;
            qv[r4 * 4 + 3] = t.w;
          }
        }
        if constexpr (kKeysPerLane == 2) {
          const float2 t = *reinterpret_cast<const float2*>(&sK[d * kKPad + lane * 2]);
          kv[0] = t.x;
          kv[1] = t.y;
        } else {
          kv[0] = sK[d * kKPad + lane];
        }
      } else {
        if constexpr (kRowsPerWarp == 8) {
          const uint4 qraw = *reinterpret_cast<const uint4*>(&sQ[d * kQPad + row_base_warp]);
          float qf[8];
          Conv<T>::Unpack8(qraw, qf);
#pragma unroll
          for (int r = 0; r < kRowsPerWarp; ++r) {
            qv[r] = qf[r];
          }
        } else if constexpr (kRowsPerWarp == 4) {
          const uint2 qraw = *reinterpret_cast<const uint2*>(&sQ[d * kQPad + row_base_warp]);
          float qf[4];
          Conv<T>::Unpack4(qraw, qf);
#pragma unroll
          for (int r = 0; r < kRowsPerWarp; ++r) {
            qv[r] = qf[r];
          }
        } else {
          const uint32_t qraw = *reinterpret_cast<const uint32_t*>(&sQ[d * kQPad + row_base_warp]);
          Conv<T>::Unpack2(qraw, qv[0], qv[1]);
        }
        if constexpr (kKeysPerLane == 2) {
          const uint32_t kraw = *reinterpret_cast<const uint32_t*>(&sK[d * kKPad + lane * 2]);
          Conv<T>::Unpack2(kraw, kv[0], kv[1]);
        } else {
          kv[0] = Conv<T>::ToFloat(sK[d * kKPad + lane]);
        }
      }
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
        for (int j = 0; j < kKeysPerLane; ++j) {
          acc[r][j] += qv[r] * kv[j];
        }
      }
    }

    // ---- mask + online softmax + write P to shared ----
    float alpha[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      const int q_pos = static_cast<int>(q_local_start) + row_base_warp + r;
      float local_max = -INFINITY;
#pragma unroll
      for (int j = 0; j < kKeysPerLane; ++j) {
        const int k_pos = static_cast<int>(k_tile_start) + lane * kKeysPerLane + j;
        float s = acc[r][j] * p.sm_scale;
        bool valid = (q_pos < q_len) && (k_pos < k_limit);
        if (p.is_causal && k_pos > q_pos + static_cast<int>(k_len - q_len)) {
          valid = false;
        }
        if (!valid) {
          s = -INFINITY;
        }
        acc[r][j] = s;
        local_max = fmaxf(local_max, s);
      }
      float tile_max = local_max;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, off));
      }
      const float m_new = fmaxf(m[r], tile_max);
      const float a = (m[r] > -INFINITY && m_new > -INFINITY) ? __expf(m[r] - m_new) : 0.f;
      float local_sum = 0.f;
#pragma unroll
      for (int j = 0; j < kKeysPerLane; ++j) {
        const float s = acc[r][j];
        const float pv = (s > -INFINITY && m_new > -INFINITY) ? __expf(s - m_new) : 0.f;
        local_sum += pv;
        const int k_idx = lane * kKeysPerLane + j;
        sP[k_idx * kPPad + row_base_warp + r] = pv;
      }
      float tile_sum = local_sum;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, off);
      }
      l[r] = l[r] * a + tile_sum;
      m[r] = m_new;
      alpha[r] = a;
    }
    __syncthreads();

    // ---- P @ V ----
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
      for (int dd = 0; dd < kDPerLane; ++dd) {
        o[r][dd] *= alpha[r];
      }
    }
    for (int kk = 0; kk < kBK; ++kk) {
      float pv[kRowsPerWarp];
      float vv[kDPerLane];
      if constexpr (kIsFloat) {
        if constexpr (kRowsPerWarp == 2) {
          const float2 t = *reinterpret_cast<const float2*>(&sP[kk * kPPad + row_base_warp]);
          pv[0] = t.x;
          pv[1] = t.y;
        } else {
#pragma unroll
          for (int r4 = 0; r4 < kRowsPerWarp / 4; ++r4) {
            const float4 t =
                *reinterpret_cast<const float4*>(&sP[kk * kPPad + row_base_warp + r4 * 4]);
            pv[r4 * 4 + 0] = t.x;
            pv[r4 * 4 + 1] = t.y;
            pv[r4 * 4 + 2] = t.z;
            pv[r4 * 4 + 3] = t.w;
          }
        }
        if constexpr (kDPerLane == 1) {
          vv[0] = sV[kk * kD + lane];
        } else if constexpr (kDPerLane == 2) {
          const float2 t = *reinterpret_cast<const float2*>(&sV[kk * kD + lane * 2]);
          vv[0] = t.x;
          vv[1] = t.y;
        } else if constexpr (kDPerLane % 4 == 0) {
#pragma unroll
          for (int d4 = 0; d4 < kDPerLane / 4; ++d4) {
            const float4 t =
                *reinterpret_cast<const float4*>(&sV[kk * kD + lane * kDPerLane + d4 * 4]);
            vv[d4 * 4 + 0] = t.x;
            vv[d4 * 4 + 1] = t.y;
            vv[d4 * 4 + 2] = t.z;
            vv[d4 * 4 + 3] = t.w;
          }
        } else {
#pragma unroll
          for (int dd = 0; dd < kDPerLane; ++dd) {
            const int d = lane * kDPerLane + dd;
            vv[dd] = (d < kD) ? sV[kk * kD + d] : 0.f;
          }
        }
      } else {
        if constexpr (kRowsPerWarp == 2) {
          const float2 p0 = *reinterpret_cast<const float2*>(&sP[kk * kPPad + row_base_warp]);
          pv[0] = p0.x;
          pv[1] = p0.y;
        } else {
          const float4 p0 = *reinterpret_cast<const float4*>(&sP[kk * kPPad + row_base_warp]);
          pv[0] = p0.x;
          pv[1] = p0.y;
          pv[2] = p0.z;
          pv[3] = p0.w;
          if constexpr (kRowsPerWarp == 8) {
            const float4 p1 =
                *reinterpret_cast<const float4*>(&sP[kk * kPPad + row_base_warp + 4]);
            pv[4] = p1.x;
            pv[5] = p1.y;
            pv[6] = p1.z;
            pv[7] = p1.w;
          }
        }
        if constexpr (kDPerLane == 1) {
          vv[0] = Conv<T>::ToFloat(sV[kk * kD + lane]);
        } else if constexpr (kDPerLane == 2) {
          const uint32_t raw = *reinterpret_cast<const uint32_t*>(&sV[kk * kD + lane * 2]);
          Conv<T>::Unpack2(raw, vv[0], vv[1]);
        } else if constexpr (kDPerLane == 4) {
          const uint2 raw = *reinterpret_cast<const uint2*>(&sV[kk * kD + lane * 4]);
          Conv<T>::Unpack4(raw, vv);
        } else if constexpr (kDPerLane == 8) {
          const uint4 raw = *reinterpret_cast<const uint4*>(&sV[kk * kD + lane * 8]);
          Conv<T>::Unpack8(raw, vv);
        } else {
#pragma unroll
          for (int dd = 0; dd < kDPerLane; ++dd) {
            const int d = lane * kDPerLane + dd;
            vv[dd] = (d < kD) ? Conv<T>::ToFloat(sV[kk * kD + d]) : 0.f;
          }
        }
      }
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
        for (int dd = 0; dd < kDPerLane; ++dd) {
          o[r][dd] += pv[r] * vv[dd];
        }
      }
    }
  }

  if (p.split_k) {
    // ---- publish unnormalized partials for the split-K reduction ----
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      const int row = row_base_warp + r;
      if (q_local_start + row >= q_len) {
        continue;
      }
      const int64_t row_global = q_seq_start + q_local_start + row;
      const int64_t mh = (static_cast<int64_t>(split) * p.total_q + row_global) * p.Hq + hq;
      p.partial_m[mh] = m[r];
      p.partial_l[mh] = l[r];
      float* dst = p.partial_out + mh * kD + lane * kDPerLane;
#pragma unroll
      for (int dd = 0; dd < kDPerLane; ++dd) {
        const int d = lane * kDPerLane + dd;
        if (d < kD) {
          dst[dd] = o[r][dd];
        }
      }
    }
    return;
  }

  // ---- final normalization & write-out ----
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    const int row = row_base_warp + r;
    if (q_local_start + row >= q_len) {
      continue;
    }
    float out_scale = 1.f;
    float denom = l[r];
    if (p.sink != nullptr) {
      const float sv = p.sink[hq];
      const float m2 = fmaxf(m[r], sv);
      const float ks = (m[r] > -INFINITY && m2 > -INFINITY) ? __expf(m[r] - m2) : 0.f;
      const float sw = (sv > -INFINITY && m2 > -INFINITY) ? __expf(sv - m2) : 0.f;
      out_scale = ks;
      denom = l[r] * ks + sw;
    }
    const float inv_l = (denom > 0.f) ? (out_scale / denom) : 0.f;
    T* dst = o_base + static_cast<int64_t>(row) * o_row_stride + lane * kDPerLane;
    if constexpr (kIsFloat) {
      if constexpr (kDPerLane == 1) {
        dst[0] = o[r][0] * inv_l;
      } else if constexpr (kDPerLane == 2) {
        float2 t;
        t.x = o[r][0] * inv_l;
        t.y = o[r][1] * inv_l;
        *reinterpret_cast<float2*>(dst) = t;
      } else if constexpr (kDPerLane % 4 == 0) {
#pragma unroll
        for (int d4 = 0; d4 < kDPerLane / 4; ++d4) {
          float4 t;
          t.x = o[r][d4 * 4 + 0] * inv_l;
          t.y = o[r][d4 * 4 + 1] * inv_l;
          t.z = o[r][d4 * 4 + 2] * inv_l;
          t.w = o[r][d4 * 4 + 3] * inv_l;
          *reinterpret_cast<float4*>(dst + d4 * 4) = t;
        }
      } else {
#pragma unroll
        for (int dd = 0; dd < kDPerLane; ++dd) {
          const int d = lane * kDPerLane + dd;
          if (d < kD) {
            dst[dd] = o[r][dd] * inv_l;
          }
        }
      }
    } else {
      if constexpr (kDPerLane == 1) {
        dst[0] = Conv<T>::FromFloat(o[r][0] * inv_l);
      } else if constexpr (kDPerLane % 2 == 0) {
#pragma unroll
        for (int d2 = 0; d2 < kDPerLane / 2; ++d2) {
          Conv<T>::PackStore2(dst + d2 * 2, o[r][d2 * 2] * inv_l, o[r][d2 * 2 + 1] * inv_l);
        }
      } else {
#pragma unroll
        for (int dd = 0; dd < kDPerLane; ++dd) {
          const int d = lane * kDPerLane + dd;
          if (d < kD) {
            dst[dd] = Conv<T>::FromFloat(o[r][dd] * inv_l);
          }
        }
      }
    }
  }
}

// Combine split-K partials (each holds unnormalized ``o`` plus online-softmax
// ``m`` / ``l``) and optionally apply the attention sink before writing ``out``.
template <typename T, int kD>
__global__ void __launch_bounds__(128) AttentionPrefillSplitKReduce(
    const float* __restrict__ partial_out, const float* __restrict__ partial_m,
    const float* __restrict__ partial_l, const float* __restrict__ sink,
    T* __restrict__ out, int64_t total_q, int Hq, int num_splits) {
  const int64_t row = blockIdx.x;
  const int hq = blockIdx.y;
  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  const int64_t base = row * Hq + hq;

  float m_max = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    const int64_t idx = (static_cast<int64_t>(s) * total_q) * Hq + base;
    if (partial_l[idx] > 0.f) {
      m_max = fmaxf(m_max, partial_m[idx]);
    }
  }
  float m_final = m_max;
  float denom = 0.f;
  if (sink != nullptr) {
    const float sv = sink[hq];
    m_final = fmaxf(m_final, sv);
    if (sv > -INFINITY && m_final > -INFINITY) {
      denom = __expf(sv - m_final);
    }
  }
  for (int s = 0; s < num_splits; ++s) {
    const int64_t idx = (static_cast<int64_t>(s) * total_q) * Hq + base;
    if (partial_l[idx] > 0.f && m_final > -INFINITY) {
      denom += __expf(partial_m[idx] - m_final) * partial_l[idx];
    }
  }
  const float inv = (denom > 0.f && m_final > -INFINITY) ? (1.f / denom) : 0.f;
  T* orow = out + base * kD;
  for (int d = tid; d < kD; d += nthreads) {
    float acc = 0.f;
    if (inv > 0.f) {
      for (int s = 0; s < num_splits; ++s) {
        const int64_t idx = (static_cast<int64_t>(s) * total_q) * Hq + base;
        if (partial_l[idx] > 0.f) {
          const float w = __expf(partial_m[idx] - m_final);
          acc += w * partial_out[idx * kD + d];
        }
      }
      acc *= inv;
    }
    orow[d] = Conv<T>::FromFloat(acc);
  }
}

// ---------------------------------------------------------------------------
// Tensor Core (mma.sync.m16n8k16) kernel for fp16 / bf16
// ---------------------------------------------------------------------------
template <typename T>
struct Mma;

template <>
struct Mma<__half> {
  static __device__ __forceinline__ uint32_t Pack2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
  }
  static __device__ __forceinline__ void Run(float c[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
};

template <>
struct Mma<__nv_bfloat16> {
  static __device__ __forceinline__ uint32_t Pack2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
  }
  static __device__ __forceinline__ void Run(float c[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
};

__device__ __forceinline__ uint32_t SmemAddress(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// ldmatrix x4 (non-transposed): loads a 16x16 b16 tile into 4 mma A-fragment
// registers. Lane l supplies the address of matrix row (l & 15) at column
// offset ((l >> 4) & 1) * 8 (16B aligned).
__device__ __forceinline__ void LdMatrixX4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(SmemAddress(p)));
}

// ldmatrix x4 transposed: loads two 16x8 tiles of a transposed B operand
// (V^T for P @ V) into {b0_dt, b1_dt, b0_dt1, b1_dt1}.
__device__ __forceinline__ void LdMatrixX4Trans(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(SmemAddress(p)));
}

__device__ __forceinline__ void LdMatrixX2Trans(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(SmemAddress(p)));
}

// Hardware exp2 approximation (MUFU.EX2); exp2(-inf) == 0.
__device__ __forceinline__ float Exp2Approx(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// FA2-style kernel: kWarps x 16 query rows per CTA (128 rows for 8 warps, 64
// for 4). Query heads sharing the same KV head are packed into one CTA so the
// K/V tile is loaded once and reused across all heads (GQA sharing).
// Shared: sQ [kWarps*16][D+8], sK [BK][D+8], sVt [D][BK+8] (16-bit, padded).
template <typename T, int kD, int kBK, int kWarps, bool kPaged>
__global__ void __launch_bounds__(32 * kWarps) AttentionPrefillTcKernel(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
    T* __restrict__ out, const AttentionPrefillParams p, const void* __restrict__ cu_q,
    const void* __restrict__ cu_k) {
  constexpr int kThreads = 32 * kWarps;
  constexpr int kRowsPerCta = kWarps * 16;
  constexpr int kDPad = (kD + 15) / 16 * 16;
  constexpr int kPad = kDPad + 8;  // 16B-aligned row stride for ldmatrix
  constexpr int kNTiles = kBK / 8;
  constexpr int kKChunks = kDPad / 16;
  constexpr int kPVChunks = kBK / 16;
  constexpr int kDTiles = kD / 8;
  // D <= 128 keeps the Q fragments in registers (frees sQ for 2 CTAs/SM);
  // D = 256 keeps sQ in shared memory to bound register pressure.
  constexpr bool kQRegs = (kD <= 128);

  // GQA grouping: pack as many query heads sharing one KV head as fits.
  const int heads_per_cta = p.heads_per_cta;
  const int warps_per_head = kWarps / heads_per_cta;
  const int rows_per_head = kRowsPerCta / heads_per_cta;

  // ---- locate (batch, q tile) ----
  int64_t b = 0;
  int64_t q_seq_start = 0;
  int64_t q_local_start = 0;
  int64_t q_len = 0;
  int64_t k_seq_start = 0;
  int64_t k_len = 0;
  int64_t prefix_len = 0;
  if (p.is_ragged) {
    int64_t tile = blockIdx.x;
    int found = -1;
    for (int bi = 0; bi < p.num_batches; ++bi) {
      const int64_t s = LoadIndex(cu_q, p.idx_is64, bi);
      const int64_t e = LoadIndex(cu_q, p.idx_is64, bi + 1);
      const int64_t len = e - s;
      const int64_t nt = (len + rows_per_head - 1) / rows_per_head;
      if (tile < nt) {
        found = bi;
        q_seq_start = s;
        q_local_start = tile * rows_per_head;
        q_len = len;
        break;
      }
      tile -= nt;
    }
    if (found < 0) {
      return;
    }
    b = found;
    if constexpr (kPaged) {
      prefix_len = LoadIndex(p.prefix_lens, p.pl_is64, b);
      k_seq_start = q_seq_start;  // suffix KV rows align with the query rows
      k_len = prefix_len + q_len;
    } else {
      const void* cu_k_use = (cu_k != nullptr) ? cu_k : cu_q;
      const int64_t ks = LoadIndex(cu_k_use, p.idx_is64, b);
      const int64_t ke = LoadIndex(cu_k_use, p.idx_is64, b + 1);
      k_seq_start = ks;
      k_len = ke - ks;
    }
  } else {
    b = blockIdx.z;
    // Heaviest (largest q_local_start) tiles first: with causal masking they
    // process the most KV tiles, so launching them first reduces tail latency.
    q_local_start = static_cast<int64_t>(gridDim.x - 1 - blockIdx.x) * rows_per_head;
    q_len = p.seq_q_len;
    k_seq_start = 0;
    k_len = p.seq_k_len;
  }
  const int head_block = static_cast<int>(blockIdx.y);
  const int hkv = (head_block * heads_per_cta) / p.group;

  const T* k_base;
  const T* v_base;
  int64_t kv_row_stride;
  if (p.is_ragged) {
    k_base = k + (k_seq_start * p.Hk + hkv) * kD;
    v_base = v + (k_seq_start * p.Hk + hkv) * kD;
    kv_row_stride = static_cast<int64_t>(p.Hk) * kD;
  } else {
    k_base = k + (b * p.Hk + hkv) * p.seq_k_len * kD;
    v_base = v + (b * p.Hk + hkv) * p.seq_k_len * kD;
    kv_row_stride = kD;
  }

  int64_t k_limit;
  if (p.is_causal) {
    const int64_t q_last = std::min(q_local_start + rows_per_head, q_len) - 1;
    if (q_last < 0) {
      k_limit = 0;
    } else {
      const int64_t lim = q_last + (k_len - q_len) + 1;
      k_limit = std::min(k_len, lim);
      if (k_limit < 0) {
        k_limit = 0;
      }
    }
  } else {
    k_limit = k_len;
  }
  const int num_kv_tiles = static_cast<int>((k_limit + kBK - 1) / kBK);

  extern __shared__ char smem_raw[];
  constexpr int kQElems = kQRegs ? 0 : kRowsPerCta * kPad;
  T* sQ = reinterpret_cast<T*>(smem_raw);
  T* sK = sQ + kQElems;
  T* sV = sK + kBK * kPad;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;

  // Per-warp query head and Q/O base pointers.
  const int head_local = warp / warps_per_head;
  const int warp_in_head = warp % warps_per_head;
  const int q_head = head_block * heads_per_cta + head_local;
  const int row_base = warp_in_head * 16;
  const T* q_base;
  T* o_base;
  int64_t q_row_stride;
  int64_t o_row_stride;
  if (p.is_ragged) {
    q_base = q + ((q_seq_start + q_local_start) * p.Hq + q_head) * kD;
    o_base = out + ((q_seq_start + q_local_start) * p.Hq + q_head) * kD;
    q_row_stride = static_cast<int64_t>(p.Hq) * kD;
    o_row_stride = static_cast<int64_t>(p.Hq) * kD;
  } else {
    q_base = q + ((b * p.Hq + q_head) * p.seq_q_len + q_local_start) * kD;
    o_base = out + ((b * p.Hq + q_head) * p.seq_q_len + q_local_start) * kD;
    q_row_stride = kD;
    o_row_stride = kD;
  }

  // ---- Q fragments: registers (kD <= 128) or staged in sQ (kD = 256) ----
  uint32_t qa[kQRegs ? kKChunks : 1][4];
  if constexpr (kQRegs) {
    const int q_row0 = row_base + group_id;
    const int q_row1 = q_row0 + 8;
    const int64_t q_pos0_q = q_local_start + q_row0;
    const int64_t q_pos1_q = q_local_start + q_row1;
    const T* qrow0 = q_base + static_cast<int64_t>(q_row0) * q_row_stride;
    const T* qrow1 = q_base + static_cast<int64_t>(q_row1) * q_row_stride;
#pragma unroll
    for (int kc = 0; kc < kKChunks; ++kc) {
      const int c0 = kc * 16 + tid_in_group * 2;
      const int c1 = c0 + 8;
      uint32_t v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
      if (q_pos0_q < q_len) {
        if (c0 < kD) v0 = *reinterpret_cast<const uint32_t*>(qrow0 + c0);
        if (c1 < kD) v2 = *reinterpret_cast<const uint32_t*>(qrow0 + c1);
      }
      if (q_pos1_q < q_len) {
        if (c0 < kD) v1 = *reinterpret_cast<const uint32_t*>(qrow1 + c0);
        if (c1 < kD) v3 = *reinterpret_cast<const uint32_t*>(qrow1 + c1);
      }
      qa[kc][0] = v0;
      qa[kc][1] = v1;
      qa[kc][2] = v2;
      qa[kc][3] = v3;
    }
  } else {
    constexpr int kChunks = kDPad / 8;
    constexpr int kTasks = kRowsPerCta * kChunks;
    for (int t = tid; t < kTasks; t += kThreads) {
      const int row = t / kChunks;
      const int d0 = (t % kChunks) * 8;
      const int head_local_r = row / rows_per_head;
      const int seq_row = row - head_local_r * rows_per_head;
      const int qh = head_block * heads_per_cta + head_local_r;
      const int64_t q_pos = q_local_start + seq_row;
      uint4 raw = make_uint4(0u, 0u, 0u, 0u);
      if (d0 < kD && q_pos < q_len) {
        const T* src = p.is_ragged
                           ? q + ((q_seq_start + q_pos) * p.Hq + qh) * kD
                           : q + ((b * p.Hq + qh) * p.seq_q_len + q_pos) * kD;
        raw = *reinterpret_cast<const uint4*>(src + d0);
      }
      *reinterpret_cast<uint4*>(&sQ[row * kPad + d0]) = raw;
    }
  }

  // ---- online softmax state (each lane owns rows r0=group_id, r1=group_id+8) ----
  float accO[kDTiles][4];
#pragma unroll
  for (int dt = 0; dt < kDTiles; ++dt) {
    accO[dt][0] = 0.f;
    accO[dt][1] = 0.f;
    accO[dt][2] = 0.f;
    accO[dt][3] = 0.f;
  }
  float m0 = -INFINITY;
  float m1 = -INFINITY;
  float l0 = 0.f;
  float l1 = 0.f;

  const int q_row0 = row_base + group_id;
  const int q_row1 = q_row0 + 8;
  const int warp_q_min = static_cast<int>(q_local_start) + row_base;
  const int q_pos0 = warp_q_min + group_id;
  const int q_pos1 = q_pos0 + 8;
  const float scale_log2 = p.sm_scale * 1.4426950408889634f;

  for (int tile = 0; tile < num_kv_tiles; ++tile) {
    const int64_t k_tile_start = static_cast<int64_t>(tile) * kBK;
    __syncthreads();

    // ---- load K and V tiles (both row-major: sK[kk][d], sV[kk][d]) ----
    {
      constexpr int kChunks = kDPad / 8;
      constexpr int kTasks = kBK * kChunks;
      for (int t = tid; t < kTasks; t += kThreads) {
        const int kk = t / kChunks;
        const int d0 = (t % kChunks) * 8;
        const int64_t k_row = k_tile_start + kk;
        uint4 raw_k = make_uint4(0u, 0u, 0u, 0u);
        uint4 raw_v = make_uint4(0u, 0u, 0u, 0u);
        if (d0 < kD && k_row < k_limit) {
          if constexpr (kPaged) {
            const T* k_ptr;
            const T* v_ptr;
            KvRowPtrs<T>(p, b, hkv, prefix_len, k_row, k_base, v_base, kv_row_stride, kD, k_ptr,
                         v_ptr);
            raw_k = *reinterpret_cast<const uint4*>(k_ptr + d0);
            raw_v = *reinterpret_cast<const uint4*>(v_ptr + d0);
          } else {
            raw_k = *reinterpret_cast<const uint4*>(k_base + k_row * kv_row_stride + d0);
            raw_v = *reinterpret_cast<const uint4*>(v_base + k_row * kv_row_stride + d0);
          }
        }
        *reinterpret_cast<uint4*>(&sK[kk * kPad + d0]) = raw_k;
        *reinterpret_cast<uint4*>(&sV[kk * kPad + d0]) = raw_v;
      }
    }
    __syncthreads();

    // ---- QK^T: mma m16n8k16, S tile (16 x kBK) per warp ----
    float accS[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      accS[nt][0] = 0.f;
      accS[nt][1] = 0.f;
      accS[nt][2] = 0.f;
      accS[nt][3] = 0.f;
    }
#pragma unroll
    for (int kc = 0; kc < kKChunks; ++kc) {
      uint32_t a[4];
      if constexpr (kQRegs) {
        a[0] = qa[kc][0];
        a[1] = qa[kc][1];
        a[2] = qa[kc][2];
        a[3] = qa[kc][3];
      } else {
        LdMatrixX4(a, &sQ[(warp * 16 + (lane & 15)) * kPad + kc * 16 + ((lane >> 4) & 1) * 8]);
      }
      const int kcol = kc * 16 + ((lane >> 4) & 1) * 8;
      const int krow = ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
      for (int nt = 0; nt < kNTiles; nt += 2) {
        uint32_t kb[4];
        LdMatrixX4(kb, &sK[(nt * 8 + krow) * kPad + kcol]);
        const uint32_t b0[2] = {kb[0], kb[2]};
        const uint32_t b1[2] = {kb[1], kb[3]};
        Mma<T>::Run(accS[nt], a, b0);
        Mma<T>::Run(accS[nt + 1], a, b1);
      }
    }

    // ---- mask + online softmax (base-2 domain, ex2.approx) ----
    float max0 = -INFINITY;
    float max1 = -INFINITY;
    const int causal_off = static_cast<int>(k_len - q_len);
    const bool full_tile =
        (k_tile_start + kBK <= k_limit) && (warp_q_min + 16 <= q_len) &&
        (!p.is_causal || (k_tile_start + kBK - 1 <= warp_q_min + causal_off));
    if (full_tile) {
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        accS[nt][0] *= scale_log2;
        accS[nt][1] *= scale_log2;
        accS[nt][2] *= scale_log2;
        accS[nt][3] *= scale_log2;
        max0 = fmaxf(max0, fmaxf(accS[nt][0], accS[nt][1]));
        max1 = fmaxf(max1, fmaxf(accS[nt][2], accS[nt][3]));
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int k_pos = static_cast<int>(k_tile_start) + nt * 8 + tid_in_group * 2 + e;
          bool v0 = (k_pos < k_limit) && (q_pos0 < q_len);
          if (p.is_causal && k_pos > q_pos0 + causal_off) {
            v0 = false;
          }
          bool v1 = (k_pos < k_limit) && (q_pos1 < q_len);
          if (p.is_causal && k_pos > q_pos1 + causal_off) {
            v1 = false;
          }
          const float s0 = v0 ? accS[nt][e] * scale_log2 : -INFINITY;
          const float s1 = v1 ? accS[nt][2 + e] * scale_log2 : -INFINITY;
          accS[nt][e] = s0;
          accS[nt][2 + e] = s1;
          max0 = fmaxf(max0, s0);
          max1 = fmaxf(max1, s1);
        }
      }
    }
    max0 = fmaxf(max0, __shfl_xor_sync(0xffffffffu, max0, 1));
    max0 = fmaxf(max0, __shfl_xor_sync(0xffffffffu, max0, 2));
    max1 = fmaxf(max1, __shfl_xor_sync(0xffffffffu, max1, 1));
    max1 = fmaxf(max1, __shfl_xor_sync(0xffffffffu, max1, 2));
    const float m_new0 = fmaxf(m0, max0);
    const float m_new1 = fmaxf(m1, max1);
    const float msafe0 = (m_new0 > -INFINITY) ? m_new0 : 0.f;
    const float msafe1 = (m_new1 > -INFINITY) ? m_new1 : 0.f;
    const float alpha0 = Exp2Approx(m0 - msafe0);
    const float alpha1 = Exp2Approx(m1 - msafe1);
    float sum0 = 0.f;
    float sum1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float p0 = Exp2Approx(accS[nt][e] - msafe0);
        accS[nt][e] = p0;
        sum0 += p0;
        const float p1 = Exp2Approx(accS[nt][2 + e] - msafe1);
        accS[nt][2 + e] = p1;
        sum1 += p1;
      }
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
    l0 = l0 * alpha0 + sum0;
    m0 = m_new0;
    l1 = l1 * alpha1 + sum1;
    m1 = m_new1;

    // ---- rescale O, then PV: mma m16n8k16 with P fragments in registers ----
#pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) {
      accO[dt][0] *= alpha0;
      accO[dt][1] *= alpha0;
      accO[dt][2] *= alpha1;
      accO[dt][3] *= alpha1;
    }
#pragma unroll
    for (int pc = 0; pc < kPVChunks; ++pc) {
      uint32_t a[4];
      a[0] = Mma<T>::Pack2(accS[2 * pc][0], accS[2 * pc][1]);
      a[1] = Mma<T>::Pack2(accS[2 * pc][2], accS[2 * pc][3]);
      a[2] = Mma<T>::Pack2(accS[2 * pc + 1][0], accS[2 * pc + 1][1]);
      a[3] = Mma<T>::Pack2(accS[2 * pc + 1][2], accS[2 * pc + 1][3]);
      const int vrow = pc * 16 + (lane & 15);
#pragma unroll
      for (int dt = 0; dt + 1 < kDTiles; dt += 2) {
        uint32_t vb[4];
        const int vcol = (dt + ((lane >> 4) & 1)) * 8;
        LdMatrixX4Trans(vb, &sV[vrow * kPad + vcol]);
        const uint32_t b0[2] = {vb[0], vb[1]};
        const uint32_t b1[2] = {vb[2], vb[3]};
        Mma<T>::Run(accO[dt], a, b0);
        Mma<T>::Run(accO[dt + 1], a, b1);
      }
      if constexpr (kDTiles % 2 == 1) {
        uint32_t vb[2];
        LdMatrixX2Trans(vb, &sV[vrow * kPad + (kDTiles - 1) * 8]);
        Mma<T>::Run(accO[kDTiles - 1], a, vb);
      }
    }
  }

  // ---- epilogue: normalize and write out ----
  float inv0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
  float inv1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
  if (p.sink != nullptr) {
    // m/l are base-2 logits in this kernel; convert the natural-log sink.
    const float sv = p.sink[q_head] * 1.4426950408889634f;
    const float m2_0 = fmaxf(m0, sv);
    const float ks0 = (m0 > -INFINITY && m2_0 > -INFINITY) ? exp2f(m0 - m2_0) : 0.f;
    const float sw0 = (sv > -INFINITY && m2_0 > -INFINITY) ? exp2f(sv - m2_0) : 0.f;
    const float l2_0 = l0 * ks0 + sw0;
    inv0 = (l2_0 > 0.f) ? (ks0 / l2_0) : 0.f;
    const float m2_1 = fmaxf(m1, sv);
    const float ks1 = (m1 > -INFINITY && m2_1 > -INFINITY) ? exp2f(m1 - m2_1) : 0.f;
    const float sw1 = (sv > -INFINITY && m2_1 > -INFINITY) ? exp2f(sv - m2_1) : 0.f;
    const float l2_1 = l1 * ks1 + sw1;
    inv1 = (l2_1 > 0.f) ? (ks1 / l2_1) : 0.f;
  }
  if (q_pos0 < q_len) {
    T* dst = o_base + static_cast<int64_t>(q_row0) * o_row_stride;
#pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) {
      const int d = dt * 8 + tid_in_group * 2;
      *reinterpret_cast<uint32_t*>(dst + d) =
          Mma<T>::Pack2(accO[dt][0] * inv0, accO[dt][1] * inv0);
    }
  }
  if (q_pos1 < q_len) {
    T* dst = o_base + static_cast<int64_t>(q_row1) * o_row_stride;
#pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) {
      const int d = dt * 8 + tid_in_group * 2;
      *reinterpret_cast<uint32_t*>(dst + d) =
          Mma<T>::Pack2(accO[dt][2] * inv1, accO[dt][3] * inv1);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA launcher
// ---------------------------------------------------------------------------
template <typename T, int kD, int kBK, int kWarps, bool kPaged>
void LaunchTcKernel(const T* q, const T* k, const T* v, T* out, AttentionPrefillParams p,
                    const void* cu_q, const void* cu_k, int64_t q_tokens, cudaStream_t stream) {
  constexpr int kThreads = 32 * kWarps;
  constexpr int kRowsPerCta = kWarps * 16;
  constexpr int kDPad = (kD + 15) / 16 * 16;
  constexpr int kPad = kDPad + 8;
  constexpr int kQElems = (kD <= 128) ? 0 : kRowsPerCta * kPad;
  constexpr int kSmem = (kQElems + 2 * kBK * kPad) * static_cast<int>(sizeof(T));
  auto kernel = AttentionPrefillTcKernel<T, kD, kBK, kWarps, kPaged>;
  // The opt-in dynamic shared memory limit is per device; set it on every
  // launch so layers split across multiple GPUs all get the large smem budget.
  TINYOPS_CHECK_CUDA_ERROR(
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
  int heads_per_cta = 1;
  while (heads_per_cta * 2 <= kWarps && p.group % (heads_per_cta * 2) == 0) {
    heads_per_cta *= 2;
  }
  p.heads_per_cta = heads_per_cta;
  const int rows_per_head = kRowsPerCta / heads_per_cta;
  const int64_t grid_x = p.is_ragged ? (CeilDiv(q_tokens, rows_per_head) + p.num_batches)
                                     : CeilDiv(p.seq_q_len, rows_per_head);
  const int64_t grid_y = p.Hq / heads_per_cta;
  const int64_t grid_z = p.is_ragged ? 1 : p.num_batches;
  dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y),
            static_cast<unsigned int>(grid_z));
  dim3 block(kThreads);
  kernel<<<grid, block, kSmem, stream>>>(q, k, v, out, p, cu_q, cu_k);
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
}

template <typename T, int kD>
void LaunchForD(const T* q, const T* k, const T* v, T* out, const AttentionPrefillParams& p,
                const void* cu_q, const void* cu_k, int64_t q_tokens, cudaStream_t stream) {
  constexpr int kBQ = (kD == 256) ? 16 : 32;
  constexpr int kBK = (kD == 256) ? 32 : 64;
  constexpr int kQPad = kBQ + (std::is_same_v<T, float> ? 4 : 8);
  constexpr int kKPad = kBK + 2;
  constexpr int kPPad = kBQ + 4;
  constexpr int kSmem =
      (kD * kQPad + kD * kKPad + kBK * kD) * static_cast<int>(sizeof(T)) +
      kBK * kPPad * static_cast<int>(sizeof(float));
  if constexpr (kD != 72) {
    if (p.split_k) {
      // Split-K over KV tiles for short suffix queries over long paged prefixes.
      // Tiles are 32 keys; query tile rows shrink to 8 when the whole ragged
      // suffix fits in 8 rows so padding rows do not dominate the SIMT math.
      auto launch_split = [&](auto kbq_tag) {
        constexpr int kBQS = decltype(kbq_tag)::value;
        constexpr int kBKS = 32;
        constexpr int kQPadS = kBQS + (std::is_same_v<T, float> ? 4 : 8);
        constexpr int kKPadS = kBKS + 2;
        constexpr int kPPadS = kBQS + 4;
        constexpr int kSmemS =
            (kD * kQPadS + kD * kKPadS + kBKS * kD) * static_cast<int>(sizeof(T)) +
            kBKS * kPPadS * static_cast<int>(sizeof(float));
        auto kernel = AttentionPrefillKernel<T, kD, kBQS, kBKS>;
        TINYOPS_CHECK_CUDA_ERROR(
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemS));
        const int64_t grid_x = CeilDiv(q_tokens, kBQS) + p.num_batches;
        dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(p.Hq),
                  static_cast<unsigned int>(p.num_kv_splits));
        kernel<<<grid, 128, kSmemS, stream>>>(q, k, v, out, p, cu_q, cu_k);
        TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
      };
      if (q_tokens <= 8) {
        launch_split(std::integral_constant<int, 8>{});
      } else {
        launch_split(std::integral_constant<int, 16>{});
      }
      dim3 rgrid(static_cast<unsigned int>(p.total_q), static_cast<unsigned int>(p.Hq));
      AttentionPrefillSplitKReduce<T, kD><<<rgrid, 128, 0, stream>>>(
          p.partial_out, p.partial_m, p.partial_l, p.sink, out, p.total_q, p.Hq,
          p.num_kv_splits);
      TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
      return;
    }
  }
  if constexpr (!std::is_same_v<T, float>) {
    // 4-warp CTAs (64 query rows) with Q in registers and K/V in row-major
    // shared memory: for D <= 128 the shared footprint is 2 * kBK * kPad
    // halves (34 KB at D=128, kBK=64), allowing 2 CTAs per SM for latency
    // hiding across softmax / mma phases.
    if (p.is_paged) {
      LaunchTcKernel<T, kD, kBK, 4, true>(q, k, v, out, p, cu_q, cu_k, q_tokens, stream);
    } else {
      LaunchTcKernel<T, kD, kBK, 4, false>(q, k, v, out, p, cu_q, cu_k, q_tokens, stream);
    }
    return;
  }

  auto kernel = AttentionPrefillKernel<T, kD, kBQ, kBK>;
  TINYOPS_CHECK_CUDA_ERROR(
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
  const int64_t grid_x = p.is_ragged ? (CeilDiv(q_tokens, kBQ) + p.num_batches)
                                     : CeilDiv(p.seq_q_len, kBQ);
  const int64_t grid_z = p.is_ragged ? 1 : p.num_batches;
  dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(p.Hq),
            static_cast<unsigned int>(grid_z));
  dim3 block(128);
  kernel<<<grid, block, kSmem, stream>>>(q, k, v, out, p, cu_q, cu_k);
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
}

template <typename T>
void LaunchAttentionPrefillCuda(const T* q, const T* k, const T* v, T* out,
                                const AttentionPrefillParams& p, const void* cu_q,
                                const void* cu_k, int64_t q_tokens, int64_t head_dim,
                                cudaStream_t stream) {
  switch (head_dim) {
    case 32:
      LaunchForD<T, 32>(q, k, v, out, p, cu_q, cu_k, q_tokens, stream);
      break;
    case 64:
      LaunchForD<T, 64>(q, k, v, out, p, cu_q, cu_k, q_tokens, stream);
      break;
    case 72:
      LaunchForD<T, 72>(q, k, v, out, p, cu_q, cu_k, q_tokens, stream);
      break;
    case 128:
      LaunchForD<T, 128>(q, k, v, out, p, cu_q, cu_k, q_tokens, stream);
      break;
    case 256:
      LaunchForD<T, 256>(q, k, v, out, p, cu_q, cu_k, q_tokens, stream);
      break;
    default:
      TORCH_CHECK(false, "attention_prefill: unsupported head_dim ", head_dim,
                  " (supported: 32, 64, 72, 128, 256)");
  }
}

// ---------------------------------------------------------------------------
// CPU implementation
// ---------------------------------------------------------------------------
std::vector<int64_t> ReadOffsetsCpu(const torch::Tensor& t) {
  std::vector<int64_t> r(static_cast<size_t>(t.numel()));
  if (t.scalar_type() == at::kInt) {
    const int32_t* ptr = t.data_ptr<int32_t>();
    for (int64_t i = 0; i < t.numel(); ++i) {
      r[static_cast<size_t>(i)] = ptr[i];
    }
  } else {
    const int64_t* ptr = t.data_ptr<int64_t>();
    for (int64_t i = 0; i < t.numel(); ++i) {
      r[static_cast<size_t>(i)] = ptr[i];
    }
  }
  return r;
}

template <typename scalar_t>
void AttentionPrefillCpu(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                         torch::Tensor& out, bool is_causal, float sm_scale,
                         const std::optional<torch::Tensor>& cu_q,
                         const std::optional<torch::Tensor>& cu_k, const float* sink,
                         const torch::Tensor* k_cache, const torch::Tensor* v_cache,
                         const std::optional<torch::Tensor>& block_tables,
                         const std::optional<torch::Tensor>& prefix_lens) {
  const scalar_t* qp = q.data_ptr<scalar_t>();
  const scalar_t* kp = k.data_ptr<scalar_t>();
  const scalar_t* vp = v.data_ptr<scalar_t>();
  scalar_t* op = out.data_ptr<scalar_t>();
  const int64_t D = q.size(-1);
  const bool ragged = (q.dim() == 3);
  const int64_t Hq = q.size(1);
  const int64_t Hk = k.size(1);
  const int64_t group = Hq / Hk;
  const bool is_paged = k_cache != nullptr;
  const scalar_t* kcache_ptr =
      is_paged ? k_cache->data_ptr<scalar_t>() : nullptr;
  const scalar_t* vcache_ptr =
      is_paged ? v_cache->data_ptr<scalar_t>() : nullptr;
  const int64_t block_size = is_paged ? k_cache->size(2) : 0;
  std::vector<float> acc(static_cast<size_t>(D));
  std::vector<float> scores;

  auto process = [&](const scalar_t* qb, const scalar_t* kb, const scalar_t* vb, scalar_t* ob,
                     int64_t q_len, int64_t k_len, int64_t q_head_stride, int64_t q_row_stride,
                     int64_t kv_head_stride, int64_t kv_row_stride, int64_t prefix_len,
                     const int64_t* bt_row) {
    for (int64_t hq = 0; hq < Hq; ++hq) {
      const int64_t hkv = hq / group;
      const scalar_t* kbase = kb + hkv * kv_head_stride;
      const scalar_t* vbase = vb + hkv * kv_head_stride;
      auto kv_row = [&](int64_t j, const scalar_t*& krow, const scalar_t*& vrow) {
        if (bt_row != nullptr && j < prefix_len) {
          const int64_t blk = bt_row[j / block_size];
          const int64_t off = j % block_size;
          const int64_t idx = ((blk * Hk + hkv) * block_size + off) * D;
          krow = kcache_ptr + idx;
          vrow = vcache_ptr + idx;
        } else {
          const int64_t r = j - prefix_len;
          krow = kbase + r * kv_row_stride;
          vrow = vbase + r * kv_row_stride;
        }
      };
      for (int64_t i = 0; i < q_len; ++i) {
        const scalar_t* qrow = qb + hq * q_head_stride + i * q_row_stride;
        int64_t k_max = k_len;
        if (is_causal) {
          const int64_t lim = i + (k_len - q_len) + 1;
          k_max = std::min(k_len, std::max<int64_t>(lim, 0));
        }
        scores.assign(static_cast<size_t>(k_max), 0.f);
        float mx = -INFINITY;
        for (int64_t j = 0; j < k_max; ++j) {
          const scalar_t* krow;
          const scalar_t* vrow;
          kv_row(j, krow, vrow);
          float dot = 0.f;
          for (int64_t d = 0; d < D; ++d) {
            dot += static_cast<float>(qrow[d]) * static_cast<float>(krow[d]);
          }
          dot *= sm_scale;
          scores[static_cast<size_t>(j)] = dot;
          mx = std::max(mx, dot);
        }
        float sum = 0.f;
        for (int64_t j = 0; j < k_max; ++j) {
          const float e = std::exp(scores[static_cast<size_t>(j)] - mx);
          scores[static_cast<size_t>(j)] = e;
          sum += e;
        }
        float key_scale = 1.f;
        float total = sum;
        if (sink != nullptr) {
          const float sv = sink[hq];
          const float m_new = std::max(mx, sv);
          key_scale = (mx > -INFINITY && m_new > -INFINITY) ? std::exp(mx - m_new) : 0.f;
          const float sink_w =
              (sv > -INFINITY && m_new > -INFINITY) ? std::exp(sv - m_new) : 0.f;
          total = sum * key_scale + sink_w;
        }
        std::fill(acc.begin(), acc.end(), 0.f);
        if (total > 0.f) {
          for (int64_t j = 0; j < k_max; ++j) {
            const float w = scores[static_cast<size_t>(j)] * key_scale / total;
            const scalar_t* krow;
            const scalar_t* vrow;
            kv_row(j, krow, vrow);
            for (int64_t d = 0; d < D; ++d) {
              acc[static_cast<size_t>(d)] += w * static_cast<float>(vrow[d]);
            }
          }
        }
        scalar_t* orow = ob + hq * q_head_stride + i * q_row_stride;
        for (int64_t d = 0; d < D; ++d) {
          orow[d] = static_cast<scalar_t>(acc[static_cast<size_t>(d)]);
        }
      }
    }
  };

  if (!ragged) {
    const int64_t B = q.size(0);
    const int64_t Sq = q.size(2);
    const int64_t Sk = k.size(2);
    const int64_t q_batch = Hq * Sq * D;
    const int64_t kv_batch = Hk * Sk * D;
    for (int64_t b = 0; b < B; ++b) {
      process(qp + b * q_batch, kp + b * kv_batch, vp + b * kv_batch, op + b * q_batch, Sq, Sk,
              Sq * D, D, Sk * D, D, 0, nullptr);
    }
  } else if (is_paged) {
    const auto offs_q = ReadOffsetsCpu(*cu_q);
    const auto offs_pl = ReadOffsetsCpu(*prefix_lens);
    const auto offs_bt = ReadOffsetsCpu(*block_tables);
    const int64_t max_blocks = block_tables->size(1);
    const int64_t B = static_cast<int64_t>(offs_q.size()) - 1;
    for (int64_t b = 0; b < B; ++b) {
      const int64_t qs = offs_q[static_cast<size_t>(b)];
      const int64_t ql = offs_q[static_cast<size_t>(b + 1)] - qs;
      if (ql <= 0) {
        continue;
      }
      const int64_t prefix_len = offs_pl[static_cast<size_t>(b)];
      const int64_t* bt_row = offs_bt.data() + b * max_blocks;
      process(qp + qs * Hq * D, kp + qs * Hk * D, vp + qs * Hk * D, op + qs * Hq * D, ql,
              prefix_len + ql, D, Hq * D, D, Hk * D, prefix_len, bt_row);
    }
  } else {
    const auto offs_q = ReadOffsetsCpu(*cu_q);
    const auto offs_k = cu_k.has_value() ? ReadOffsetsCpu(*cu_k) : offs_q;
    const int64_t B = static_cast<int64_t>(offs_q.size()) - 1;
    for (int64_t b = 0; b < B; ++b) {
      const int64_t qs = offs_q[static_cast<size_t>(b)];
      const int64_t ql = offs_q[static_cast<size_t>(b + 1)] - qs;
      const int64_t ks = offs_k[static_cast<size_t>(b)];
      const int64_t kl = offs_k[static_cast<size_t>(b + 1)] - ks;
      if (ql > 0) {
        process(qp + qs * Hq * D, kp + ks * Hk * D, vp + ks * Hk * D, op + qs * Hq * D, ql, kl, D,
                Hq * D, D, Hk * D, 0, nullptr);
      }
    }
  }
}

template <typename T>
struct RawTraits;
template <>
struct RawTraits<float> {
  using Type = float;
};
template <>
struct RawTraits<double> {
  using Type = float;
};
template <>
struct RawTraits<at::Half> {
  using Type = __half;
};
template <>
struct RawTraits<at::BFloat16> {
  using Type = __nv_bfloat16;
};

void CheckCuSeqlens(const std::optional<torch::Tensor>& t, const char* name,
                    const torch::Device& device) {
  TORCH_CHECK(t.has_value(), "attention_prefill: ", name, " is required for ragged 3-D inputs");
  TORCH_CHECK(t->dim() == 1, "attention_prefill: ", name, " must be 1-D");
  TORCH_CHECK(t->numel() >= 2, "attention_prefill: ", name, " must have at least 2 entries");
  TORCH_CHECK(t->is_contiguous(), "attention_prefill: ", name, " must be contiguous");
  TORCH_CHECK(t->scalar_type() == at::kInt || t->scalar_type() == at::kLong,
              "attention_prefill: ", name, " must be int32 or int64");
  TORCH_CHECK(t->device() == device, "attention_prefill: ", name, " must be on the same device");
}

}  // namespace

torch::Tensor AttentionPrefill(const torch::Tensor& q, const torch::Tensor& k,
                               const torch::Tensor& v, bool is_causal, double sm_scale,
                               const std::optional<torch::Tensor>& cu_seqlens_q,
                               const std::optional<torch::Tensor>& cu_seqlens_k,
                               const std::optional<torch::Tensor>& sink,
                               const std::optional<torch::Tensor>& k_cache,
                               const std::optional<torch::Tensor>& v_cache,
                               const std::optional<torch::Tensor>& block_tables,
                               const std::optional<torch::Tensor>& prefix_lens,
                               int64_t kv_splits) {
  TORCH_CHECK(q.dim() == 3 || q.dim() == 4,
              "attention_prefill: q must be 4-D (B, Hq, Sq, D) or 3-D (Tq, Hq, D)");
  TORCH_CHECK(k.dim() == q.dim() && v.dim() == q.dim(),
              "attention_prefill: q, k, v must have the same number of dimensions");
  const auto dtype = q.scalar_type();
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16,
              "attention_prefill: dtype must be float32, float16 or bfloat16");
  TORCH_CHECK(k.scalar_type() == dtype && v.scalar_type() == dtype,
              "attention_prefill: q, k, v must have the same dtype");
  TORCH_CHECK(k.device() == q.device() && v.device() == q.device(),
              "attention_prefill: q, k, v must be on the same device");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
              "attention_prefill: q, k, v must be contiguous");

  const int64_t head_dim = q.size(-1);
  TORCH_CHECK(head_dim == 32 || head_dim == 64 || head_dim == 72 || head_dim == 128 ||
                  head_dim == 256,
              "attention_prefill: unsupported head_dim ", head_dim,
              " (supported: 32, 64, 72, 128, 256)");
  const bool is_ragged = (q.dim() == 3);
  const int64_t Hq = q.size(1);
  const int64_t Hk = k.size(1);
  TORCH_CHECK(v.size(1) == Hk, "attention_prefill: v head count must match k");
  TORCH_CHECK(k.size(-1) == head_dim && v.size(-1) == head_dim,
              "attention_prefill: q, k, v must have the same head_dim");
  TORCH_CHECK(Hq > 0 && Hk > 0 && Hq % Hk == 0,
              "attention_prefill: Hq must be a positive multiple of Hk (GQA)");
  TORCH_CHECK(sm_scale > 0.0 && std::isfinite(sm_scale),
              "attention_prefill: sm_scale must be positive and finite");

  if (is_ragged) {
    CheckCuSeqlens(cu_seqlens_q, "cu_seqlens_q", q.device());
    if (cu_seqlens_k.has_value()) {
      CheckCuSeqlens(cu_seqlens_k, "cu_seqlens_k", q.device());
      TORCH_CHECK(cu_seqlens_k->numel() == cu_seqlens_q->numel(),
                  "attention_prefill: cu_seqlens_k must have the same length as cu_seqlens_q");
    }
    TORCH_CHECK(k.size(0) == v.size(0),
                "attention_prefill: k and v must have the same total token count");
  } else {
    TORCH_CHECK(!cu_seqlens_q.has_value() && !cu_seqlens_k.has_value(),
                "attention_prefill: cu_seqlens must be None for padded 4-D inputs");
    TORCH_CHECK(k.size(0) == q.size(0) && v.size(0) == q.size(0),
                "attention_prefill: q, k, v must have the same batch size");
    TORCH_CHECK(k.size(2) == v.size(2), "attention_prefill: k and v must have the same seq length");
  }

  const bool has_paged = k_cache.has_value() || v_cache.has_value() ||
                         block_tables.has_value() || prefix_lens.has_value();
  const int64_t num_batches = is_ragged ? cu_seqlens_q->numel() - 1 : q.size(0);
  if (has_paged) {
    TORCH_CHECK(k_cache.has_value() && v_cache.has_value() && block_tables.has_value() &&
                    prefix_lens.has_value(),
                "attention_prefill: paged prefix KV requires k_cache, v_cache, block_tables "
                "and prefix_lens together");
    TORCH_CHECK(is_ragged, "attention_prefill: paged prefix KV requires ragged 3-D inputs");
    TORCH_CHECK(!cu_seqlens_k.has_value(),
                "attention_prefill: cu_seqlens_k must be None with paged prefix KV");
    const torch::Tensor& kc = *k_cache;
    const torch::Tensor& vc = *v_cache;
    TORCH_CHECK(kc.dim() == 4 && vc.dim() == 4,
                "attention_prefill: k_cache/v_cache must be 4-D (num_blocks, Hk, block_size, D)");
    TORCH_CHECK(kc.sizes() == vc.sizes(),
                "attention_prefill: k_cache and v_cache must have the same shape");
    TORCH_CHECK(kc.size(1) == Hk && kc.size(3) == head_dim && kc.size(2) > 0,
                "attention_prefill: k_cache/v_cache must be (num_blocks, ", Hk, ", block_size, ",
                head_dim, "), got ", kc.sizes());
    TORCH_CHECK(kc.scalar_type() == dtype && vc.scalar_type() == dtype,
                "attention_prefill: k_cache/v_cache must have the same dtype as q");
    TORCH_CHECK(kc.device() == q.device() && vc.device() == q.device(),
                "attention_prefill: k_cache/v_cache must be on the same device as q");
    TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous(),
                "attention_prefill: k_cache/v_cache must be contiguous");
    const torch::Tensor& bt = *block_tables;
    const torch::Tensor& pl = *prefix_lens;
    TORCH_CHECK(bt.dim() == 2 && bt.size(0) == num_batches,
                "attention_prefill: block_tables must have shape (", num_batches, ", max_blocks), got ",
                bt.sizes());
    TORCH_CHECK(bt.scalar_type() == at::kInt || bt.scalar_type() == at::kLong,
                "attention_prefill: block_tables must be int32 or int64");
    TORCH_CHECK(bt.is_contiguous() && bt.device() == q.device(),
                "attention_prefill: block_tables must be contiguous on the same device as q");
    TORCH_CHECK(pl.dim() == 1 && pl.size(0) == num_batches,
                "attention_prefill: prefix_lens must have shape (", num_batches, ",), got ",
                pl.sizes());
    TORCH_CHECK(pl.scalar_type() == at::kInt || pl.scalar_type() == at::kLong,
                "attention_prefill: prefix_lens must be int32 or int64");
    TORCH_CHECK(pl.is_contiguous() && pl.device() == q.device(),
                "attention_prefill: prefix_lens must be contiguous on the same device as q");
    TORCH_CHECK(k.size(0) == q.size(0) && v.size(0) == q.size(0),
                "attention_prefill: suffix k/v must match the query token count with paged KV");
  }

  TORCH_CHECK(kv_splits >= 0 && kv_splits <= 64,
              "attention_prefill: kv_splits must be in [0, 64], got ", kv_splits);
  if (kv_splits > 1) {
    TORCH_CHECK(has_paged && is_ragged,
                "attention_prefill: kv_splits > 1 requires paged prefix KV with ragged 3-D inputs");
  }

  const bool has_sink = sink.has_value() && sink->defined();
  if (has_sink) {
    TORCH_CHECK(sink->dim() == 1 && sink->size(0) == Hq,
                "attention_prefill: sink must be 1-D (Hq,), got ", sink->sizes());
    TORCH_CHECK(sink->scalar_type() == at::kFloat,
                "attention_prefill: sink must be float32, got ", sink->scalar_type());
    TORCH_CHECK(sink->device() == q.device(),
                "attention_prefill: sink must be on the same device as q");
    TORCH_CHECK(sink->is_contiguous(), "attention_prefill: sink must be contiguous");
  }

  torch::Tensor out = torch::empty_like(q);
  if (out.numel() == 0) {
    return out;
  }

  const int64_t group = Hq / Hk;
  if (q.is_cpu()) {
    const float* sink_ptr = has_sink ? sink->data_ptr<float>() : nullptr;
    const torch::Tensor* kc_ptr = has_paged ? &(*k_cache) : nullptr;
    const torch::Tensor* vc_ptr = has_paged ? &(*v_cache) : nullptr;
    if (is_ragged) {
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "attention_prefill_cpu",
                                      [&] {
                                        AttentionPrefillCpu<scalar_t>(
                                            q, k, v, out, is_causal,
                                            static_cast<float>(sm_scale), cu_seqlens_q,
                                            cu_seqlens_k, sink_ptr, kc_ptr, vc_ptr,
                                            has_paged ? block_tables : std::nullopt,
                                            has_paged ? prefix_lens : std::nullopt);
                                      });
    } else {
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "attention_prefill_cpu",
                                      [&] {
                                        AttentionPrefillCpu<scalar_t>(
                                            q, k, v, out, is_causal,
                                            static_cast<float>(sm_scale), std::nullopt,
                                            std::nullopt, sink_ptr, nullptr, nullptr,
                                            std::nullopt, std::nullopt);
                                      });
    }
    return out;
  }

  TORCH_CHECK(q.is_cuda(), "attention_prefill: inputs must be on CPU or CUDA");
  c10::cuda::CUDAGuard guard(q.device());
  auto stream = at::cuda::getCurrentCUDAStream();

  AttentionPrefillParams params{};
  params.seq_q_len = is_ragged ? 0 : q.size(2);
  params.seq_k_len = is_ragged ? 0 : k.size(2);
  params.Hq = static_cast<int>(Hq);
  params.Hk = static_cast<int>(Hk);
  params.group = static_cast<int>(group);
  params.num_batches = is_ragged ? static_cast<int>(cu_seqlens_q->numel() - 1)
                                 : static_cast<int>(q.size(0));
  params.is_ragged = is_ragged;
  params.is_causal = is_causal;
  params.idx_is64 = is_ragged && (cu_seqlens_q->scalar_type() == at::kLong);
  params.is_paged = has_paged;
  params.bt_is64 = has_paged && block_tables->scalar_type() == at::kLong;
  params.pl_is64 = has_paged && prefix_lens->scalar_type() == at::kLong;
  params.block_size = has_paged ? k_cache->size(2) : 0;
  params.max_blocks = has_paged ? block_tables->size(1) : 0;
  params.sm_scale = static_cast<float>(sm_scale);
  params.sink = has_sink ? sink->data_ptr<float>() : nullptr;
  params.k_cache = has_paged ? k_cache->data_ptr() : nullptr;
  params.v_cache = has_paged ? v_cache->data_ptr() : nullptr;
  params.block_tables = has_paged ? block_tables->data_ptr() : nullptr;
  params.prefix_lens = has_paged ? prefix_lens->data_ptr() : nullptr;

  const void* cu_q_ptr = is_ragged ? cu_seqlens_q->data_ptr() : nullptr;
  const void* cu_k_ptr = (is_ragged && cu_seqlens_k.has_value()) ? cu_seqlens_k->data_ptr() : nullptr;
  const int64_t q_tokens = is_ragged ? q.size(0) : 0;

  // Split-K workspace (only for paged ragged inputs with kv_splits > 1 and a
  // supported head_dim; D=72 keeps the regular path).
  const bool split_k = kv_splits > 1 && has_paged && is_ragged && head_dim != 72;
  torch::Tensor split_workspace;
  if (split_k) {
    const auto f32 = q.options().dtype(at::kFloat);
    const int64_t mh = kv_splits * q_tokens * Hq;
    const int64_t out_elems = mh * head_dim;
    split_workspace = torch::empty({out_elems + 2 * mh}, f32);
    float* base = split_workspace.data_ptr<float>();
    params.split_k = true;
    params.num_kv_splits = static_cast<int>(kv_splits);
    params.total_q = q_tokens;
    params.partial_out = base;
    params.partial_m = base + out_elems;
    params.partial_l = base + out_elems + mh;
  } else {
    params.split_k = false;
    params.num_kv_splits = 1;
    params.total_q = q_tokens;
    params.partial_out = nullptr;
    params.partial_m = nullptr;
    params.partial_l = nullptr;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, dtype, "attention_prefill_cuda", [&] {
        using raw_t = typename RawTraits<scalar_t>::Type;
        const raw_t* qp = reinterpret_cast<const raw_t*>(q.data_ptr<scalar_t>());
        const raw_t* kp = reinterpret_cast<const raw_t*>(k.data_ptr<scalar_t>());
        const raw_t* vp = reinterpret_cast<const raw_t*>(v.data_ptr<scalar_t>());
        raw_t* op = reinterpret_cast<raw_t*>(out.data_ptr<scalar_t>());
        LaunchAttentionPrefillCuda<raw_t>(qp, kp, vp, op, params, cu_q_ptr, cu_k_ptr, q_tokens,
                                          head_dim, stream);
      });
  return out;
}

}  // namespace tinyops
