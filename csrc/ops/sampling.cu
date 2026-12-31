// Copyright (c) 2026 tinyops contributors.
// SPDX-License-Identifier: MIT
//
// \file tinyops/ops/sampling.cu
// \brief Logits / probability post-processing and sampling operators:
// softmax, log_softmax, argmax, top_k, top_k_renorm_probs, top_p_renorm_probs,
// min_p_renorm_prob, sampling_from_probs and sampling_from_logits.
//
// All row-wise kernels treat the last dimension as the vocabulary and the
// leading dimensions as independent rows. No host synchronization is used, so
// the operators are CUDA Graph compatible and support non-default streams.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

constexpr int kRowThreads = 256;
constexpr int kRowWarps = kRowThreads / 32;
constexpr int kMaxBlocksForRows = 65535;

// ---------------------------------------------------------------------------
// Shared CUDA reduction helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float WarpMax(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ float BlockSum(float v, float* warp_sums) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  v = WarpSum(v);
  if (lane == 0) {
    warp_sums[warp] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kRowWarps; ++w) {
      total += warp_sums[w];
    }
    warp_sums[0] = total;
  }
  __syncthreads();
  const float result = warp_sums[0];
  __syncthreads();
  return result;
}

__device__ __forceinline__ float BlockMax(float v, float* warp_maxs) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  v = WarpMax(v);
  if (lane == 0) {
    warp_maxs[warp] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float best = warp_maxs[0];
#pragma unroll
    for (int w = 1; w < kRowWarps; ++w) {
      best = fmaxf(best, warp_maxs[w]);
    }
    warp_maxs[0] = best;
  }
  __syncthreads();
  const float result = warp_maxs[0];
  __syncthreads();
  return result;
}

__device__ __forceinline__ bool BetterPair(float v, int i, float bv, int bi) {
  return (v > bv) || (v == bv && i < bi);
}

__device__ __forceinline__ void BlockArgMax(float& v, int& i, float* warp_v, int* warp_i) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, v, offset);
    const int oi = __shfl_down_sync(0xffffffffu, i, offset);
    if (BetterPair(ov, oi, v, i)) {
      v = ov;
      i = oi;
    }
  }
  if (lane == 0) {
    warp_v[warp] = v;
    warp_i[warp] = i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = warp_v[0];
    int bi = warp_i[0];
#pragma unroll
    for (int w = 1; w < kRowWarps; ++w) {
      if (BetterPair(warp_v[w], warp_i[w], bv, bi)) {
        bv = warp_v[w];
        bi = warp_i[w];
      }
    }
    warp_v[0] = bv;
    warp_i[0] = bi;
  }
  __syncthreads();
  v = warp_v[0];
  i = warp_i[0];
  __syncthreads();
}

// Inclusive prefix sum over kRowThreads values in shared memory.
__device__ __forceinline__ float BlockInclusiveScan(float val, float* shared) {
  const int tid = static_cast<int>(threadIdx.x);
  shared[tid] = val;
  __syncthreads();
#pragma unroll
  for (int offset = 1; offset < kRowThreads; offset <<= 1) {
    const float add = tid >= offset ? shared[tid - offset] : 0.0f;
    __syncthreads();
    shared[tid] += add;
    __syncthreads();
  }
  return shared[tid];
}

template <typename T>
__device__ __forceinline__ float LoadF(const T* p, int64_t i) {
  return static_cast<float>(p[i]);
}

__device__ __forceinline__ bool IsAligned16Dev(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ uint32_t NonNegFloatBits(float v) {
  return __float_as_uint(v <= 0.0f ? 0.0f : v);
}

__device__ __forceinline__ float UintAsNonNegFloat(uint32_t b) {
  return __uint_as_float(b);
}

constexpr int kTopKRadixCap = 1024;

// Order-preserving uint32 key for fp32 values (larger value -> larger key).
// -0.0 and +0.0 map to the same key so ties are broken by index.
__device__ __forceinline__ uint32_t FloatKey(float v) {
  uint32_t u = __float_as_uint(v);
  if (u == 0x80000000u) {
    u = 0u;
  }
  const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

__device__ __forceinline__ bool BetterKV(float av, int ai, float bv, int bi) {
  return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ int NextPow2(int n) {
  int p = 1;
  while (p < n) {
    p <<= 1;
  }
  return p;
}

// ---------------------------------------------------------------------------
// 128-bit vectorized row access helpers
// ---------------------------------------------------------------------------
template <typename T>
struct SampVec;

template <>
struct SampVec<float> {
  static constexpr int kElems = 4;
  using Raw = float4;

  __device__ static Raw LoadRaw(const float* p) { return *reinterpret_cast<const float4*>(p); }
  __device__ static void StoreRaw(float* p, Raw v) { *reinterpret_cast<float4*>(p) = v; }
  __device__ static void Unpack(Raw v, float* out) {
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  }
  __device__ static Raw Pack(const float* in) { return make_float4(in[0], in[1], in[2], in[3]); }
};

template <>
struct SampVec<double> {
  static constexpr int kElems = 2;
  using Raw = double2;

  __device__ static Raw LoadRaw(const double* p) { return *reinterpret_cast<const double2*>(p); }
  __device__ static void StoreRaw(double* p, Raw v) { *reinterpret_cast<double2*>(p) = v; }
  __device__ static void Unpack(Raw v, float* out) {
    out[0] = static_cast<float>(v.x);
    out[1] = static_cast<float>(v.y);
  }
  __device__ static Raw Pack(const float* in) { return make_double2(in[0], in[1]); }
};

template <>
struct SampVec<at::Half> {
  static constexpr int kElems = 8;
  using Raw = uint4;

  __device__ static Raw LoadRaw(const at::Half* p) {
    return *reinterpret_cast<const uint4*>(p);
  }
  __device__ static void StoreRaw(at::Half* p, Raw v) { *reinterpret_cast<uint4*>(p) = v; }
  __device__ static void Unpack(Raw v, float* out) {
    const uint32_t bits[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&bits[k]));
      out[2 * k] = f.x;
      out[2 * k + 1] = f.y;
    }
  }
  __device__ static Raw Pack(const float* in) {
    uint32_t bits[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const __half2 h = __float22half2_rn(make_float2(in[2 * k], in[2 * k + 1]));
      bits[k] = *reinterpret_cast<const uint32_t*>(&h);
    }
    return make_uint4(bits[0], bits[1], bits[2], bits[3]);
  }
};

template <>
struct SampVec<at::BFloat16> {
  static constexpr int kElems = 8;
  using Raw = uint4;

  __device__ static Raw LoadRaw(const at::BFloat16* p) {
    return *reinterpret_cast<const uint4*>(p);
  }
  __device__ static void StoreRaw(at::BFloat16* p, Raw v) { *reinterpret_cast<uint4*>(p) = v; }
  __device__ static void Unpack(Raw v, float* out) {
    const uint32_t bits[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits[k]));
      out[2 * k] = f.x;
      out[2 * k + 1] = f.y;
    }
  }
  __device__ static Raw Pack(const float* in) {
    uint32_t bits[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(in[2 * k], in[2 * k + 1]));
      bits[k] = *reinterpret_cast<const uint32_t*>(&h);
    }
    return make_uint4(bits[0], bits[1], bits[2], bits[3]);
  }
};

// Applies ``fn(index, value)`` to every element of a row, using 4-way unrolled
// 128-bit loads with a scalar fallback for unaligned rows / tail elements.
template <typename T, typename Fn>
__device__ __forceinline__ void RowScan(const T* __restrict__ row, int64_t V, bool aligned,
                                        Fn&& fn) {
  using Vt = SampVec<T>;
  constexpr int E = Vt::kElems;
  const int64_t tid = static_cast<int64_t>(threadIdx.x);
  const int64_t stride = static_cast<int64_t>(blockDim.x);
  int64_t tail = 0;
  if (aligned) {
    const int64_t chunks = V / E;
    int64_t c = tid;
    for (; c + 3 * stride < chunks; c += 4 * stride) {
      typename Vt::Raw r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        r[u] = Vt::LoadRaw(row + (c + u * stride) * E);
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float v[E];
        Vt::Unpack(r[u], v);
        const int64_t base = (c + u * stride) * E;
#pragma unroll
        for (int k = 0; k < E; ++k) {
          fn(base + k, v[k]);
        }
      }
    }
    for (; c < chunks; c += stride) {
      float v[E];
      Vt::Unpack(Vt::LoadRaw(row + c * E), v);
      const int64_t base = c * E;
#pragma unroll
      for (int k = 0; k < E; ++k) {
        fn(base + k, v[k]);
      }
    }
    tail = chunks * E;
  }
  for (int64_t d = tail + tid; d < V; d += stride) {
    fn(d, LoadF(row, d));
  }
}

// Vectorized read-modify-write over a row; ``fn(index, value)`` returns the
// output value. Requires both pointers aligned for the vector path.
template <typename T, typename Fn>
__device__ __forceinline__ void RowTransform(const T* __restrict__ src, T* __restrict__ dst,
                                             int64_t V, bool aligned, Fn&& fn) {
  using Vt = SampVec<T>;
  constexpr int E = Vt::kElems;
  const int64_t tid = static_cast<int64_t>(threadIdx.x);
  const int64_t stride = static_cast<int64_t>(blockDim.x);
  int64_t tail = 0;
  if (aligned) {
    const int64_t chunks = V / E;
    int64_t c = tid;
    for (; c + 3 * stride < chunks; c += 4 * stride) {
      typename Vt::Raw r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        r[u] = Vt::LoadRaw(src + (c + u * stride) * E);
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float v[E];
        Vt::Unpack(r[u], v);
        const int64_t base = (c + u * stride) * E;
        float o[E];
#pragma unroll
        for (int k = 0; k < E; ++k) {
          o[k] = fn(base + k, v[k]);
        }
        Vt::StoreRaw(dst + base, Vt::Pack(o));
      }
    }
    for (; c < chunks; c += stride) {
      float v[E];
      Vt::Unpack(Vt::LoadRaw(src + c * E), v);
      const int64_t base = c * E;
      float o[E];
#pragma unroll
      for (int k = 0; k < E; ++k) {
        o[k] = fn(base + k, v[k]);
      }
      Vt::StoreRaw(dst + base, Vt::Pack(o));
    }
    tail = chunks * E;
  }
  for (int64_t d = tail + tid; d < V; d += stride) {
    dst[d] = static_cast<T>(fn(d, LoadF(src, d)));
  }
}

__device__ __forceinline__ void HistAddInt(int* __restrict__ bins, uint32_t bin) {
  const unsigned active = __activemask();
  const unsigned peers = __match_any_sync(active, bin);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int leader = __ffs(peers) - 1;
  if (lane == leader) {
    atomicAdd(&bins[bin], __popc(peers));
  }
}

__device__ __forceinline__ void BitonicSortShared(float* vals, int* idxs, int n) {
  const int tid = static_cast<int>(threadIdx.x);
  const int threads = static_cast<int>(blockDim.x);
  for (int size = 2; size <= n; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int i = tid; i < n; i += threads) {
        if ((i & stride) == 0) {
          const int j = i | stride;
          const bool asc = ((i & size) == 0);
          const bool swap = asc ? BetterKV(vals[j], idxs[j], vals[i], idxs[i])
                                : BetterKV(vals[i], idxs[i], vals[j], idxs[j]);
          if (swap) {
            const float tv = vals[i];
            vals[i] = vals[j];
            vals[j] = tv;
            const int ti = idxs[i];
            idxs[i] = idxs[j];
            idxs[j] = ti;
          }
        }
      }
      __syncthreads();
    }
  }
}

struct TopKShared {
  int hist[256];
  float sel_val[kTopKRadixCap];
  int sel_idx[kTopKRadixCap];
  float eq_val[kTopKRadixCap];
  int eq_idx[kTopKRadixCap];
  int warp_cnt[kRowWarps];
  int warp_off[kRowWarps];
  int counter;
  int eq_counter;
  int tile_total;
  uint32_t prefix;
  int remaining;
  int equal_count;
};

// Radix-select the k-th largest float key (ties by smaller index) in shared state.
template <typename T>
__device__ void RadixSelectTopK(const T* xr, int64_t V, int64_t k, TopKShared& st,
                                uint32_t& thr_key, int& rank_in_tie, int& equal_count) {
  const int tid = static_cast<int>(threadIdx.x);
  const int threads = static_cast<int>(blockDim.x);
  const int K = static_cast<int>(k);
  const bool aligned = IsAligned16Dev(xr);
  if (tid == 0) {
    st.prefix = 0u;
    st.remaining = K;
    st.equal_count = 0;
  }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int b = tid; b < 256; b += threads) {
      st.hist[b] = 0;
    }
    __syncthreads();
    const uint32_t prefix = st.prefix;
    const uint32_t mask_hi = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
    RowScan(xr, V, aligned, [&](int64_t, float v) {
      const uint32_t key = FloatKey(v);
      if ((key & mask_hi) == (prefix & mask_hi)) {
        HistAddInt(st.hist, (key >> shift) & 0xFFu);
      }
    });
    __syncthreads();
    if (tid == 0) {
      int rem = st.remaining;
      int chosen = 0;
      int cum = 0;
      for (int b = 255; b >= 0; --b) {
        const int c = st.hist[b];
        if (cum + c >= rem) {
          chosen = b;
          rem -= cum;
          break;
        }
        cum += c;
      }
      st.prefix = prefix | (static_cast<uint32_t>(chosen) << shift);
      st.remaining = rem;
      if (shift == 0) {
        st.equal_count = st.hist[chosen];
      }
    }
    __syncthreads();
  }
  thr_key = st.prefix;
  rank_in_tie = st.remaining;
  equal_count = st.equal_count;
}

// Fill st.sel_val / st.sel_idx with the k selected elements (unordered for the
// strictly-greater group; ties are resolved to the smallest indices).
template <typename T>
__device__ void GatherTopKCandidates(const T* xr, int64_t V, int64_t k, TopKShared& st,
                                     uint32_t thr_key, int rank_in_tie, int equal_count) {
  const int tid = static_cast<int>(threadIdx.x);
  const int threads = static_cast<int>(blockDim.x);
  const int K = static_cast<int>(k);
  const int m = K - rank_in_tie;
  if (tid == 0) {
    st.counter = 0;
    st.eq_counter = 0;
  }
  __syncthreads();
  const bool gather_eq = equal_count <= K;
  const bool aligned = IsAligned16Dev(xr);
  RowScan(xr, V, aligned, [&](int64_t d, float v) {
    const uint32_t key = FloatKey(v);
    if (key > thr_key) {
      const int slot = atomicAdd(&st.counter, 1);
      if (slot < m) {
        st.sel_val[slot] = v;
        st.sel_idx[slot] = static_cast<int>(d);
      }
    } else if (gather_eq && key == thr_key) {
      const int slot = atomicAdd(&st.eq_counter, 1);
      if (slot < kTopKRadixCap) {
        st.eq_val[slot] = v;
        st.eq_idx[slot] = static_cast<int>(d);
      }
    }
  });
  __syncthreads();
  if (gather_eq) {
    const int eq_n = st.eq_counter < K ? st.eq_counter : K;
    const int n_eq = NextPow2(eq_n);
    for (int i = eq_n + tid; i < n_eq; i += threads) {
      st.eq_val[i] = -std::numeric_limits<float>::infinity();
      st.eq_idx[i] = std::numeric_limits<int>::max();
    }
    __syncthreads();
    if (n_eq > 1) {
      BitonicSortShared(st.eq_val, st.eq_idx, n_eq);
    }
    for (int i = tid; i < rank_in_tie; i += threads) {
      st.sel_val[m + i] = st.eq_val[i];
      st.sel_idx[m + i] = st.eq_idx[i];
    }
    __syncthreads();
    return;
  }
  // Many equal threshold values: collect the first rank_in_tie indices in
  // ascending index order using per-tile warp ballots.
  int collected = 0;
  for (int64_t base = 0; base < V && collected < rank_in_tie; base += kRowThreads) {
    const int64_t d = base + tid;
    const bool eq = (d < V) && (FloatKey(LoadF(xr, d)) == thr_key);
    const unsigned mask = __ballot_sync(0xffffffffu, eq);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
      st.warp_cnt[warp] = __popc(mask);
    }
    __syncthreads();
    if (tid == 0) {
      int sum = 0;
      for (int w = 0; w < kRowWarps; ++w) {
        st.warp_off[w] = sum;
        sum += st.warp_cnt[w];
      }
      st.tile_total = sum;
    }
    __syncthreads();
    const int tile_total = st.tile_total;
    if (eq) {
      const int rank = st.warp_off[warp] + __popc(mask & ((1u << lane) - 1u));
      const int pos = collected + rank;
      if (pos < rank_in_tie) {
        st.sel_val[m + pos] = LoadF(xr, d);
        st.sel_idx[m + pos] = static_cast<int>(d);
      }
    }
    collected += tile_total;
    __syncthreads();
  }
}

constexpr int64_t kSoftmaxSplitMinV = 16384;
constexpr int64_t kSoftmaxChunkSmall = 2048;
constexpr int64_t kSoftmaxChunkLarge = 4096;

// ---------------------------------------------------------------------------
// CPU helpers
// ---------------------------------------------------------------------------
template <typename T>
float CpuLoad(const T* p, int64_t i) {
  return static_cast<float>(p[i]);
}

// ---------------------------------------------------------------------------
// softmax / log_softmax / argmax
// ---------------------------------------------------------------------------
template <typename T>
__global__ void SoftmaxKernel(const T* __restrict__ x, float* __restrict__ out, int64_t rows,
                              int64_t V, bool log_out) {
  __shared__ float warp_s[kRowWarps];
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const T* xr = x + row * V;
  float* yr = out + row * V;
  float mx = -std::numeric_limits<float>::infinity();
  for (int64_t d = threadIdx.x; d < V; d += blockDim.x) {
    mx = fmaxf(mx, LoadF(xr, d));
  }
  mx = BlockMax(mx, warp_s);
  float sum = 0.0f;
  for (int64_t d = threadIdx.x; d < V; d += blockDim.x) {
    sum += expf(LoadF(xr, d) - mx);
  }
  sum = BlockSum(sum, warp_s);
  const float log_sum = logf(sum);
  for (int64_t d = threadIdx.x; d < V; d += blockDim.x) {
    const float shifted = LoadF(xr, d) - mx;
    yr[d] = log_out ? (shifted - log_sum) : (expf(shifted) / sum);
  }
}

template <typename T>
__global__ void SoftmaxPartialKernel(const T* __restrict__ x, float* __restrict__ partial_max,
                                     float* __restrict__ partial_sum, int64_t rows, int64_t V,
                                     int64_t chunks, int64_t chunk) {
  __shared__ float warp_s[kRowWarps];
  const int64_t block = static_cast<int64_t>(blockIdx.x);
  const int64_t row = block / chunks;
  const int64_t c = block % chunks;
  if (row >= rows || c >= chunks) {
    return;
  }
  const T* xr = x + row * V;
  const int64_t start = c * chunk;
  const int64_t end = start + chunk < V ? start + chunk : V;
  const int tid = static_cast<int>(threadIdx.x);
  float mx = -std::numeric_limits<float>::infinity();
  for (int64_t d = start + tid; d < end; d += blockDim.x) {
    mx = fmaxf(mx, LoadF(xr, d));
  }
  mx = BlockMax(mx, warp_s);
  float sum = 0.0f;
  for (int64_t d = start + tid; d < end; d += blockDim.x) {
    sum += expf(LoadF(xr, d) - mx);
  }
  sum = BlockSum(sum, warp_s);
  if (tid == 0) {
    partial_max[row * chunks + c] = mx;
    partial_sum[row * chunks + c] = sum;
  }
}

// Single global read of the chunk: fp32 values are cached in registers between
// the max pass and the exp-sum pass (same accumulation order as the two-pass
// kernel, so results are bit-identical).
template <typename T, int kIters>
__global__ void SoftmaxPartialCachedKernel(const T* __restrict__ x,
                                           float* __restrict__ partial_max,
                                           float* __restrict__ partial_sum, int64_t rows,
                                           int64_t V, int64_t chunks, int64_t chunk) {
  __shared__ float warp_s[kRowWarps];
  const int64_t block = static_cast<int64_t>(blockIdx.x);
  const int64_t row = block / chunks;
  const int64_t c = block - row * chunks;
  if (row >= rows || c >= chunks) {
    return;
  }
  const T* xr = x + row * V;
  const int64_t start = c * chunk;
  const int64_t end = start + chunk < V ? start + chunk : V;
  const int tid = static_cast<int>(threadIdx.x);
  float vals[kIters];
  float mx = -std::numeric_limits<float>::infinity();
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int64_t d = start + tid + static_cast<int64_t>(it) * kRowThreads;
    if (d < end) {
      const float v = LoadF(xr, d);
      vals[it] = v;
      mx = fmaxf(mx, v);
    } else {
      vals[it] = -std::numeric_limits<float>::infinity();
    }
  }
  mx = BlockMax(mx, warp_s);
  float sum = 0.0f;
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int64_t d = start + tid + static_cast<int64_t>(it) * kRowThreads;
    if (d < end) {
      sum += expf(vals[it] - mx);
    }
  }
  sum = BlockSum(sum, warp_s);
  if (tid == 0) {
    partial_max[row * chunks + c] = mx;
    partial_sum[row * chunks + c] = sum;
  }
}

template <typename T>
__global__ void SoftmaxFinalizeKernel(const T* __restrict__ x, float* __restrict__ out,
                                      const float* __restrict__ partial_max,
                                      const float* __restrict__ partial_sum, int64_t rows,
                                      int64_t V, int64_t chunks, int64_t chunk, bool log_out) {
  __shared__ float s_mx;
  __shared__ float s_sum;
  const int64_t block = static_cast<int64_t>(blockIdx.x);
  const int64_t row = block / chunks;
  const int64_t c = block % chunks;
  if (row >= rows || c >= chunks) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    const float* pm = partial_max + row * chunks;
    const float* ps = partial_sum + row * chunks;
    float mx = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < chunks; ++i) {
      mx = fmaxf(mx, pm[i]);
    }
    float sum = 0.0f;
    for (int64_t i = 0; i < chunks; ++i) {
      const float m = pm[i];
      if (m == mx) {
        sum += ps[i];
      } else if (m > -std::numeric_limits<float>::infinity()) {
        sum += ps[i] * expf(m - mx);
      }
    }
    s_mx = mx;
    s_sum = sum;
  }
  __syncthreads();
  const float mx = s_mx;
  const float sum = s_sum;
  const float log_sum = logf(sum);
  const T* xr = x + row * V;
  float* yr = out + row * V;
  const int64_t start = c * chunk;
  const int64_t end = start + chunk < V ? start + chunk : V;
  for (int64_t d = start + tid; d < end; d += blockDim.x) {
    const float shifted = LoadF(xr, d) - mx;
    yr[d] = log_out ? (shifted - log_sum) : (expf(shifted) / sum);
  }
}

template <typename T, bool kOnline>
__global__ void RowLogsumexpKernel(const T* __restrict__ x, float* __restrict__ out_max,
                                   float* __restrict__ out_logsum, int64_t rows, int64_t V) {
  __shared__ float warp_s[kRowWarps];
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const T* xr = x + row * V;
  const int tid = static_cast<int>(threadIdx.x);
  const bool aligned = IsAligned16Dev(xr);
  float mx;
  float sum = 0.0f;
  bool any_nan;
  if constexpr (kOnline) {
    // Online per-thread max + exp-sum: reads x from global memory once instead
    // of twice. The running sum is rescaled only when a new local maximum is
    // found, then combined across threads with rescale against the block max.
    // Used for 16-bit inputs where the extra instructions are hidden by the
    // larger L2/HBM traffic of a second pass; fp32 keeps the two-pass loop
    // below because its branchless expf chain is faster than the online update.
    float mx_local = -std::numeric_limits<float>::infinity();
    float s = 0.0f;
    bool has_nan = false;
    RowScan(xr, V, aligned, [&](int64_t, float v) {
      if (v != v) {
        has_nan = true;
      } else if (v > mx_local) {
        s = (mx_local > -std::numeric_limits<float>::infinity())
                ? s * expf(mx_local - v) + 1.0f
                : 1.0f;
        mx_local = v;
      } else if (v > -std::numeric_limits<float>::infinity()) {
        s += expf(v - mx_local);
      }
    });
    mx = BlockMax(mx_local, warp_s);
    any_nan = BlockSum(has_nan ? 1.0f : 0.0f, warp_s) > 0.0f;
    if (!any_nan) {
      if (mx == std::numeric_limits<float>::infinity() ||
          mx == -std::numeric_limits<float>::infinity()) {
        sum = 1.0f;
      } else {
        const float s_scaled = (mx_local > -std::numeric_limits<float>::infinity())
                                   ? s * expf(mx_local - mx)
                                   : 0.0f;
        sum = BlockSum(s_scaled, warp_s);
      }
    }
  } else {
    float mx_local = -std::numeric_limits<float>::infinity();
    bool has_nan = false;
    RowScan(xr, V, aligned, [&](int64_t, float v) {
      if (v != v) {
        has_nan = true;
      } else {
        mx_local = fmaxf(mx_local, v);
      }
    });
    mx = BlockMax(mx_local, warp_s);
    any_nan = BlockSum(has_nan ? 1.0f : 0.0f, warp_s) > 0.0f;
    if (!any_nan) {
      if (mx == std::numeric_limits<float>::infinity() ||
          mx == -std::numeric_limits<float>::infinity()) {
        sum = 1.0f;
      } else {
        RowScan(xr, V, aligned, [&](int64_t, float v) { sum += expf(v - mx); });
        sum = BlockSum(sum, warp_s);
      }
    }
  }
  if (tid == 0) {
    if (any_nan) {
      out_max[row] = std::numeric_limits<float>::quiet_NaN();
      out_logsum[row] = std::numeric_limits<float>::quiet_NaN();
    } else {
      out_max[row] = mx;
      out_logsum[row] = (mx == std::numeric_limits<float>::infinity() ||
                         mx == -std::numeric_limits<float>::infinity())
                            ? 0.0f
                            : logf(sum);
    }
  }
}

template <typename T>
__global__ void ArgmaxKernel(const T* __restrict__ x, int32_t* __restrict__ out, int64_t rows,
                             int64_t V) {
  __shared__ float warp_v[kRowWarps];
  __shared__ int warp_i[kRowWarps];
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const T* xr = x + row * V;
  float bv = -std::numeric_limits<float>::infinity();
  int bi = std::numeric_limits<int>::max();
  RowScan(xr, V, IsAligned16Dev(xr), [&](int64_t d, float v) {
    if (BetterPair(v, static_cast<int>(d), bv, bi)) {
      bv = v;
      bi = static_cast<int>(d);
    }
  });
  BlockArgMax(bv, bi, warp_v, warp_i);
  if (threadIdx.x == 0) {
    out[row] = bi == std::numeric_limits<int>::max() ? 0 : bi;
  }
}

template <typename T>
__global__ void TopK1Kernel(const T* __restrict__ x, float* __restrict__ out_val,
                            int32_t* __restrict__ out_idx, int64_t rows, int64_t V) {
  __shared__ float warp_v[kRowWarps];
  __shared__ int warp_i[kRowWarps];
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const T* xr = x + row * V;
  float bv = -std::numeric_limits<float>::infinity();
  int bi = std::numeric_limits<int>::max();
  RowScan(xr, V, IsAligned16Dev(xr), [&](int64_t d, float v) {
    if (BetterPair(v, static_cast<int>(d), bv, bi)) {
      bv = v;
      bi = static_cast<int>(d);
    }
  });
  BlockArgMax(bv, bi, warp_v, warp_i);
  if (threadIdx.x == 0) {
    out_val[row] = bv;
    out_idx[row] = bi == std::numeric_limits<int>::max() ? 0 : bi;
  }
}

template <typename T>
__global__ void TopKRadixKernel(const T* __restrict__ x, float* __restrict__ out_val,
                                int32_t* __restrict__ out_idx, int64_t rows, int64_t V,
                                int64_t k) {
  __shared__ TopKShared st;
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const T* xr = x + row * V;
  uint32_t thr_key;
  int rank_in_tie;
  int equal_count;
  RadixSelectTopK(xr, V, k, st, thr_key, rank_in_tie, equal_count);
  GatherTopKCandidates(xr, V, k, st, thr_key, rank_in_tie, equal_count);
  const int K = static_cast<int>(k);
  const int n = NextPow2(K);
  for (int i = K + static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
    st.sel_val[i] = -std::numeric_limits<float>::infinity();
    st.sel_idx[i] = std::numeric_limits<int>::max();
  }
  __syncthreads();
  if (n > 1) {
    BitonicSortShared(st.sel_val, st.sel_idx, n);
  }
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    out_val[row * k + i] = st.sel_val[i];
    out_idx[row * k + i] = st.sel_idx[i];
  }
}

// Multi-block radix-select top_k for small row counts: each pass splits the
// row across S blocks (coalesced 128-bit loads into a per-block shared
// histogram), then a merge kernel picks the winning radix bucket. State lives
// in a small int32 buffer so no host synchronization is required.
template <typename T>
__global__ void TopKPartialHistKernel(const T* __restrict__ x, int32_t* __restrict__ partial,
                                      const int32_t* __restrict__ state, int64_t rows, int64_t V,
                                      int S, int shift) {
  __shared__ int hist[256];
  const int b = static_cast<int>(blockIdx.x);
  const int64_t row = b / S;
  const int s = b - static_cast<int>(row) * S;
  if (row >= rows) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  for (int i = tid; i < 256; i += static_cast<int>(blockDim.x)) {
    hist[i] = 0;
  }
  __syncthreads();
  const T* xr = x + row * V;
  const uint32_t mask_hi = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
  const uint32_t prefix = (shift == 24) ? 0u : static_cast<uint32_t>(state[row * 3]);
  using Vt = SampVec<T>;
  constexpr int E = Vt::kElems;
  if (IsAligned16Dev(xr)) {
    const int64_t chunks = V / E;
    const int64_t c_begin = chunks * s / S;
    const int64_t c_end = chunks * (s + 1) / S;
    for (int64_t c = c_begin + tid; c < c_end; c += blockDim.x) {
      float v[E];
      Vt::Unpack(Vt::LoadRaw(xr + c * E), v);
#pragma unroll
      for (int k = 0; k < E; ++k) {
        const uint32_t key = FloatKey(v[k]);
        if ((key & mask_hi) == (prefix & mask_hi)) {
          HistAddInt(hist, (key >> shift) & 0xFFu);
        }
      }
    }
    if (s == S - 1) {
      for (int64_t d = chunks * E + tid; d < V; d += blockDim.x) {
        const uint32_t key = FloatKey(LoadF(xr, d));
        if ((key & mask_hi) == (prefix & mask_hi)) {
          HistAddInt(hist, (key >> shift) & 0xFFu);
        }
      }
    }
  } else {
    const int64_t d_begin = V * s / S;
    const int64_t d_end = V * (s + 1) / S;
    for (int64_t d = d_begin + tid; d < d_end; d += blockDim.x) {
      const uint32_t key = FloatKey(LoadF(xr, d));
      if ((key & mask_hi) == (prefix & mask_hi)) {
        HistAddInt(hist, (key >> shift) & 0xFFu);
      }
    }
  }
  __syncthreads();
  int32_t* out = partial + (row * S + s) * 256;
  for (int i = tid; i < 256; i += static_cast<int>(blockDim.x)) {
    out[i] = hist[i];
  }
}

__global__ void TopKMergeHistKernel(const int32_t* __restrict__ partial, int32_t* __restrict__ state,
                                    int64_t rows, int S, int shift, int64_t k) {
  __shared__ int hist[256];
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t* p = partial + row * S * 256;
  for (int i = tid; i < 256; i += static_cast<int>(blockDim.x)) {
    int sum = 0;
    for (int s = 0; s < S; ++s) {
      sum += p[s * 256 + i];
    }
    hist[i] = sum;
  }
  __syncthreads();
  if (tid == 0) {
    const uint32_t prefix = (shift == 24) ? 0u : static_cast<uint32_t>(state[row * 3]);
    int rem = (shift == 24) ? static_cast<int>(k) : state[row * 3 + 1];
    int chosen = 0;
    int cum = 0;
    for (int b = 255; b >= 0; --b) {
      const int c = hist[b];
      if (cum + c >= rem) {
        chosen = b;
        rem -= cum;
        break;
      }
      cum += c;
    }
    state[row * 3] = static_cast<int32_t>(prefix | (static_cast<uint32_t>(chosen) << shift));
    state[row * 3 + 1] = rem;
    if (shift == 0) {
      state[row * 3 + 2] = hist[chosen];
    }
  }
}

template <typename T>
__global__ void TopKGatherKernel(const T* __restrict__ x, float* __restrict__ out_val,
                                 int32_t* __restrict__ out_idx, const int32_t* __restrict__ state,
                                 int64_t rows, int64_t V, int64_t k) {
  __shared__ TopKShared st;
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const T* xr = x + row * V;
  const uint32_t thr_key = static_cast<uint32_t>(state[row * 3]);
  const int rank_in_tie = state[row * 3 + 1];
  const int equal_count = state[row * 3 + 2];
  GatherTopKCandidates(xr, V, k, st, thr_key, rank_in_tie, equal_count);
  const int K = static_cast<int>(k);
  const int n = NextPow2(K);
  for (int i = K + static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
    st.sel_val[i] = -std::numeric_limits<float>::infinity();
    st.sel_idx[i] = std::numeric_limits<int>::max();
  }
  __syncthreads();
  if (n > 1) {
    BitonicSortShared(st.sel_val, st.sel_idx, n);
  }
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    out_val[row * k + i] = st.sel_val[i];
    out_idx[row * k + i] = st.sel_idx[i];
  }
}

// ---------------------------------------------------------------------------
// top_k (values fp32, indices int32)
// ---------------------------------------------------------------------------
template <typename T>
__global__ void TopKKernel(const T* __restrict__ x, float* __restrict__ out_val,
                           int32_t* __restrict__ out_idx, int64_t rows, int64_t V, int64_t k) {
  __shared__ float warp_v[kRowWarps];
  __shared__ int warp_i[kRowWarps];
  extern __shared__ uint64_t bits[];
  const int64_t words = (V + 63) / 64;
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const T* xr = x + row * V;
  for (int64_t w = threadIdx.x; w < words; w += blockDim.x) {
    bits[w] = 0ULL;
  }
  __syncthreads();
  for (int64_t it = 0; it < k; ++it) {
    float bv = -std::numeric_limits<float>::infinity();
    int bi = std::numeric_limits<int>::max();
    for (int64_t d = threadIdx.x; d < V; d += blockDim.x) {
      const uint64_t mask = 1ULL << (d & 63);
      if (bits[d >> 6] & mask) {
        continue;
      }
      const float v = LoadF(xr, d);
      if (BetterPair(v, static_cast<int>(d), bv, bi)) {
        bv = v;
        bi = static_cast<int>(d);
      }
    }
    BlockArgMax(bv, bi, warp_v, warp_i);
    if (threadIdx.x == 0) {
      out_val[row * k + it] = bv;
      out_idx[row * k + it] = bi == std::numeric_limits<int>::max() ? 0 : bi;
      if (bi != std::numeric_limits<int>::max()) {
        bits[bi >> 6] |= 1ULL << (bi & 63);
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// top_k_renorm_probs / top_p_renorm_probs / min_p_renorm_prob
// ---------------------------------------------------------------------------
template <typename T>
__global__ void TopKRenormKernel(const T* __restrict__ probs, T* __restrict__ out, int64_t rows,
                                 int64_t V, int64_t k) {
  __shared__ float warp_s[kRowWarps];
  __shared__ float warp_v[kRowWarps];
  __shared__ int warp_i[kRowWarps];
  extern __shared__ uint64_t bits[];
  const int64_t words = (V + 63) / 64;
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const T* pr = probs + row * V;
  T* yr = out + row * V;
  for (int64_t w = threadIdx.x; w < words; w += blockDim.x) {
    bits[w] = 0ULL;
  }
  __syncthreads();
  for (int64_t it = 0; it < k; ++it) {
    float bv = -std::numeric_limits<float>::infinity();
    int bi = std::numeric_limits<int>::max();
    for (int64_t d = threadIdx.x; d < V; d += blockDim.x) {
      const uint64_t mask = 1ULL << (d & 63);
      if (bits[d >> 6] & mask) {
        continue;
      }
      const float v = LoadF(pr, d);
      if (BetterPair(v, static_cast<int>(d), bv, bi)) {
        bv = v;
        bi = static_cast<int>(d);
      }
    }
    BlockArgMax(bv, bi, warp_v, warp_i);
    if (threadIdx.x == 0 && bi != std::numeric_limits<int>::max()) {
      bits[bi >> 6] |= 1ULL << (bi & 63);
    }
    __syncthreads();
  }
  float sum = 0.0f;
  for (int64_t d = threadIdx.x; d < V; d += blockDim.x) {
    if (bits[d >> 6] & (1ULL << (d & 63))) {
      sum += LoadF(pr, d);
    }
  }
  sum = BlockSum(sum, warp_s);
  const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
  for (int64_t d = threadIdx.x; d < V; d += blockDim.x) {
    if (bits[d >> 6] & (1ULL << (d & 63))) {
      yr[d] = static_cast<T>(LoadF(pr, d) * inv);
    } else {
      yr[d] = static_cast<T>(0.0f);
    }
  }
}

template <typename T>
__global__ void TopKRenormRadixKernel(const T* __restrict__ probs, T* __restrict__ out,
                                      int64_t rows, int64_t V, int64_t k) {
  __shared__ TopKShared st;
  __shared__ float warp_s[kRowWarps];
  extern __shared__ uint64_t bits[];
  const int64_t words = (V + 63) / 64;
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const T* pr = probs + row * V;
  T* yr = out + row * V;
  const int tid = static_cast<int>(threadIdx.x);
  for (int64_t w = tid; w < words; w += blockDim.x) {
    bits[w] = 0ULL;
  }
  __syncthreads();
  uint32_t thr_key;
  int rank_in_tie;
  int equal_count;
  RadixSelectTopK(pr, V, k, st, thr_key, rank_in_tie, equal_count);
  GatherTopKCandidates(pr, V, k, st, thr_key, rank_in_tie, equal_count);
  const int K = static_cast<int>(k);
  if (tid == 0) {
    for (int i = 0; i < K; ++i) {
      const int idx = st.sel_idx[i];
      bits[idx >> 6] |= 1ULL << (idx & 63);
    }
  }
  __syncthreads();
  float sum = 0.0f;
  RowScan(pr, V, IsAligned16Dev(pr), [&](int64_t d, float v) {
    if (bits[d >> 6] & (1ULL << (d & 63))) {
      sum += v;
    }
  });
  sum = BlockSum(sum, warp_s);
  const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
  RowTransform(pr, yr, V, IsAligned16Dev(pr) && IsAligned16Dev(yr), [&](int64_t d, float v) {
    return (bits[d >> 6] & (1ULL << (d & 63))) ? v * inv : 0.0f;
  });
}

// Scalar fallback for rows whose pointers are not 16-byte aligned.
template <typename T>
__global__ void TopPRenormScalarKernel(const T* __restrict__ probs, T* __restrict__ out,
                                       int64_t rows, int64_t V, double topp) {
  __shared__ float warp_s[kRowWarps];
  __shared__ float scan[kRowThreads];
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const T* pr = probs + row * V;
  T* yr = out + row * V;
  const int tid = static_cast<int>(threadIdx.x);
  if (topp <= 0.0 || topp >= 1.0) {
    for (int64_t d = tid; d < V; d += blockDim.x) {
      yr[d] = pr[d];
    }
    return;
  }
  float total = 0.0f;
  float max_p = 0.0f;
  for (int64_t d = tid; d < V; d += blockDim.x) {
    const float p = fmaxf(LoadF(pr, d), 0.0f);
    total += p;
    max_p = fmaxf(max_p, p);
  }
  total = BlockSum(total, warp_s);
  max_p = BlockMax(max_p, warp_s);
  if (total <= 0.0f) {
    for (int64_t d = tid; d < V; d += blockDim.x) {
      yr[d] = static_cast<T>(0.0f);
    }
    return;
  }
  const float target = static_cast<float>(topp) * total;
  uint32_t lo = 0u;
  uint32_t hi = NonNegFloatBits(max_p);
  // Find the largest threshold t with sum_{p >= t} p >= target.
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo + 1) / 2;
    const float t = UintAsNonNegFloat(mid);
    float s = 0.0f;
    for (int64_t d = tid; d < V; d += blockDim.x) {
      const float p = fmaxf(LoadF(pr, d), 0.0f);
      if (p >= t) {
        s += p;
      }
    }
    s = BlockSum(s, warp_s);
    if (s >= target) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const float threshold = UintAsNonNegFloat(lo);
  float sum_gt = 0.0f;
  for (int64_t d = tid; d < V; d += blockDim.x) {
    const float p = fmaxf(LoadF(pr, d), 0.0f);
    if (p > threshold) {
      sum_gt += p;
    }
  }
  sum_gt = BlockSum(sum_gt, warp_s);
  const float need = target - sum_gt;

  // Contiguous chunk per thread for index-ordered tie selection.
  const int64_t chunk = (V + kRowThreads - 1) / kRowThreads;
  const int64_t begin = static_cast<int64_t>(tid) * chunk;
  const int64_t end = begin + chunk < V ? begin + chunk : V;
  float tie_sum = 0.0f;
  for (int64_t d = begin; d < end; ++d) {
    const float p = fmaxf(LoadF(pr, d), 0.0f);
    if (p == threshold) {
      tie_sum += p;
    }
  }
  const float prefix_tie = BlockInclusiveScan(tie_sum, scan) - tie_sum;
  __syncthreads();

  auto selected = [&](int64_t d, float& acc) -> bool {
    const float p = fmaxf(LoadF(pr, d), 0.0f);
    if (p > threshold) {
      return true;
    }
    if (p == threshold && acc < need) {
      acc += p;
      return true;
    }
    return false;
  };

  float local_sel = 0.0f;
  {
    float acc = prefix_tie;
    for (int64_t d = begin; d < end; ++d) {
      if (selected(d, acc)) {
        local_sel += fmaxf(LoadF(pr, d), 0.0f);
      }
    }
  }
  const float sum_sel = BlockSum(local_sel, warp_s);
  const float inv = sum_sel > 0.0f ? 1.0f / sum_sel : 0.0f;
  {
    float acc = prefix_tie;
    for (int64_t d = begin; d < end; ++d) {
      if (selected(d, acc)) {
        yr[d] = static_cast<T>(fmaxf(LoadF(pr, d), 0.0f) * inv);
      } else {
        yr[d] = static_cast<T>(0.0f);
      }
    }
  }
}

// Radix-select the nucleus threshold with conflict-free per-thread 5-bit
// histograms (7 vectorized passes instead of a 32-step bitwise binary search)
// and emit the renormalized row in a single coalesced pass.
template <typename T>
__global__ void TopPRenormKernel(const T* __restrict__ probs, T* __restrict__ out, int64_t rows,
                                 int64_t V, double topp) {
  constexpr int kHistStride = 33;
  constexpr int kPasses = 7;
  constexpr int kShifts[kPasses] = {27, 22, 17, 12, 7, 2, 0};
  constexpr int kBits[kPasses] = {5, 5, 5, 5, 5, 5, 2};
  __shared__ float thr_hist[kRowThreads * kHistStride];
  __shared__ float hist[32];
  __shared__ int cnt_hist[4];
  __shared__ int tie_warp_tot[kRowWarps];
  __shared__ uint32_t sh_prefix;
  __shared__ float sh_cum;
  __shared__ float sh_target;
  __shared__ int sh_zero;
  __shared__ int sh_num_ties;
  __shared__ int sh_nsel;
  __shared__ float sh_inv;
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const T* pr = probs + row * V;
  T* yr = out + row * V;
  const int tid = static_cast<int>(threadIdx.x);
  const bool aligned = IsAligned16Dev(pr) && IsAligned16Dev(yr);
  if (topp <= 0.0 || topp >= 1.0) {
    RowTransform(pr, yr, V, aligned, [](int64_t, float v) { return v; });
    return;
  }
  if (tid == 0) {
    sh_prefix = 0u;
    sh_cum = 0.0f;
    sh_target = 0.0f;
    sh_zero = 0;
    sh_num_ties = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      cnt_hist[b] = 0;
    }
  }
  __syncthreads();
  float* th = thr_hist + tid * kHistStride;
  for (int pass = 0; pass < kPasses; ++pass) {
    const int shift = kShifts[pass];
    const int nb = kBits[pass];
    const int nbins = 1 << nb;
    const uint32_t bin_mask = static_cast<uint32_t>(nbins - 1);
    const uint32_t mask_hi = (shift + nb >= 32) ? 0u : (0xFFFFFFFFu << (shift + nb));
    for (int b = 0; b < kHistStride; ++b) {
      th[b] = 0.0f;
    }
    const uint32_t prefix = sh_prefix;
    const bool last_pass = (pass == kPasses - 1);
    RowScan(pr, V, IsAligned16Dev(pr), [&](int64_t, float v) {
      const float p = fmaxf(v, 0.0f);
      const uint32_t key = __float_as_uint(p);
      if ((key & mask_hi) == (prefix & mask_hi)) {
        const uint32_t bin = (key >> shift) & bin_mask;
        th[bin] += p;
        if (last_pass) {
          atomicAdd(&cnt_hist[bin], 1);
        }
      }
    });
    __syncthreads();
    if (tid < nbins) {
      float s = 0.0f;
      for (int t = 0; t < kRowThreads; ++t) {
        s += thr_hist[t * kHistStride + tid];
      }
      hist[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
      if (pass == 0) {
        float total = 0.0f;
        for (int b = 0; b < nbins; ++b) {
          total += hist[b];
        }
        if (!(total > 0.0f)) {
          sh_zero = 1;
        } else {
          sh_target = static_cast<float>(topp) * total;
        }
      }
      if (!sh_zero) {
        const uint32_t prefix_cur = sh_prefix;
        float acc = sh_cum;
        int chosen = 0;
        for (int b = nbins - 1; b >= 0; --b) {
          acc += hist[b];
          if (acc >= sh_target) {
            chosen = b;
            break;
          }
        }
        // sh_cum holds the sum of all elements strictly above the chosen bin.
        sh_prefix = prefix_cur | (static_cast<uint32_t>(chosen) << shift);
        sh_cum = acc - hist[chosen];
        if (last_pass) {
          sh_num_ties = cnt_hist[chosen];
        }
      }
    }
    __syncthreads();
    if (sh_zero) {
      break;
    }
  }
  if (sh_zero) {
    RowTransform(pr, yr, V, aligned, [](int64_t, float) { return 0.0f; });
    return;
  }
  if (tid == 0) {
    const float threshold = __uint_as_float(sh_prefix);
    const float need = sh_target - sh_cum;
    const int num_ties = sh_num_ties;
    int n_sel = 0;
    float acc = 0.0f;
    while (acc < need && n_sel < num_ties) {
      acc += threshold;
      ++n_sel;
    }
    const float sum_sel = sh_cum + acc;
    sh_nsel = n_sel;
    sh_inv = sum_sel > 0.0f ? 1.0f / sum_sel : 0.0f;
  }
  __syncthreads();
  const uint32_t thr_key = sh_prefix;
  const int n_sel = sh_nsel;
  const int num_ties = sh_num_ties;
  const float inv = sh_inv;
  if (n_sel >= num_ties) {
    RowTransform(pr, yr, V, aligned, [=](int64_t, float v) {
      const float p = fmaxf(v, 0.0f);
      const uint32_t key = __float_as_uint(p);
      return key >= thr_key ? p * inv : 0.0f;
    });
    return;
  }
  if (n_sel == 0) {
    RowTransform(pr, yr, V, aligned, [=](int64_t, float v) {
      const float p = fmaxf(v, 0.0f);
      const uint32_t key = __float_as_uint(p);
      return key > thr_key ? p * inv : 0.0f;
    });
    return;
  }
  // Only part of the threshold ties are kept: select the first n_sel ties in
  // index order with a coalesced, vectorized tile scan.
  using Vt = SampVec<T>;
  constexpr int E = Vt::kElems;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  int64_t tie_base = 0;
  const int64_t chunks = V / E;
  const int64_t tiles = (chunks + kRowThreads - 1) / kRowThreads;
  for (int64_t tile = 0; tile < tiles; ++tile) {
    const int64_t c = tile * kRowThreads + tid;
    const bool active = c < chunks;
    float v[E];
    int local_ord[E];
    int cnt = 0;
    if (active) {
      Vt::Unpack(Vt::LoadRaw(pr + c * E), v);
#pragma unroll
      for (int k = 0; k < E; ++k) {
        const float p = fmaxf(v[k], 0.0f);
        const uint32_t key = __float_as_uint(p);
        local_ord[k] = cnt;
        if (key == thr_key) {
          ++cnt;
        }
      }
    }
    int incl = cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int up = __shfl_up_sync(0xffffffffu, incl, off);
      if (lane >= off) {
        incl += up;
      }
    }
    if (lane == 31) {
      tie_warp_tot[warp] = incl;
    }
    __syncthreads();
    int warp_base = 0;
    int tile_total = 0;
#pragma unroll
    for (int w = 0; w < kRowWarps; ++w) {
      const int t = tie_warp_tot[w];
      if (w < warp) {
        warp_base += t;
      }
      tile_total += t;
    }
    const int64_t unit_base = tie_base + warp_base + (incl - cnt);
    if (active) {
      float o[E];
#pragma unroll
      for (int k = 0; k < E; ++k) {
        const float p = fmaxf(v[k], 0.0f);
        const uint32_t key = __float_as_uint(p);
        bool sel = false;
        if (key > thr_key) {
          sel = true;
        } else if (key == thr_key) {
          sel = (unit_base + local_ord[k]) < n_sel;
        }
        o[k] = sel ? p * inv : 0.0f;
      }
      Vt::StoreRaw(yr + c * E, Vt::Pack(o));
    }
    tie_base += tile_total;
    __syncthreads();
  }
  const int64_t tail_start = chunks * E;
  if (tid == 0 && tail_start < V) {
    int64_t ord = tie_base;
    for (int64_t d = tail_start; d < V; ++d) {
      const float p = fmaxf(LoadF(pr, d), 0.0f);
      const uint32_t key = __float_as_uint(p);
      bool sel = false;
      if (key > thr_key) {
        sel = true;
      } else if (key == thr_key) {
        sel = ord < n_sel;
        ++ord;
      }
      yr[d] = static_cast<T>(sel ? p * inv : 0.0f);
    }
  }
}

template <typename T>
__global__ void MinPRenormKernel(const T* __restrict__ probs, T* __restrict__ out, int64_t rows,
                                 int64_t V, double min_p) {
  __shared__ float warp_s[kRowWarps];
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const T* pr = probs + row * V;
  T* yr = out + row * V;
  const bool aligned = IsAligned16Dev(pr) && IsAligned16Dev(yr);
  if (min_p <= 0.0) {
    RowTransform(pr, yr, V, aligned, [](int64_t, float v) { return v; });
    return;
  }
  float max_p = 0.0f;
  RowScan(pr, V, IsAligned16Dev(pr),
          [&](int64_t, float v) { max_p = fmaxf(max_p, fmaxf(v, 0.0f)); });
  max_p = BlockMax(max_p, warp_s);
  const float threshold = static_cast<float>(min_p) * max_p;
  float sum = 0.0f;
  RowScan(pr, V, IsAligned16Dev(pr), [&](int64_t, float v) {
    const float p = fmaxf(v, 0.0f);
    if (p >= threshold) {
      sum += p;
    }
  });
  sum = BlockSum(sum, warp_s);
  const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
  RowTransform(pr, yr, V, aligned, [&](int64_t, float v) {
    const float p = fmaxf(v, 0.0f);
    return p >= threshold ? p * inv : 0.0f;
  });
}

// ---------------------------------------------------------------------------
// sampling_from_probs / sampling_from_logits
// ---------------------------------------------------------------------------
__device__ __forceinline__ float WarpInclusiveScan(float v) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const float n = __shfl_up_sync(0xffffffffu, v, offset);
    if (lane >= offset) {
      v += n;
    }
  }
  return v;
}

__device__ __forceinline__ int WarpMaxInt(int v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = max(v, __shfl_down_sync(0xffffffffu, v, offset));
  }
  return v;
}

// Scans [lo, hi) in index order over tiles of kRowThreads elements and returns
// the first index d whose inclusive weight prefix exceeds ``target`` (weights
// must be non-negative, so the crossing thread is unique). Returns -1 when the
// range does not cross; in that case ``target`` is reduced by the total weight
// of the range so the caller can continue with the following range.
template <typename WeightFn>
__device__ int BlockFindCrossing(int64_t lo, int64_t hi, float& target, float* warp_s,
                                 int* shared_choice, WeightFn&& weight) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  float rem = fmaxf(target, 0.0f);
  if (tid == 0) {
    *shared_choice = -1;
  }
  __syncthreads();
  for (int64_t base = lo; base < hi; base += kRowThreads) {
    const int64_t d = base + tid;
    const float w = (d < hi) ? weight(d) : 0.0f;
    float inc = WarpInclusiveScan(w);
    if (lane == 31) {
      warp_s[warp] = inc;
    }
    __syncthreads();
    float warp_off = 0.0f;
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < kRowWarps; ++i) {
      const float ws = warp_s[i];
      if (i < warp) {
        warp_off += ws;
      }
      total += ws;
    }
    inc += warp_off;
    const float exc = inc - w;
    if (d < hi && exc <= rem && inc > rem) {
      *shared_choice = static_cast<int>(d);
    }
    __syncthreads();
    if (*shared_choice >= 0) {
      target = rem;
      return *shared_choice;
    }
    rem -= total;
  }
  target = rem;
  return -1;
}

// Returns the largest index in [lo, hi) whose weight is strictly positive, or
// -1 when no element is positive.
template <typename WeightFn>
__device__ int BlockLastPositive(int64_t lo, int64_t hi, int* warp_i, WeightFn&& weight) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  int best = -1;
  for (int64_t d = lo + tid; d < hi; d += kRowThreads) {
    if (weight(d) > 0.0f) {
      best = static_cast<int>(d);
    }
  }
  best = WarpMaxInt(best);
  if (lane == 0) {
    warp_i[warp] = best;
  }
  __syncthreads();
  int result = -1;
#pragma unroll
  for (int i = 0; i < kRowWarps; ++i) {
    result = max(result, warp_i[i]);
  }
  return result;
}

template <typename T>
__global__ void SamplingFromProbsKernel(const T* __restrict__ probs,
                                        const float* __restrict__ uniforms,
                                        int32_t* __restrict__ out, int64_t rows, int64_t V) {
  __shared__ float warp_s[kRowWarps];
  __shared__ int warp_i[kRowWarps];
  __shared__ int shared_choice;
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const T* pr = probs + row * V;
  const int tid = static_cast<int>(threadIdx.x);
  float local = 0.0f;
  RowScan(pr, V, IsAligned16Dev(pr), [&](int64_t, float v) { local += v; });
  const float total = BlockSum(local, warp_s);
  float u = uniforms[row];
  u = fminf(fmaxf(u, 0.0f), 1.0f);
  int chosen = -1;
  if (total > 0.0f) {
    float target = u * total;
    chosen = BlockFindCrossing(0, V, target, warp_s, &shared_choice,
                               [&](int64_t d) { return LoadF(pr, d); });
  }
  if (chosen < 0) {
    // Fallback: target at/above total, or all-zero row -> last positive index.
    chosen = BlockLastPositive(0, V, warp_i, [&](int64_t d) { return LoadF(pr, d); });
    if (chosen < 0) {
      chosen = 0;
    }
  }
  if (tid == 0) {
    out[row] = chosen;
  }
}

template <typename T>
__global__ void SamplingFromLogitsKernel(const T* __restrict__ logits,
                                         const float* __restrict__ uniforms,
                                         int32_t* __restrict__ out, int64_t rows, int64_t V,
                                         double temperature) {
  __shared__ float warp_s[kRowWarps];
  __shared__ float warp_v[kRowWarps];
  __shared__ int warp_i[kRowWarps];
  __shared__ int shared_choice;
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const T* lr = logits + row * V;
  const int tid = static_cast<int>(threadIdx.x);
  const bool aligned = IsAligned16Dev(lr);
  if (temperature <= 0.0) {
    float bv = -std::numeric_limits<float>::infinity();
    int bi = std::numeric_limits<int>::max();
    RowScan(lr, V, aligned, [&](int64_t d, float v) {
      if (BetterPair(v, static_cast<int>(d), bv, bi)) {
        bv = v;
        bi = static_cast<int>(d);
      }
    });
    BlockArgMax(bv, bi, warp_v, warp_i);
    if (tid == 0) {
      out[row] = bi == std::numeric_limits<int>::max() ? 0 : bi;
    }
    return;
  }
  const float inv_t = static_cast<float>(1.0 / temperature);
  float mx_local = -std::numeric_limits<float>::infinity();
  RowScan(lr, V, aligned, [&](int64_t, float v) { mx_local = fmaxf(mx_local, v); });
  const float mx = BlockMax(mx_local, warp_s);
  float sum_local = 0.0f;
  RowScan(lr, V, aligned, [&](int64_t, float v) { sum_local += expf((v - mx) * inv_t); });
  const float total = BlockSum(sum_local, warp_s);
  float u = uniforms[row];
  u = fminf(fmaxf(u, 0.0f), 1.0f);
  int chosen = -1;
  if (total > 0.0f) {
    float target = u * total;
    chosen = BlockFindCrossing(0, V, target, warp_s, &shared_choice,
                               [&](int64_t d) { return expf((LoadF(lr, d) - mx) * inv_t); });
  }
  if (chosen < 0) {
    chosen = BlockLastPositive(0, V, warp_i,
                               [&](int64_t d) { return expf((LoadF(lr, d) - mx) * inv_t); });
    if (chosen < 0) {
      chosen = 0;
    }
  }
  if (tid == 0) {
    out[row] = chosen;
  }
}

// ---------------------------------------------------------------------------
// Split-V sampling for large vocabularies: the partial kernel reads each chunk
// once in parallel, the finalize kernel (one block per row) combines the chunk
// sums to locate the crossing chunk and scans only that chunk in index order.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void SamplingProbsPartialKernel(const T* __restrict__ probs,
                                           float* __restrict__ partial_sum, int64_t rows,
                                           int64_t V, int64_t chunks, int64_t chunk) {
  __shared__ float warp_s[kRowWarps];
  const int64_t block = static_cast<int64_t>(blockIdx.x);
  const int64_t row = block / chunks;
  const int64_t c = block - row * chunks;
  if (row >= rows || c >= chunks) {
    return;
  }
  const T* xr = probs + row * V;
  const int64_t start = c * chunk;
  const int64_t end = start + chunk < V ? start + chunk : V;
  float sum = 0.0f;
  RowScan(xr + start, end - start, IsAligned16Dev(xr + start),
          [&](int64_t, float v) { sum += v; });
  sum = BlockSum(sum, warp_s);
  if (threadIdx.x == 0) {
    partial_sum[row * chunks + c] = sum;
  }
}

template <typename T>
__global__ void SamplingProbsFinalizeKernel(const T* __restrict__ probs,
                                            const float* __restrict__ uniforms,
                                            const float* __restrict__ partial_sum,
                                            int32_t* __restrict__ out, int64_t rows, int64_t V,
                                            int64_t chunks, int64_t chunk) {
  __shared__ float warp_s[kRowWarps];
  __shared__ int warp_i[kRowWarps];
  __shared__ int shared_choice;
  __shared__ int s_chunk;
  __shared__ float s_target;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const T* xr = probs + row * V;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    const float* ps = partial_sum + row * chunks;
    float total = 0.0f;
    for (int64_t c = 0; c < chunks; ++c) {
      total += ps[c];
    }
    int start_c = -1;
    float rem = 0.0f;
    if (total > 0.0f) {
      float u = fminf(fmaxf(uniforms[row], 0.0f), 1.0f);
      const float target = u * total;
      float prefix = 0.0f;
      for (int64_t c = 0; c < chunks; ++c) {
        if (prefix + ps[c] > target) {
          start_c = static_cast<int>(c);
          rem = target - prefix;
          break;
        }
        prefix += ps[c];
      }
    }
    s_chunk = start_c;
    s_target = rem;
  }
  __syncthreads();
  const int start_c = s_chunk;
  int chosen = -1;
  if (start_c >= 0) {
    float target = s_target;
    for (int64_t c = start_c; c < chunks; ++c) {
      const int64_t start = c * chunk;
      const int64_t end = start + chunk < V ? start + chunk : V;
      chosen = BlockFindCrossing(start, end, target, warp_s, &shared_choice,
                                 [&](int64_t d) { return LoadF(xr, d); });
      if (chosen >= 0) {
        break;
      }
    }
  }
  if (chosen < 0) {
    chosen = BlockLastPositive(0, V, warp_i, [&](int64_t d) { return LoadF(xr, d); });
    if (chosen < 0) {
      chosen = 0;
    }
  }
  if (tid == 0) {
    out[row] = chosen;
  }
}

template <typename T, int kIters>
__global__ void SamplingLogitsPartialKernel(const T* __restrict__ logits,
                                            float* __restrict__ partial_max,
                                            float* __restrict__ partial_sum, int64_t rows,
                                            int64_t V, int64_t chunks, int64_t chunk,
                                            float inv_t) {
  __shared__ float warp_s[kRowWarps];
  const int64_t block = static_cast<int64_t>(blockIdx.x);
  const int64_t row = block / chunks;
  const int64_t c = block - row * chunks;
  if (row >= rows || c >= chunks) {
    return;
  }
  const T* xr = logits + row * V;
  const int64_t start = c * chunk;
  const int64_t end = start + chunk < V ? start + chunk : V;
  const int tid = static_cast<int>(threadIdx.x);
  float vals[kIters];
  float mx = -std::numeric_limits<float>::infinity();
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int64_t d = start + tid + static_cast<int64_t>(it) * kRowThreads;
    if (d < end) {
      const float v = LoadF(xr, d);
      vals[it] = v;
      mx = fmaxf(mx, v);
    } else {
      vals[it] = -std::numeric_limits<float>::infinity();
    }
  }
  mx = BlockMax(mx, warp_s);
  float sum = 0.0f;
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int64_t d = start + tid + static_cast<int64_t>(it) * kRowThreads;
    if (d < end) {
      sum += expf((vals[it] - mx) * inv_t);
    }
  }
  sum = BlockSum(sum, warp_s);
  if (tid == 0) {
    partial_max[row * chunks + c] = mx;
    partial_sum[row * chunks + c] = sum;
  }
}

template <typename T>
__global__ void SamplingLogitsFinalizeKernel(const T* __restrict__ logits,
                                             const float* __restrict__ uniforms,
                                             const float* __restrict__ partial_max,
                                             const float* __restrict__ partial_sum,
                                             int32_t* __restrict__ out, int64_t rows, int64_t V,
                                             int64_t chunks, int64_t chunk,
                                             double temperature) {
  __shared__ float warp_s[kRowWarps];
  __shared__ int warp_i[kRowWarps];
  __shared__ int shared_choice;
  __shared__ float s_mx;
  __shared__ int s_chunk;
  __shared__ float s_target;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const T* lr = logits + row * V;
  const int tid = static_cast<int>(threadIdx.x);
  const float inv_t = static_cast<float>(1.0 / temperature);
  if (tid == 0) {
    const float* pm = partial_max + row * chunks;
    const float* ps = partial_sum + row * chunks;
    float mx = -std::numeric_limits<float>::infinity();
    for (int64_t c = 0; c < chunks; ++c) {
      mx = fmaxf(mx, pm[c]);
    }
    float total = 0.0f;
    for (int64_t c = 0; c < chunks; ++c) {
      const float m = pm[c];
      if (m == mx) {
        total += ps[c];
      } else if (m > -std::numeric_limits<float>::infinity()) {
        total += ps[c] * expf((m - mx) * inv_t);
      }
    }
    int start_c = -1;
    float rem = 0.0f;
    if (total > 0.0f) {
      float u = fminf(fmaxf(uniforms[row], 0.0f), 1.0f);
      const float target = u * total;
      float prefix = 0.0f;
      for (int64_t c = 0; c < chunks; ++c) {
        const float m = pm[c];
        float w = 0.0f;
        if (m == mx) {
          w = ps[c];
        } else if (m > -std::numeric_limits<float>::infinity()) {
          w = ps[c] * expf((m - mx) * inv_t);
        }
        if (prefix + w > target) {
          start_c = static_cast<int>(c);
          rem = target - prefix;
          break;
        }
        prefix += w;
      }
    }
    s_mx = mx;
    s_chunk = start_c;
    s_target = rem;
  }
  __syncthreads();
  const float mx = s_mx;
  auto weight = [&](int64_t d) { return expf((LoadF(lr, d) - mx) * inv_t); };
  const int start_c = s_chunk;
  int chosen = -1;
  if (start_c >= 0) {
    float target = s_target;
    for (int64_t c = start_c; c < chunks; ++c) {
      const int64_t start = c * chunk;
      const int64_t end = start + chunk < V ? start + chunk : V;
      chosen = BlockFindCrossing(start, end, target, warp_s, &shared_choice, weight);
      if (chosen >= 0) {
        break;
      }
    }
  }
  if (chosen < 0) {
    chosen = BlockLastPositive(0, V, warp_i, weight);
    if (chosen < 0) {
      chosen = 0;
    }
  }
  if (tid == 0) {
    out[row] = chosen;
  }
}

__device__ __forceinline__ int64_t ReadTokenIndex(const void* ptr, int64_t i, bool is64) {
  return is64 ? static_cast<const int64_t*>(ptr)[i] : static_cast<const int32_t*>(ptr)[i];
}

template <typename T>
__global__ void ChainSpeculativeSamplingKernel(
    const T* __restrict__ draft_probs, const void* __restrict__ draft_token_ids, bool ids64,
    const T* __restrict__ target_probs, const float* __restrict__ uniforms,
    int32_t* __restrict__ out_ids, int32_t* __restrict__ accepted_num,
    int32_t* __restrict__ emitted_num, int64_t B, int64_t S, int64_t V) {
  __shared__ float warp_s[kRowWarps];
  __shared__ float scan[kRowThreads];
  __shared__ int s_choice;
  __shared__ int s_pos;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= B) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t slots = S + 1;
  const T* dp = draft_probs + row * S * V;
  const T* tp = target_probs + row * slots * V;
  const float* urow = uniforms + row * slots;
  int32_t* out = out_ids + row * slots;
  if (tid == 0) {
    int pos = static_cast<int>(S);
    int indep = 0;
    bool prefix = true;
    for (int64_t i = 0; i < S; ++i) {
      const int64_t id = ReadTokenIndex(draft_token_ids, row * S + i, ids64);
      const bool valid = (id >= 0 && id < V);
      const float u = fminf(fmaxf(urow[i], 0.0f), 1.0f);
      const float p = valid ? LoadF(dp + i * V, id) : 0.0f;
      const float q = valid ? LoadF(tp + i * V, id) : 0.0f;
      const bool accept = valid && (u * p < q);
      if (accept) {
        ++indep;
        if (prefix) {
          out[i] = static_cast<int32_t>(id);
        }
      } else if (prefix) {
        pos = static_cast<int>(i);
        prefix = false;
      }
    }
    if (prefix) {
      pos = static_cast<int>(S);
    }
    s_pos = pos;
    accepted_num[row] = indep;
    emitted_num[row] = pos;
  }
  __syncthreads();
  const int pos = s_pos;
  const bool all_accepted = (pos == static_cast<int>(S));
  const T* tp_row = tp + static_cast<int64_t>(pos) * V;
  const T* dp_row = all_accepted ? nullptr : (dp + static_cast<int64_t>(pos) * V);
  bool use_target = all_accepted;
  auto value = [&](int64_t d) -> float {
    if (use_target) {
      return fmaxf(LoadF(tp_row, d), 0.0f);
    }
    const float p = LoadF(tp_row, d);
    const float q = LoadF(dp_row, d);
    const float diff = p - q;
    return diff > 0.0f ? diff : 0.0f;
  };
  const int64_t chunk = (V + kRowThreads - 1) / kRowThreads;
  const int64_t begin = static_cast<int64_t>(tid) * chunk;
  const int64_t end = begin + chunk < V ? begin + chunk : V;
  float local = 0.0f;
  for (int64_t d = begin; d < end; ++d) {
    local += value(d);
  }
  float inclusive = BlockInclusiveScan(local, scan);
  float prefix = inclusive - local;
  __syncthreads();
  float total = scan[kRowThreads - 1];
  if (!use_target && total <= 0.0f) {
    use_target = true;
    local = 0.0f;
    for (int64_t d = begin; d < end; ++d) {
      local += value(d);
    }
    inclusive = BlockInclusiveScan(local, scan);
    prefix = inclusive - local;
    __syncthreads();
    total = scan[kRowThreads - 1];
  }
  const float u = fminf(fmaxf(urow[S], 0.0f), 1.0f);
  const float target_u = u * total;
  if (tid == 0) {
    s_choice = -1;
  }
  __syncthreads();
  int chosen = -1;
  if (total > 0.0f) {
    float acc = prefix;
    for (int64_t d = begin; d < end; ++d) {
      acc += value(d);
      if (acc > target_u) {
        chosen = static_cast<int>(d);
        break;
      }
    }
  }
  if (chosen >= 0) {
    s_choice = chosen;
  }
  __syncthreads();
  if (s_choice >= 0) {
    if (tid == 0) {
      out[pos] = s_choice;
      for (int64_t j = static_cast<int64_t>(pos) + 1; j < slots; ++j) {
        out[j] = -1;
      }
    }
    return;
  }
  int last_pos = 0;
  for (int64_t d = begin; d < end; ++d) {
    if (value(d) > 0.0f) {
      last_pos = static_cast<int>(d);
    }
  }
  scan[tid] = static_cast<float>(last_pos);
  __syncthreads();
  if (tid == 0) {
    int best = 0;
    for (int t = 0; t < kRowThreads; ++t) {
      best = max(best, static_cast<int>(scan[t]));
    }
    out[pos] = best;
    for (int64_t j = static_cast<int64_t>(pos) + 1; j < slots; ++j) {
      out[j] = -1;
    }
  }
}

// ---------------------------------------------------------------------------
// CPU implementations
// ---------------------------------------------------------------------------
template <typename T>
void SoftmaxCpu(const T* x, float* out, int64_t rows, int64_t V, bool log_out) {
  for (int64_t r = 0; r < rows; ++r) {
    const T* xr = x + r * V;
    float* yr = out + r * V;
    float mx = -std::numeric_limits<float>::infinity();
    for (int64_t d = 0; d < V; ++d) {
      mx = std::max(mx, static_cast<float>(xr[d]));
    }
    double sum = 0.0;
    for (int64_t d = 0; d < V; ++d) {
      sum += std::exp(static_cast<double>(static_cast<float>(xr[d])) - static_cast<double>(mx));
    }
    const float log_sum = static_cast<float>(std::log(sum));
    for (int64_t d = 0; d < V; ++d) {
      const float shifted = static_cast<float>(xr[d]) - mx;
      yr[d] = log_out ? (shifted - log_sum)
                      : static_cast<float>(std::exp(static_cast<double>(shifted)) / sum);
    }
  }
}

template <typename T>
void ArgmaxCpu(const T* x, int32_t* out, int64_t rows, int64_t V) {
  for (int64_t r = 0; r < rows; ++r) {
    const T* xr = x + r * V;
    float bv = -std::numeric_limits<float>::infinity();
    int bi = 0;
    for (int64_t d = 0; d < V; ++d) {
      const float v = static_cast<float>(xr[d]);
      if (v > bv) {
        bv = v;
        bi = static_cast<int>(d);
      }
    }
    out[r] = bi;
  }
}

template <typename T>
void TopKCpu(const T* x, float* out_val, int32_t* out_idx, int64_t rows, int64_t V, int64_t k) {
  std::vector<std::pair<float, int>> items(static_cast<size_t>(V));
  for (int64_t r = 0; r < rows; ++r) {
    const T* xr = x + r * V;
    for (int64_t d = 0; d < V; ++d) {
      items[static_cast<size_t>(d)] = {static_cast<float>(xr[d]), static_cast<int>(d)};
    }
    auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
      if (a.first != b.first) {
        return a.first > b.first;
      }
      return a.second < b.second;
    };
    if (k < V) {
      std::partial_sort(items.begin(), items.begin() + k, items.end(), cmp);
    } else {
      std::sort(items.begin(), items.end(), cmp);
    }
    for (int64_t i = 0; i < k; ++i) {
      out_val[r * k + i] = items[static_cast<size_t>(i)].first;
      out_idx[r * k + i] = items[static_cast<size_t>(i)].second;
    }
  }
}

template <typename T>
void TopKRenormCpu(const T* probs, T* out, int64_t rows, int64_t V, int64_t k) {
  std::vector<std::pair<float, int>> items(static_cast<size_t>(V));
  std::vector<uint8_t> sel(static_cast<size_t>(V));
  for (int64_t r = 0; r < rows; ++r) {
    const T* pr = probs + r * V;
    T* yr = out + r * V;
    if (k >= V) {
      for (int64_t d = 0; d < V; ++d) {
        yr[d] = pr[d];
      }
      continue;
    }
    for (int64_t d = 0; d < V; ++d) {
      items[static_cast<size_t>(d)] = {static_cast<float>(pr[d]), static_cast<int>(d)};
      sel[static_cast<size_t>(d)] = 0;
    }
    auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
      if (a.first != b.first) {
        return a.first > b.first;
      }
      return a.second < b.second;
    };
    std::partial_sort(items.begin(), items.begin() + k, items.end(), cmp);
    double sum = 0.0;
    for (int64_t i = 0; i < k; ++i) {
      sel[static_cast<size_t>(items[static_cast<size_t>(i)].second)] = 1;
      sum += static_cast<double>(static_cast<float>(pr[items[static_cast<size_t>(i)].second]));
    }
    const float inv = sum > 0.0 ? static_cast<float>(1.0 / sum) : 0.0f;
    for (int64_t d = 0; d < V; ++d) {
      yr[d] = sel[static_cast<size_t>(d)]
                  ? static_cast<T>(static_cast<float>(pr[d]) * inv)
                  : static_cast<T>(0.0f);
    }
  }
}

template <typename T>
void TopPRenormCpu(const T* probs, T* out, int64_t rows, int64_t V, double topp) {
  std::vector<std::pair<float, int>> items(static_cast<size_t>(V));
  std::vector<uint8_t> sel(static_cast<size_t>(V));
  for (int64_t r = 0; r < rows; ++r) {
    const T* pr = probs + r * V;
    T* yr = out + r * V;
    if (topp <= 0.0 || topp >= 1.0) {
      for (int64_t d = 0; d < V; ++d) {
        yr[d] = pr[d];
      }
      continue;
    }
    double total = 0.0;
    for (int64_t d = 0; d < V; ++d) {
      const float p = std::max(static_cast<float>(pr[d]), 0.0f);
      total += static_cast<double>(p);
      items[static_cast<size_t>(d)] = {p, static_cast<int>(d)};
      sel[static_cast<size_t>(d)] = 0;
    }
    if (total <= 0.0) {
      for (int64_t d = 0; d < V; ++d) {
        yr[d] = static_cast<T>(0.0f);
      }
      continue;
    }
    auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
      if (a.first != b.first) {
        return a.first > b.first;
      }
      return a.second < b.second;
    };
    std::sort(items.begin(), items.end(), cmp);
    const double target = topp * total;
    double cum = 0.0;
    double sum_sel = 0.0;
    for (int64_t i = 0; i < V; ++i) {
      const int idx = items[static_cast<size_t>(i)].second;
      sel[static_cast<size_t>(idx)] = 1;
      sum_sel += static_cast<double>(items[static_cast<size_t>(i)].first);
      cum += static_cast<double>(items[static_cast<size_t>(i)].first);
      if (cum >= target) {
        break;
      }
    }
    const float inv = sum_sel > 0.0 ? static_cast<float>(1.0 / sum_sel) : 0.0f;
    for (int64_t d = 0; d < V; ++d) {
      const float p = std::max(static_cast<float>(pr[d]), 0.0f);
      yr[d] = sel[static_cast<size_t>(d)] ? static_cast<T>(p * inv) : static_cast<T>(0.0f);
    }
  }
}

template <typename T>
void MinPRenormCpu(const T* probs, T* out, int64_t rows, int64_t V, double min_p) {
  for (int64_t r = 0; r < rows; ++r) {
    const T* pr = probs + r * V;
    T* yr = out + r * V;
    if (min_p <= 0.0) {
      for (int64_t d = 0; d < V; ++d) {
        yr[d] = pr[d];
      }
      continue;
    }
    float max_p = 0.0f;
    for (int64_t d = 0; d < V; ++d) {
      max_p = std::max(max_p, std::max(static_cast<float>(pr[d]), 0.0f));
    }
    const float threshold = static_cast<float>(min_p) * max_p;
    double sum = 0.0;
    for (int64_t d = 0; d < V; ++d) {
      const float p = std::max(static_cast<float>(pr[d]), 0.0f);
      if (p >= threshold) {
        sum += static_cast<double>(p);
      }
    }
    const float inv = sum > 0.0 ? static_cast<float>(1.0 / sum) : 0.0f;
    for (int64_t d = 0; d < V; ++d) {
      const float p = std::max(static_cast<float>(pr[d]), 0.0f);
      yr[d] = p >= threshold ? static_cast<T>(p * inv) : static_cast<T>(0.0f);
    }
  }
}

template <typename T>
void SamplingFromProbsCpu(const T* probs, const float* uniforms, int32_t* out, int64_t rows,
                          int64_t V) {
  for (int64_t r = 0; r < rows; ++r) {
    const T* pr = probs + r * V;
    double total = 0.0;
    for (int64_t d = 0; d < V; ++d) {
      total += static_cast<double>(static_cast<float>(pr[d]));
    }
    const float u = std::min(std::max(uniforms[r], 0.0f), 1.0f);
    const double target = static_cast<double>(u) * total;
    int chosen = -1;
    if (total > 0.0) {
      double acc = 0.0;
      for (int64_t d = 0; d < V; ++d) {
        acc += static_cast<double>(static_cast<float>(pr[d]));
        if (acc > target) {
          chosen = static_cast<int>(d);
          break;
        }
      }
    }
    if (chosen < 0) {
      chosen = 0;
      for (int64_t d = 0; d < V; ++d) {
        if (static_cast<float>(pr[d]) > 0.0f) {
          chosen = static_cast<int>(d);
        }
      }
    }
    out[r] = chosen;
  }
}

template <typename T>
void SamplingFromLogitsCpu(const T* logits, const float* uniforms, int32_t* out, int64_t rows,
                           int64_t V, double temperature) {
  for (int64_t r = 0; r < rows; ++r) {
    const T* lr = logits + r * V;
    if (temperature <= 0.0) {
      float bv = -std::numeric_limits<float>::infinity();
      int bi = 0;
      for (int64_t d = 0; d < V; ++d) {
        const float v = static_cast<float>(lr[d]);
        if (v > bv) {
          bv = v;
          bi = static_cast<int>(d);
        }
      }
      out[r] = bi;
      continue;
    }
    float mx = -std::numeric_limits<float>::infinity();
    for (int64_t d = 0; d < V; ++d) {
      mx = std::max(mx, static_cast<float>(lr[d]));
    }
    const double inv_t = 1.0 / temperature;
    double total = 0.0;
    for (int64_t d = 0; d < V; ++d) {
      total += std::exp((static_cast<double>(static_cast<float>(lr[d])) - mx) * inv_t);
    }
    const float u = std::min(std::max(uniforms[r], 0.0f), 1.0f);
    const double target = static_cast<double>(u) * total;
    int chosen = -1;
    if (total > 0.0) {
      double acc = 0.0;
      for (int64_t d = 0; d < V; ++d) {
        acc += std::exp((static_cast<double>(static_cast<float>(lr[d])) - mx) * inv_t);
        if (acc > target) {
          chosen = static_cast<int>(d);
          break;
        }
      }
    }
    if (chosen < 0) {
      chosen = 0;
      for (int64_t d = 0; d < V; ++d) {
        if (std::exp((static_cast<double>(static_cast<float>(lr[d])) - mx) * inv_t) > 0.0) {
          chosen = static_cast<int>(d);
        }
      }
    }
    out[r] = chosen;
  }
}

template <typename T>
void RowLogsumexpCpu(const T* x, float* out_max, float* out_logsum, int64_t rows, int64_t V) {
  for (int64_t r = 0; r < rows; ++r) {
    const T* xr = x + r * V;
    bool has_nan = false;
    float mx = -std::numeric_limits<float>::infinity();
    for (int64_t d = 0; d < V; ++d) {
      const float v = static_cast<float>(xr[d]);
      if (std::isnan(v)) {
        has_nan = true;
      } else {
        mx = std::max(mx, v);
      }
    }
    if (has_nan) {
      out_max[r] = std::numeric_limits<float>::quiet_NaN();
      out_logsum[r] = std::numeric_limits<float>::quiet_NaN();
      continue;
    }
    out_max[r] = mx;
    if (std::isinf(mx)) {
      out_logsum[r] = 0.0f;
      continue;
    }
    double sum = 0.0;
    for (int64_t d = 0; d < V; ++d) {
      sum += std::exp(static_cast<double>(static_cast<float>(xr[d])) - static_cast<double>(mx));
    }
    out_logsum[r] = static_cast<float>(std::log(sum));
  }
}

template <typename T>
void ChainSpeculativeSamplingCpu(const T* draft_probs, const void* draft_token_ids, bool ids64,
                                 const T* target_probs, const float* uniforms, int32_t* out_ids,
                                 int32_t* accepted_num, int32_t* emitted_num, int64_t B,
                                 int64_t S, int64_t V) {
  const int64_t slots = S + 1;
  for (int64_t b = 0; b < B; ++b) {
    const T* dp = draft_probs + b * S * V;
    const T* tp = target_probs + b * slots * V;
    const float* urow = uniforms + b * slots;
    int32_t* out = out_ids + b * slots;
    int pos = static_cast<int>(S);
    int indep = 0;
    bool prefix = true;
    for (int64_t i = 0; i < S; ++i) {
      const int64_t id =
          ids64 ? static_cast<const int64_t*>(draft_token_ids)[b * S + i]
                : static_cast<const int32_t*>(draft_token_ids)[b * S + i];
      const bool valid = (id >= 0 && id < V);
      const float u = std::min(std::max(urow[i], 0.0f), 1.0f);
      const float p = valid ? static_cast<float>(dp[i * V + id]) : 0.0f;
      const float q = valid ? static_cast<float>(tp[i * V + id]) : 0.0f;
      const bool accept = valid && (u * p < q);
      if (accept) {
        ++indep;
        if (prefix) {
          out[i] = static_cast<int32_t>(id);
        }
      } else if (prefix) {
        pos = static_cast<int>(i);
        prefix = false;
      }
    }
    if (prefix) {
      pos = static_cast<int>(S);
    }
    accepted_num[b] = indep;
    emitted_num[b] = pos;
    const bool all_accepted = (pos == static_cast<int>(S));
    const T* tp_row = tp + static_cast<int64_t>(pos) * V;
    const T* dp_row = all_accepted ? nullptr : (dp + static_cast<int64_t>(pos) * V);
    bool use_target = all_accepted;
    auto value = [&](int64_t d) -> double {
      const float p = static_cast<float>(tp_row[d]);
      if (use_target) {
        return static_cast<double>(std::max(p, 0.0f));
      }
      const float q = static_cast<float>(dp_row[d]);
      const float diff = p - q;
      return static_cast<double>(diff > 0.0f ? diff : 0.0f);
    };
    double total = 0.0;
    for (int64_t d = 0; d < V; ++d) {
      total += value(d);
    }
    if (!use_target && total <= 0.0) {
      use_target = true;
      total = 0.0;
      for (int64_t d = 0; d < V; ++d) {
        total += value(d);
      }
    }
    const float u = std::min(std::max(urow[S], 0.0f), 1.0f);
    const double target_u = static_cast<double>(u) * total;
    int chosen = -1;
    if (total > 0.0) {
      double acc = 0.0;
      for (int64_t d = 0; d < V; ++d) {
        acc += value(d);
        if (acc > target_u) {
          chosen = static_cast<int>(d);
          break;
        }
      }
    }
    if (chosen < 0) {
      chosen = 0;
      for (int64_t d = 0; d < V; ++d) {
        if (value(d) > 0.0) {
          chosen = static_cast<int>(d);
        }
      }
    }
    out[pos] = chosen;
    for (int64_t j = static_cast<int64_t>(pos) + 1; j < slots; ++j) {
      out[j] = -1;
    }
  }
}

int64_t RowCount(const torch::Tensor& t) {
  return t.numel() / t.size(-1);
}

void CheckLogitsInput(const torch::Tensor& x, const char* op) {
  TORCH_CHECK(x.is_cuda() || x.is_cpu(), op, ": expected a CPU or CUDA tensor, got device ",
              x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kDouble,
              op, ": unsupported dtype ", x.scalar_type());
  TORCH_CHECK(x.is_contiguous(), op, ": input must be contiguous");
  TORCH_CHECK(x.dim() >= 1, op, ": input must have at least 1 dim");
  TORCH_CHECK(x.size(-1) > 0, op, ": last dim must be positive");
}

void CheckUniforms(const torch::Tensor& uniforms, int64_t rows, const torch::Tensor& like,
                   const char* op) {
  TORCH_CHECK(uniforms.is_contiguous(), op, ": uniform_samples must be contiguous");
  TORCH_CHECK(uniforms.scalar_type() == at::kFloat, op, ": uniform_samples must be float32");
  TORCH_CHECK(uniforms.device() == like.device(), op,
              ": uniform_samples must be on the same device as input");
  TORCH_CHECK(uniforms.numel() == rows, op, ": uniform_samples must have ", rows,
              " elements (one per row), got ", uniforms.numel());
}

}  // namespace

torch::Tensor Softmax(const torch::Tensor& x, bool log_softmax) {
  const char* op = log_softmax ? "tinyops.log_softmax" : "tinyops.softmax";
  CheckLogitsInput(x, op);
  const int64_t rows = RowCount(x);
  const int64_t V = x.size(-1);
  auto out = torch::empty(x.sizes(), x.options().dtype(at::kFloat));
  if (rows == 0) {
    return out;
  }
  if (x.is_cpu()) {
    if (log_softmax) {
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                      "log_softmax_cpu", [&] {
                                        SoftmaxCpu<scalar_t>(x.data_ptr<scalar_t>(),
                                                             out.data_ptr<float>(), rows, V, true);
                                      });
    } else {
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "softmax_cpu",
                                      [&] {
                                        SoftmaxCpu<scalar_t>(x.data_ptr<scalar_t>(),
                                                             out.data_ptr<float>(), rows, V, false);
                                      });
    }
  } else {
    c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "softmax_cuda",
                                    [&] {
                                      const scalar_t* xp = x.data_ptr<scalar_t>();
                                      float* yp = out.data_ptr<float>();
                                      if (V >= kSoftmaxSplitMinV) {
                                        const int64_t chunk =
                                            (rows <= 16) ? kSoftmaxChunkSmall : kSoftmaxChunkLarge;
                                        const int64_t chunks = (V + chunk - 1) / chunk;
                                        auto partial_max = torch::empty(
                                            {rows * chunks}, x.options().dtype(at::kFloat));
                                        auto partial_sum = torch::empty(
                                            {rows * chunks}, x.options().dtype(at::kFloat));
                                        const unsigned int blocks =
                                            static_cast<unsigned int>(rows * chunks);
                                        if (chunk == kSoftmaxChunkSmall) {
                                          SoftmaxPartialCachedKernel<
                                              scalar_t, kSoftmaxChunkSmall / kRowThreads>
                                              <<<blocks, kRowThreads, 0, stream>>>(
                                                  xp, partial_max.data_ptr<float>(),
                                                  partial_sum.data_ptr<float>(), rows, V, chunks,
                                                  chunk);
                                        } else if (chunk == kSoftmaxChunkLarge) {
                                          SoftmaxPartialCachedKernel<
                                              scalar_t, kSoftmaxChunkLarge / kRowThreads>
                                              <<<blocks, kRowThreads, 0, stream>>>(
                                                  xp, partial_max.data_ptr<float>(),
                                                  partial_sum.data_ptr<float>(), rows, V, chunks,
                                                  chunk);
                                        } else {
                                          SoftmaxPartialKernel<scalar_t>
                                              <<<blocks, kRowThreads, 0, stream>>>(
                                                  xp, partial_max.data_ptr<float>(),
                                                  partial_sum.data_ptr<float>(), rows, V, chunks,
                                                  chunk);
                                        }
                                        TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
                                        SoftmaxFinalizeKernel<scalar_t>
                                            <<<blocks, kRowThreads, 0, stream>>>(
                                                xp, yp, partial_max.data_ptr<float>(),
                                                partial_sum.data_ptr<float>(), rows, V, chunks,
                                                chunk, log_softmax);
                                        TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
                                      } else {
                                        SoftmaxKernel<scalar_t>
                                            <<<static_cast<unsigned int>(rows), kRowThreads, 0,
                                               stream>>>(xp, yp, rows, V, log_softmax);
                                        TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
                                      }
                                    });
  }
  return out;
}

torch::Tensor LogSoftmax(const torch::Tensor& x) { return Softmax(x, true); }

torch::Tensor Argmax(const torch::Tensor& x) {
  CheckLogitsInput(x, "tinyops.argmax");
  const int64_t rows = RowCount(x);
  const int64_t V = x.size(-1);
  auto out = torch::empty({rows}, x.options().dtype(at::kInt));
  if (rows == 0) {
    return out;
  }
  if (x.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "argmax_cpu", [&] {
      ArgmaxCpu<scalar_t>(x.data_ptr<scalar_t>(), out.data_ptr<int32_t>(), rows, V);
    });
  } else {
    c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "argmax_cuda", [&] {
      ArgmaxKernel<scalar_t><<<static_cast<unsigned int>(rows), kRowThreads, 0, stream>>>(
          x.data_ptr<scalar_t>(), out.data_ptr<int32_t>(), rows, V);
      TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    });
  }
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> TopK(const torch::Tensor& x, int64_t k) {
  CheckLogitsInput(x, "tinyops.top_k");
  const int64_t rows = RowCount(x);
  const int64_t V = x.size(-1);
  TORCH_CHECK(k >= 1 && k <= V, "tinyops.top_k: k must be in [1, vocab_size] = [1, ", V,
              "], got ", k);
  auto out_sizes = x.sizes().vec();
  out_sizes.back() = k;
  auto vals = torch::empty(out_sizes, x.options().dtype(at::kFloat));
  auto idx = torch::empty(out_sizes, x.options().dtype(at::kInt));
  if (rows == 0) {
    return {vals, idx};
  }
  if (x.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "top_k_cpu", [&] {
      TopKCpu<scalar_t>(x.data_ptr<scalar_t>(), vals.data_ptr<float>(), idx.data_ptr<int32_t>(),
                        rows, V, k);
    });
  } else {
    c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t words = (V + 63) / 64;
    const size_t smem = static_cast<size_t>(words) * sizeof(uint64_t);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "top_k_cuda", [&] {
      if (k == 1) {
        TopK1Kernel<scalar_t><<<static_cast<unsigned int>(rows), kRowThreads, 0, stream>>>(
            x.data_ptr<scalar_t>(), vals.data_ptr<float>(), idx.data_ptr<int32_t>(), rows, V);
        TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
      } else if (k <= kTopKRadixCap && rows <= 32) {
        int split = static_cast<int>(128 / rows);
        split = split < 2 ? 2 : (split > 16 ? 16 : split);
        const auto int_opts = x.options().dtype(at::kInt);
        auto partial = torch::empty({rows * split, 256}, int_opts);
        auto state = torch::empty({rows, 3}, int_opts);
        for (int shift = 24; shift >= 0; shift -= 8) {
          TopKPartialHistKernel<scalar_t>
              <<<static_cast<unsigned int>(rows * split), kRowThreads, 0, stream>>>(
                  x.data_ptr<scalar_t>(), partial.data_ptr<int32_t>(), state.data_ptr<int32_t>(),
                  rows, V, split, shift);
          TopKMergeHistKernel<<<static_cast<unsigned int>(rows), kRowThreads, 0, stream>>>(
              partial.data_ptr<int32_t>(), state.data_ptr<int32_t>(), rows, split, shift, k);
          TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
        }
        TopKGatherKernel<scalar_t><<<static_cast<unsigned int>(rows), kRowThreads, 0, stream>>>(
            x.data_ptr<scalar_t>(), vals.data_ptr<float>(), idx.data_ptr<int32_t>(),
            state.data_ptr<int32_t>(), rows, V, k);
        TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
      } else if (k <= kTopKRadixCap) {
        TopKRadixKernel<scalar_t><<<static_cast<unsigned int>(rows), kRowThreads, 0, stream>>>(
            x.data_ptr<scalar_t>(), vals.data_ptr<float>(), idx.data_ptr<int32_t>(), rows, V, k);
        TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
      } else {
        if (smem > 48 * 1024) {
          cudaFuncSetAttribute(TopKKernel<scalar_t>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(smem));
        }
        TopKKernel<scalar_t><<<static_cast<unsigned int>(rows), kRowThreads, smem, stream>>>(
            x.data_ptr<scalar_t>(), vals.data_ptr<float>(), idx.data_ptr<int32_t>(), rows, V, k);
        TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
      }
    });
  }
  return {vals, idx};
}

torch::Tensor TopKRenormProbs(const torch::Tensor& probs, int64_t topk) {
  CheckLogitsInput(probs, "tinyops.top_k_renorm_probs");
  TORCH_CHECK(topk >= 1, "tinyops.top_k_renorm_probs: topk must be >= 1, got ", topk);
  const int64_t rows = RowCount(probs);
  const int64_t V = probs.size(-1);
  auto out = torch::empty_like(probs);
  if (rows == 0) {
    return out;
  }
  if (topk >= V) {
    out.copy_(probs);
    return out;
  }
  if (probs.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, probs.scalar_type(), "top_k_renorm_probs_cpu", [&] {
          TopKRenormCpu<scalar_t>(probs.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), rows, V,
                                  topk);
        });
  } else {
    c10::cuda::CUDAGuard guard(probs.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t words = (V + 63) / 64;
    const size_t smem = static_cast<size_t>(words) * sizeof(uint64_t);
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, probs.scalar_type(), "top_k_renorm_probs_cuda", [&] {
          if (topk <= kTopKRadixCap) {
            if (smem > 48 * 1024) {
              cudaFuncSetAttribute(TopKRenormRadixKernel<scalar_t>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(smem));
            }
            TopKRenormRadixKernel<scalar_t>
                <<<static_cast<unsigned int>(rows), kRowThreads, smem, stream>>>(
                    probs.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), rows, V, topk);
            TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
          } else {
            if (smem > 48 * 1024) {
              cudaFuncSetAttribute(TopKRenormKernel<scalar_t>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(smem));
            }
            TopKRenormKernel<scalar_t>
                <<<static_cast<unsigned int>(rows), kRowThreads, smem, stream>>>(
                    probs.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), rows, V, topk);
            TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
          }
        });
  }
  return out;
}

torch::Tensor TopPRenormProbs(const torch::Tensor& probs, double topp) {
  CheckLogitsInput(probs, "tinyops.top_p_renorm_probs");
  const int64_t rows = RowCount(probs);
  const int64_t V = probs.size(-1);
  auto out = torch::empty_like(probs);
  if (rows == 0) {
    return out;
  }
  if (probs.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, probs.scalar_type(), "top_p_renorm_probs_cpu", [&] {
          TopPRenormCpu<scalar_t>(probs.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), rows, V,
                                  topp);
        });
  } else {
    c10::cuda::CUDAGuard guard(probs.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const bool aligned = IsAligned16(probs.data_ptr()) && IsAligned16(out.data_ptr()) &&
                         (static_cast<size_t>(V) * probs.element_size()) % 16 == 0;
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, probs.scalar_type(), "top_p_renorm_probs_cuda", [&] {
          if (aligned) {
            TopPRenormKernel<scalar_t>
                <<<static_cast<unsigned int>(rows), kRowThreads, 0, stream>>>(
                    probs.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), rows, V, topp);
          } else {
            TopPRenormScalarKernel<scalar_t>
                <<<static_cast<unsigned int>(rows), kRowThreads, 0, stream>>>(
                    probs.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), rows, V, topp);
          }
          TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
        });
  }
  return out;
}

torch::Tensor MinPRenormProb(const torch::Tensor& probs, double min_p) {
  CheckLogitsInput(probs, "tinyops.min_p_renorm_prob");
  TORCH_CHECK(min_p >= 0.0 && min_p <= 1.0,
              "tinyops.min_p_renorm_prob: min_p must be in [0, 1], got ", min_p);
  const int64_t rows = RowCount(probs);
  const int64_t V = probs.size(-1);
  auto out = torch::empty_like(probs);
  if (rows == 0) {
    return out;
  }
  if (probs.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, probs.scalar_type(), "min_p_renorm_prob_cpu", [&] {
          MinPRenormCpu<scalar_t>(probs.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), rows, V,
                                  min_p);
        });
  } else {
    c10::cuda::CUDAGuard guard(probs.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, probs.scalar_type(), "min_p_renorm_prob_cuda", [&] {
          MinPRenormKernel<scalar_t><<<static_cast<unsigned int>(rows), kRowThreads, 0, stream>>>(
              probs.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), rows, V, min_p);
          TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
        });
  }
  return out;
}

torch::Tensor SamplingFromProbs(const torch::Tensor& probs, const torch::Tensor& uniform_samples) {
  CheckLogitsInput(probs, "tinyops.sampling_from_probs");
  const int64_t rows = RowCount(probs);
  const int64_t V = probs.size(-1);
  CheckUniforms(uniform_samples, rows, probs, "tinyops.sampling_from_probs");
  auto out = torch::empty({rows, 1}, probs.options().dtype(at::kInt));
  if (rows == 0) {
    return out;
  }
  if (probs.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, probs.scalar_type(), "sampling_from_probs_cpu", [&] {
          SamplingFromProbsCpu<scalar_t>(probs.data_ptr<scalar_t>(),
                                         uniform_samples.data_ptr<float>(),
                                         out.data_ptr<int32_t>(), rows, V);
        });
  } else {
    c10::cuda::CUDAGuard guard(probs.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, probs.scalar_type(), "sampling_from_probs_cuda", [&] {
          const auto* pp = probs.data_ptr<scalar_t>();
          const auto* up = uniform_samples.data_ptr<float>();
          auto* op = out.data_ptr<int32_t>();
          if (V >= kSoftmaxSplitMinV) {
            const int64_t chunk = (rows <= 16) ? kSoftmaxChunkSmall : kSoftmaxChunkLarge;
            const int64_t chunks = (V + chunk - 1) / chunk;
            auto partial_sum = torch::empty({rows * chunks}, probs.options().dtype(at::kFloat));
            SamplingProbsPartialKernel<scalar_t>
                <<<static_cast<unsigned int>(rows * chunks), kRowThreads, 0, stream>>>(
                    pp, partial_sum.data_ptr<float>(), rows, V, chunks, chunk);
            TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
            SamplingProbsFinalizeKernel<scalar_t>
                <<<static_cast<unsigned int>(rows), kRowThreads, 0, stream>>>(
                    pp, up, partial_sum.data_ptr<float>(), op, rows, V, chunks, chunk);
            TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
          } else {
            SamplingFromProbsKernel<scalar_t>
                <<<static_cast<unsigned int>(rows), kRowThreads, 0, stream>>>(pp, up, op, rows,
                                                                            V);
            TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
          }
        });
  }
  return out;
}

torch::Tensor SamplingFromLogits(const torch::Tensor& logits, const torch::Tensor& uniform_samples,
                                 double temperature) {
  CheckLogitsInput(logits, "tinyops.sampling_from_logits");
  const int64_t rows = RowCount(logits);
  const int64_t V = logits.size(-1);
  CheckUniforms(uniform_samples, rows, logits, "tinyops.sampling_from_logits");
  auto out = torch::empty({rows, 1}, logits.options().dtype(at::kInt));
  if (rows == 0) {
    return out;
  }
  if (logits.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, logits.scalar_type(), "sampling_from_logits_cpu", [&] {
          SamplingFromLogitsCpu<scalar_t>(logits.data_ptr<scalar_t>(),
                                          uniform_samples.data_ptr<float>(),
                                          out.data_ptr<int32_t>(), rows, V, temperature);
        });
  } else {
    c10::cuda::CUDAGuard guard(logits.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, logits.scalar_type(), "sampling_from_logits_cuda", [&] {
          const auto* lp = logits.data_ptr<scalar_t>();
          const auto* up = uniform_samples.data_ptr<float>();
          auto* op = out.data_ptr<int32_t>();
          if (V >= kSoftmaxSplitMinV && temperature > 0.0) {
            const int64_t chunk = (rows <= 16) ? kSoftmaxChunkSmall : kSoftmaxChunkLarge;
            const int64_t chunks = (V + chunk - 1) / chunk;
            auto partial_max = torch::empty({rows * chunks}, logits.options().dtype(at::kFloat));
            auto partial_sum = torch::empty({rows * chunks}, logits.options().dtype(at::kFloat));
            const unsigned int blocks = static_cast<unsigned int>(rows * chunks);
            const float inv_t = static_cast<float>(1.0 / temperature);
            if (chunk == kSoftmaxChunkSmall) {
              SamplingLogitsPartialKernel<scalar_t, kSoftmaxChunkSmall / kRowThreads>
                  <<<blocks, kRowThreads, 0, stream>>>(lp, partial_max.data_ptr<float>(),
                                                       partial_sum.data_ptr<float>(), rows, V,
                                                       chunks, chunk, inv_t);
            } else {
              SamplingLogitsPartialKernel<scalar_t, kSoftmaxChunkLarge / kRowThreads>
                  <<<blocks, kRowThreads, 0, stream>>>(lp, partial_max.data_ptr<float>(),
                                                       partial_sum.data_ptr<float>(), rows, V,
                                                       chunks, chunk, inv_t);
            }
            TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
            SamplingLogitsFinalizeKernel<scalar_t>
                <<<static_cast<unsigned int>(rows), kRowThreads, 0, stream>>>(
                    lp, up, partial_max.data_ptr<float>(), partial_sum.data_ptr<float>(), op,
                    rows, V, chunks, chunk, temperature);
            TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
          } else {
            SamplingFromLogitsKernel<scalar_t>
                <<<static_cast<unsigned int>(rows), kRowThreads, 0, stream>>>(lp, up, op, rows,
                                                                            V, temperature);
            TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
          }
        });
  }
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> RowLogsumexp(const torch::Tensor& x) {
  CheckLogitsInput(x, "tinyops.row_logsumexp");
  const int64_t rows = RowCount(x);
  const int64_t V = x.size(-1);
  auto out_sizes = x.sizes().vec();
  out_sizes.pop_back();
  auto out_max = torch::empty(out_sizes, x.options().dtype(at::kFloat));
  auto out_logsum = torch::empty(out_sizes, x.options().dtype(at::kFloat));
  if (rows == 0) {
    return {out_max, out_logsum};
  }
  if (x.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "row_logsumexp_cpu", [&] {
          RowLogsumexpCpu<scalar_t>(x.data_ptr<scalar_t>(), out_max.data_ptr<float>(),
                                    out_logsum.data_ptr<float>(), rows, V);
        });
  } else {
    c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "row_logsumexp_cuda", [&] {
          RowLogsumexpKernel<scalar_t, sizeof(scalar_t) == 2>
              <<<static_cast<unsigned int>(rows), kRowThreads, 0, stream>>>(
              x.data_ptr<scalar_t>(), out_max.data_ptr<float>(), out_logsum.data_ptr<float>(), rows,
              V);
          TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
        });
  }
  return {out_max, out_logsum};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ChainSpeculativeSampling(
    const torch::Tensor& draft_probs, const torch::Tensor& draft_token_ids,
    const torch::Tensor& target_probs, const torch::Tensor& uniform_samples) {
  const char* op = "tinyops.chain_speculative_sampling";
  CheckLogitsInput(draft_probs, op);
  CheckLogitsInput(target_probs, op);
  TORCH_CHECK(draft_probs.dim() == 3, op, ": draft_probs must be 3-D (B, S, V), got dim ",
              draft_probs.dim());
  TORCH_CHECK(target_probs.dim() == 3, op, ": target_probs must be 3-D (B, S+1, V), got dim ",
              target_probs.dim());
  TORCH_CHECK(draft_probs.scalar_type() == target_probs.scalar_type(), op,
              ": draft_probs and target_probs must have the same dtype");
  TORCH_CHECK(draft_probs.device() == target_probs.device(), op,
              ": draft_probs and target_probs must be on the same device");
  const int64_t B = draft_probs.size(0);
  const int64_t S = draft_probs.size(1);
  const int64_t V = draft_probs.size(2);
  TORCH_CHECK(target_probs.size(0) == B && target_probs.size(1) == S + 1 &&
                  target_probs.size(2) == V,
              op, ": target_probs must have shape (", B, ", ", S + 1, ", ", V, "), got ",
              target_probs.sizes());
  TORCH_CHECK(draft_token_ids.device() == draft_probs.device(), op,
              ": draft_token_ids must be on the same device as draft_probs");
  TORCH_CHECK(draft_token_ids.is_contiguous(), op, ": draft_token_ids must be contiguous");
  TORCH_CHECK(draft_token_ids.scalar_type() == at::kInt || draft_token_ids.scalar_type() == at::kLong,
              op, ": draft_token_ids must be int32 or int64, got ", draft_token_ids.scalar_type());
  TORCH_CHECK(draft_token_ids.dim() == 2 && draft_token_ids.size(0) == B &&
                  draft_token_ids.size(1) == S,
              op, ": draft_token_ids must have shape (", B, ", ", S, "), got ",
              draft_token_ids.sizes());
  TORCH_CHECK(uniform_samples.is_contiguous(), op, ": uniform_samples must be contiguous");
  TORCH_CHECK(uniform_samples.scalar_type() == at::kFloat, op,
              ": uniform_samples must be float32");
  TORCH_CHECK(uniform_samples.device() == draft_probs.device(), op,
              ": uniform_samples must be on the same device as draft_probs");
  TORCH_CHECK(uniform_samples.numel() == B * (S + 1), op, ": uniform_samples must have ",
              B * (S + 1), " elements (B * (S + 1)), got ", uniform_samples.numel());
  auto out_ids = torch::empty({B, S + 1}, draft_probs.options().dtype(at::kInt));
  auto accepted_num = torch::empty({B}, draft_probs.options().dtype(at::kInt));
  auto emitted_num = torch::empty({B}, draft_probs.options().dtype(at::kInt));
  if (B == 0) {
    return {out_ids, accepted_num, emitted_num};
  }
  const bool ids64 = draft_token_ids.scalar_type() == at::kLong;
  if (draft_probs.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, draft_probs.scalar_type(), "chain_speculative_sampling_cpu",
        [&] {
          ChainSpeculativeSamplingCpu<scalar_t>(
              draft_probs.data_ptr<scalar_t>(), draft_token_ids.data_ptr(), ids64,
              target_probs.data_ptr<scalar_t>(), uniform_samples.data_ptr<float>(),
              out_ids.data_ptr<int32_t>(), accepted_num.data_ptr<int32_t>(),
              emitted_num.data_ptr<int32_t>(), B, S, V);
        });
  } else {
    c10::cuda::CUDAGuard guard(draft_probs.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, draft_probs.scalar_type(), "chain_speculative_sampling_cuda",
        [&] {
          ChainSpeculativeSamplingKernel<scalar_t>
              <<<static_cast<unsigned int>(B), kRowThreads, 0, stream>>>(
                  draft_probs.data_ptr<scalar_t>(), draft_token_ids.data_ptr(), ids64,
                  target_probs.data_ptr<scalar_t>(), uniform_samples.data_ptr<float>(),
                  out_ids.data_ptr<int32_t>(), accepted_num.data_ptr<int32_t>(),
                  emitted_num.data_ptr<int32_t>(), B, S, V);
          TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
        });
  }
  return {out_ids, accepted_num, emitted_num};
}

}  // namespace tinyops
