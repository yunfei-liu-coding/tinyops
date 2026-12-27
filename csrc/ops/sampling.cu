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
  return warp_sums[0];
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
  return warp_maxs[0];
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

__device__ __forceinline__ uint32_t NonNegFloatBits(float v) {
  return __float_as_uint(v <= 0.0f ? 0.0f : v);
}

__device__ __forceinline__ float UintAsNonNegFloat(uint32_t b) {
  return __uint_as_float(b);
}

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
  for (int64_t d = threadIdx.x; d < V; d += blockDim.x) {
    const float v = LoadF(xr, d);
    if (BetterPair(v, static_cast<int>(d), bv, bi)) {
      bv = v;
      bi = static_cast<int>(d);
    }
  }
  BlockArgMax(bv, bi, warp_v, warp_i);
  if (threadIdx.x == 0) {
    out[row] = bi == std::numeric_limits<int>::max() ? 0 : bi;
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
__global__ void TopPRenormKernel(const T* __restrict__ probs, T* __restrict__ out, int64_t rows,
                                 int64_t V, double topp) {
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
  const int tid = static_cast<int>(threadIdx.x);
  if (min_p <= 0.0) {
    for (int64_t d = tid; d < V; d += blockDim.x) {
      yr[d] = pr[d];
    }
    return;
  }
  float max_p = 0.0f;
  for (int64_t d = tid; d < V; d += blockDim.x) {
    max_p = fmaxf(max_p, fmaxf(LoadF(pr, d), 0.0f));
  }
  max_p = BlockMax(max_p, warp_s);
  const float threshold = static_cast<float>(min_p) * max_p;
  float sum = 0.0f;
  for (int64_t d = tid; d < V; d += blockDim.x) {
    const float p = fmaxf(LoadF(pr, d), 0.0f);
    if (p >= threshold) {
      sum += p;
    }
  }
  sum = BlockSum(sum, warp_s);
  const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
  for (int64_t d = tid; d < V; d += blockDim.x) {
    const float p = fmaxf(LoadF(pr, d), 0.0f);
    yr[d] = (p >= threshold) ? static_cast<T>(p * inv) : static_cast<T>(0.0f);
  }
}

// ---------------------------------------------------------------------------
// sampling_from_probs / sampling_from_logits
// ---------------------------------------------------------------------------
template <typename T>
__global__ void SamplingFromProbsKernel(const T* __restrict__ probs,
                                        const float* __restrict__ uniforms,
                                        int32_t* __restrict__ out, int64_t rows, int64_t V) {
  __shared__ float scan[kRowThreads];
  __shared__ int shared_choice;
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const T* pr = probs + row * V;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    shared_choice = -1;
  }
  const int64_t chunk = (V + kRowThreads - 1) / kRowThreads;
  const int64_t begin = static_cast<int64_t>(tid) * chunk;
  const int64_t end = begin + chunk < V ? begin + chunk : V;
  float local = 0.0f;
  for (int64_t d = begin; d < end; ++d) {
    local += LoadF(pr, d);
  }
  const float inclusive = BlockInclusiveScan(local, scan);
  const float prefix = inclusive - local;
  __syncthreads();
  const float total = scan[kRowThreads - 1];
  float u = uniforms[row];
  u = fminf(fmaxf(u, 0.0f), 1.0f);
  const float target = u * total;
  int chosen = -1;
  if (total > 0.0f) {
    float acc = prefix;
    for (int64_t d = begin; d < end; ++d) {
      acc += LoadF(pr, d);
      if (acc > target) {
        chosen = static_cast<int>(d);
        break;
      }
    }
  }
  if (chosen >= 0) {
    shared_choice = chosen;
  }
  __syncthreads();
  if (shared_choice >= 0) {
    if (tid == 0) {
      out[row] = shared_choice;
    }
    return;
  }
  // Fallback: target at/above total, or all-zero row -> last positive index.
  int last_pos = 0;
  for (int64_t d = begin; d < end; ++d) {
    if (LoadF(pr, d) > 0.0f) {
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
    out[row] = best;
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
  __shared__ float scan[kRowThreads];
  __shared__ int shared_choice;
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const T* lr = logits + row * V;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    shared_choice = -1;
  }
  if (temperature <= 0.0) {
    float bv = -std::numeric_limits<float>::infinity();
    int bi = std::numeric_limits<int>::max();
    for (int64_t d = tid; d < V; d += blockDim.x) {
      const float v = LoadF(lr, d);
      if (BetterPair(v, static_cast<int>(d), bv, bi)) {
        bv = v;
        bi = static_cast<int>(d);
      }
    }
    BlockArgMax(bv, bi, warp_v, warp_i);
    if (tid == 0) {
      out[row] = bi == std::numeric_limits<int>::max() ? 0 : bi;
    }
    return;
  }
  const float inv_t = static_cast<float>(1.0 / temperature);
  float mx = -std::numeric_limits<float>::infinity();
  for (int64_t d = tid; d < V; d += blockDim.x) {
    mx = fmaxf(mx, LoadF(lr, d));
  }
  mx = BlockMax(mx, warp_s);
  const int64_t chunk = (V + kRowThreads - 1) / kRowThreads;
  const int64_t begin = static_cast<int64_t>(tid) * chunk;
  const int64_t end = begin + chunk < V ? begin + chunk : V;
  float local = 0.0f;
  for (int64_t d = begin; d < end; ++d) {
    local += expf((LoadF(lr, d) - mx) * inv_t);
  }
  const float inclusive = BlockInclusiveScan(local, scan);
  const float prefix = inclusive - local;
  __syncthreads();
  const float total = scan[kRowThreads - 1];
  float u = uniforms[row];
  u = fminf(fmaxf(u, 0.0f), 1.0f);
  const float target = u * total;
  int chosen = -1;
  if (total > 0.0f) {
    float acc = prefix;
    for (int64_t d = begin; d < end; ++d) {
      acc += expf((LoadF(lr, d) - mx) * inv_t);
      if (acc > target) {
        chosen = static_cast<int>(d);
        break;
      }
    }
  }
  if (chosen >= 0) {
    shared_choice = chosen;
  }
  __syncthreads();
  if (shared_choice >= 0) {
    if (tid == 0) {
      out[row] = shared_choice;
    }
    return;
  }
  int last_pos = 0;
  for (int64_t d = begin; d < end; ++d) {
    if (expf((LoadF(lr, d) - mx) * inv_t) > 0.0f) {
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
    out[row] = best;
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
    if (log_softmax) {
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                      "log_softmax_cuda", [&] {
                                        SoftmaxKernel<scalar_t>
                                            <<<static_cast<unsigned int>(rows), kRowThreads, 0,
                                               stream>>>(x.data_ptr<scalar_t>(),
                                                         out.data_ptr<float>(), rows, V, true);
                                        TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
                                      });
    } else {
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "softmax_cuda",
                                      [&] {
                                        SoftmaxKernel<scalar_t>
                                            <<<static_cast<unsigned int>(rows), kRowThreads, 0,
                                               stream>>>(x.data_ptr<scalar_t>(),
                                                         out.data_ptr<float>(), rows, V, false);
                                        TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
                                      });
    }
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
      if (smem > 48 * 1024) {
        cudaFuncSetAttribute(TopKKernel<scalar_t>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem));
      }
      TopKKernel<scalar_t><<<static_cast<unsigned int>(rows), kRowThreads, smem, stream>>>(
          x.data_ptr<scalar_t>(), vals.data_ptr<float>(), idx.data_ptr<int32_t>(), rows, V, k);
      TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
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
          if (smem > 48 * 1024) {
            cudaFuncSetAttribute(TopKRenormKernel<scalar_t>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem));
          }
          TopKRenormKernel<scalar_t><<<static_cast<unsigned int>(rows), kRowThreads, smem, stream>>>(
              probs.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), rows, V, topk);
          TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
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
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, probs.scalar_type(), "top_p_renorm_probs_cuda", [&] {
          TopPRenormKernel<scalar_t><<<static_cast<unsigned int>(rows), kRowThreads, 0, stream>>>(
              probs.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), rows, V, topp);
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
          SamplingFromProbsKernel<scalar_t>
              <<<static_cast<unsigned int>(rows), kRowThreads, 0, stream>>>(
                  probs.data_ptr<scalar_t>(), uniform_samples.data_ptr<float>(),
                  out.data_ptr<int32_t>(), rows, V);
          TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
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
          SamplingFromLogitsKernel<scalar_t>
              <<<static_cast<unsigned int>(rows), kRowThreads, 0, stream>>>(
                  logits.data_ptr<scalar_t>(), uniform_samples.data_ptr<float>(),
                  out.data_ptr<int32_t>(), rows, V, temperature);
          TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
        });
  }
  return out;
}

}  // namespace tinyops
