/*!
 * \file tinyops/ops/fused_experts.cu
 * \brief Fused MoE experts forward: token gather + gate_up GEMM + silu_and_mul
 * + down GEMM + top-k weighted unpermute-sum.
 *
 * Equivalent to the composed pipeline
 *   sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, E, block_m)
 *   xp   = moe_permute(hidden, sorted_ids, topk)
 *   gu   = grouped_gemm(xp, w13, expert_ids, block_m)
 *   act  = silu_and_mul(gu[:, :I], gu[:, I:])
 *   down = grouped_gemm(act, w2, expert_ids, block_m)
 *   out  = moe_sum_reduce(down, topk_weights, sorted_ids, topk, T)
 * with the same rounding boundaries (gate_up rounded to T, silu_and_mul
 * rounded to T, down rounded to T, fp32 weighted accumulation and one final
 * rounding). CUDA fuses the token gather into the gate_up kernel (reading
 * hidden[sorted_ids[r] // topk] directly) and the weighted scatter into the
 * down kernel epilogue (fp32 atomicAdd into a zeroed accumulator, followed by
 * one cast kernel). Tiled SIMT kernels with fp32 accumulation handle
 * block_m in {8, 16, 32, 64}; other block sizes use a per-row fallback.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <cuda_runtime.h>

#include "tinyops/activation.h"
#include "tinyops/awq.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

__host__ __device__ __forceinline__ int64_t ReadIndex(const void* ptr, int64_t i, bool is64) {
  return is64 ? reinterpret_cast<const int64_t*>(ptr)[i]
              : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

// ---------------------------------------------------------------------------
// CUDA: tiled gate_up + silu_and_mul (gather fused into the A-tile load)
// ---------------------------------------------------------------------------
template <typename T, int BM>
__global__ void FusedExpertsGateUpTiledKernel(
    const T* __restrict__ hidden, const T* __restrict__ w13,
    const void* __restrict__ sorted_ids, bool ids64, const void* __restrict__ expert_ids,
    bool eids64, const void* __restrict__ num_rows_ptr, bool nr64, T* __restrict__ act,
    int64_t num_tokens, int64_t K, int64_t I, int64_t E, int64_t topk, int64_t P) {
  constexpr int kBK = 32;
  constexpr int kBN = 64;
  constexpr int kTM = 4;
  constexpr int kTN = 4;
  constexpr int kThreads = BM * 4;
  constexpr int kPad = kBK + 1;

  __shared__ float sx[BM][kPad];
  __shared__ float swg[kBN][kPad];
  __shared__ float swu[kBN][kPad];
  __shared__ int64_t s_token[BM];

  const int tid = static_cast<int>(threadIdx.x);
  const int64_t block = static_cast<int64_t>(blockIdx.y);
  const int64_t r_base = block * BM;
  const int64_t n_base = static_cast<int64_t>(blockIdx.x) * kBN;
  const int64_t e = ReadIndex(expert_ids, block, eids64);
  const int64_t nr = (num_rows_ptr != nullptr) ? ReadIndex(num_rows_ptr, 0, nr64) : P;
  const int64_t limit = nr < P ? nr : P;

  if (e < 0 || e >= E || r_base >= limit) {
    for (int64_t idx = tid; idx < BM * kBN; idx += kThreads) {
      const int r = static_cast<int>(idx / kBN);
      const int c = static_cast<int>(idx % kBN);
      const int64_t gr = r_base + r;
      const int64_t gn = n_base + c;
      if (gr < P && gn < I) {
        act[gr * I + gn] = static_cast<T>(0);
      }
    }
    return;
  }

  for (int r = tid; r < BM; r += kThreads) {
    int64_t tok = -1;
    const int64_t gr = r_base + r;
    if (gr < limit) {
      const int64_t id = ReadIndex(sorted_ids, gr, ids64);
      if (id >= 0 && id < num_tokens * topk) {
        tok = id / topk;
      }
    }
    s_token[r] = tok;
  }
  __syncthreads();

  const int row_group = tid / (kBN / kTN);
  const int col_group = tid % (kBN / kTN);
  const int r0 = row_group * kTM;
  const int c0 = col_group * kTN;
  const T* w13_e = w13 + e * (2 * I) * K;

  float acc_g[kTM][kTN];
  float acc_u[kTM][kTN];
#pragma unroll
  for (int i = 0; i < kTM; ++i) {
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      acc_g[i][j] = 0.0f;
      acc_u[i][j] = 0.0f;
    }
  }

  for (int64_t k0 = 0; k0 < K; k0 += kBK) {
    for (int idx = tid; idx < BM * kBK; idx += kThreads) {
      const int r = idx / kBK;
      const int kk = idx % kBK;
      const int64_t tok = s_token[r];
      const int64_t gk = k0 + kk;
      float v = 0.0f;
      if (tok >= 0 && gk < K) {
        v = static_cast<float>(hidden[tok * K + gk]);
      }
      sx[r][kk] = v;
    }
    for (int idx = tid; idx < kBN * kBK; idx += kThreads) {
      const int c = idx / kBK;
      const int kk = idx % kBK;
      const int64_t gn = n_base + c;
      const int64_t gk = k0 + kk;
      float vg = 0.0f;
      float vu = 0.0f;
      if (gn < I && gk < K) {
        vg = static_cast<float>(w13_e[gn * K + gk]);
        vu = static_cast<float>(w13_e[(I + gn) * K + gk]);
      }
      swg[c][kk] = vg;
      swu[c][kk] = vu;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kBK; ++kk) {
      float xv[kTM];
      float wg[kTN];
      float wu[kTN];
#pragma unroll
      for (int i = 0; i < kTM; ++i) {
        xv[i] = sx[r0 + i][kk];
      }
#pragma unroll
      for (int j = 0; j < kTN; ++j) {
        wg[j] = swg[c0 + j][kk];
        wu[j] = swu[c0 + j][kk];
      }
#pragma unroll
      for (int i = 0; i < kTM; ++i) {
#pragma unroll
        for (int j = 0; j < kTN; ++j) {
          acc_g[i][j] += xv[i] * wg[j];
          acc_u[i][j] += xv[i] * wu[j];
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kTM; ++i) {
    const int64_t gr = r_base + r0 + i;
    if (gr >= P) {
      continue;
    }
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      const int64_t gn = n_base + c0 + j;
      if (gn >= I) {
        continue;
      }
      T val = static_cast<T>(0);
      if (gr < limit) {
        const float g = RoundToDtype<T>(acc_g[i][j]);
        const float u = RoundToDtype<T>(acc_u[i][j]);
        const float activated = RoundToDtype<T>(SiluFloat(g));
        val = static_cast<T>(activated * u);
      }
      act[gr * I + gn] = val;
    }
  }
}

template <typename T>
__global__ void FusedExpertsGateUpNaiveKernel(
    const T* __restrict__ hidden, const T* __restrict__ w13,
    const void* __restrict__ sorted_ids, bool ids64, const void* __restrict__ expert_ids,
    bool eids64, const void* __restrict__ num_rows_ptr, bool nr64, T* __restrict__ act,
    int64_t num_tokens, int64_t K, int64_t I, int64_t E, int64_t topk, int64_t P,
    int64_t block_m) {
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t n = static_cast<int64_t>(blockIdx.y) * blockDim.x + tid;
  const int64_t nr = (num_rows_ptr != nullptr) ? ReadIndex(num_rows_ptr, 0, nr64) : P;
  const int64_t limit = nr < P ? nr : P;
  for (int64_t p = blockIdx.x; p < P; p += gridDim.x) {
    if (n >= I) {
      continue;
    }
    const int64_t e = ReadIndex(expert_ids, p / block_m, eids64);
    T val = static_cast<T>(0);
    if (e >= 0 && e < E && p < limit) {
      const int64_t id = ReadIndex(sorted_ids, p, ids64);
      if (id >= 0 && id < num_tokens * topk) {
        const int64_t tok = id / topk;
        const T* xr = hidden + tok * K;
        const T* wg = w13 + (e * 2 * I + n) * K;
        const T* wu = w13 + (e * 2 * I + I + n) * K;
        float ag = 0.0f;
        float au = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
          const float xv = static_cast<float>(xr[k]);
          ag += xv * static_cast<float>(wg[k]);
          au += xv * static_cast<float>(wu[k]);
        }
        const float g = RoundToDtype<T>(ag);
        const float u = RoundToDtype<T>(au);
        const float activated = RoundToDtype<T>(SiluFloat(g));
        val = static_cast<T>(activated * u);
      }
    }
    act[p * I + n] = val;
  }
}

// ---------------------------------------------------------------------------
// CUDA: tiled down GEMM + weighted scatter-add epilogue
// ---------------------------------------------------------------------------
template <typename T, int BM>
__global__ void FusedExpertsDownTiledKernel(
    const T* __restrict__ act, const T* __restrict__ w2, const void* __restrict__ sorted_ids,
    bool ids64, const void* __restrict__ expert_ids, bool eids64,
    const void* __restrict__ num_rows_ptr, bool nr64, const float* __restrict__ topk_weights,
    float* __restrict__ acc_out, int64_t num_tokens, int64_t H, int64_t I, int64_t E, int64_t topk,
    int64_t P) {
  constexpr int kBK = 32;
  constexpr int kBN = 64;
  constexpr int kTM = 4;
  constexpr int kTN = 4;
  constexpr int kThreads = BM * 4;
  constexpr int kPad = kBK + 1;

  __shared__ float sx[BM][kPad];
  __shared__ float sw[kBN][kPad];

  const int tid = static_cast<int>(threadIdx.x);
  const int64_t block = static_cast<int64_t>(blockIdx.y);
  const int64_t r_base = block * BM;
  const int64_t n_base = static_cast<int64_t>(blockIdx.x) * kBN;
  const int64_t e = ReadIndex(expert_ids, block, eids64);
  const int64_t nr = (num_rows_ptr != nullptr) ? ReadIndex(num_rows_ptr, 0, nr64) : P;
  const int64_t limit = nr < P ? nr : P;
  if (e < 0 || e >= E || r_base >= limit) {
    return;
  }

  const int row_group = tid / (kBN / kTN);
  const int col_group = tid % (kBN / kTN);
  const int r0 = row_group * kTM;
  const int c0 = col_group * kTN;
  const T* w2_e = w2 + e * H * I;

  float acc[kTM][kTN];
#pragma unroll
  for (int i = 0; i < kTM; ++i) {
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      acc[i][j] = 0.0f;
    }
  }

  for (int64_t k0 = 0; k0 < I; k0 += kBK) {
    for (int idx = tid; idx < BM * kBK; idx += kThreads) {
      const int r = idx / kBK;
      const int kk = idx % kBK;
      const int64_t gr = r_base + r;
      const int64_t gk = k0 + kk;
      float v = 0.0f;
      if (gr < limit && gk < I) {
        v = static_cast<float>(act[gr * I + gk]);
      }
      sx[r][kk] = v;
    }
    for (int idx = tid; idx < kBN * kBK; idx += kThreads) {
      const int c = idx / kBK;
      const int kk = idx % kBK;
      const int64_t gn = n_base + c;
      const int64_t gk = k0 + kk;
      float v = 0.0f;
      if (gn < H && gk < I) {
        v = static_cast<float>(w2_e[gn * I + gk]);
      }
      sw[c][kk] = v;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kBK; ++kk) {
      float xv[kTM];
      float wv[kTN];
#pragma unroll
      for (int i = 0; i < kTM; ++i) {
        xv[i] = sx[r0 + i][kk];
      }
#pragma unroll
      for (int j = 0; j < kTN; ++j) {
        wv[j] = sw[c0 + j][kk];
      }
#pragma unroll
      for (int i = 0; i < kTM; ++i) {
#pragma unroll
        for (int j = 0; j < kTN; ++j) {
          acc[i][j] += xv[i] * wv[j];
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kTM; ++i) {
    const int64_t gr = r_base + r0 + i;
    if (gr >= limit) {
      continue;
    }
    const int64_t id = ReadIndex(sorted_ids, gr, ids64);
    if (id < 0 || id >= num_tokens * topk) {
      continue;
    }
    const int64_t token = id / topk;
    const float w = topk_weights[id];
    float* out_row = acc_out + token * H;
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      const int64_t gn = n_base + c0 + j;
      if (gn >= H) {
        continue;
      }
      const float d = RoundToDtype<T>(acc[i][j]);
      atomicAdd(&out_row[gn], w * d);
    }
  }
}

template <typename T>
__global__ void FusedExpertsDownNaiveKernel(
    const T* __restrict__ act, const T* __restrict__ w2, const void* __restrict__ sorted_ids,
    bool ids64, const void* __restrict__ expert_ids, bool eids64,
    const void* __restrict__ num_rows_ptr, bool nr64, const float* __restrict__ topk_weights,
    float* __restrict__ acc_out, int64_t num_tokens, int64_t H, int64_t I, int64_t E, int64_t topk,
    int64_t P, int64_t block_m) {
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t n = static_cast<int64_t>(blockIdx.y) * blockDim.x + tid;
  if (n >= H) {
    return;
  }
  const int64_t nr = (num_rows_ptr != nullptr) ? ReadIndex(num_rows_ptr, 0, nr64) : P;
  const int64_t limit = nr < P ? nr : P;
  for (int64_t p = blockIdx.x; p < P; p += gridDim.x) {
    if (p >= limit) {
      continue;
    }
    const int64_t e = ReadIndex(expert_ids, p / block_m, eids64);
    if (e < 0 || e >= E) {
      continue;
    }
    const int64_t id = ReadIndex(sorted_ids, p, ids64);
    if (id < 0 || id >= num_tokens * topk) {
      continue;
    }
    const int64_t token = id / topk;
    const float w = topk_weights[id];
    const T* ar = act + p * I;
    const T* wd = w2 + (e * H + n) * I;
    float dot = 0.0f;
    for (int64_t k = 0; k < I; ++k) {
      dot += static_cast<float>(ar[k]) * static_cast<float>(wd[k]);
    }
    const float d = RoundToDtype<T>(dot);
    atomicAdd(&acc_out[token * H + n], w * d);
  }
}

// ---------------------------------------------------------------------------
// CUDA: Tensor Core variants (float16 / bfloat16, block_m in {16, 32, 64})
// ---------------------------------------------------------------------------
template <typename T, int BM>
__global__ void FusedExpertsGateUpTcKernel(
    const T* __restrict__ hidden, const T* __restrict__ w13,
    const void* __restrict__ sorted_ids, bool ids64, const void* __restrict__ expert_ids,
    bool eids64, const void* __restrict__ num_rows_ptr, bool nr64, T* __restrict__ act,
    int64_t num_tokens, int64_t K, int64_t I, int64_t E, int64_t topk, int64_t P) {
  constexpr int kBN = 64;
  constexpr int kBK = 32;
  constexpr int kWords = kBK / 2;
  constexpr int kStride = 20;
  constexpr int kThreads = 128;
  constexpr int kWarpsM = BM / 16;
  constexpr int kWarpsN = 4 / kWarpsM;
  constexpr int kNTiles = kBN / kWarpsN / 8;
  constexpr int kAIter = (BM * kWords) / kThreads;
  constexpr int kBIter = (kBN * kWords) / kThreads;

  __shared__ __align__(16) uint32_t sA[BM * kStride];
  __shared__ __align__(16) uint32_t sBg[kBN * kStride];
  __shared__ __align__(16) uint32_t sBu[kBN * kStride];
  __shared__ int64_t s_token[BM];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  const int64_t block = static_cast<int64_t>(blockIdx.y);
  const int64_t r_base = block * BM;
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBN;
  const int64_t e = ReadIndex(expert_ids, block, eids64);
  const int64_t nr = num_rows_ptr != nullptr ? ReadIndex(num_rows_ptr, 0, nr64) : P;
  const int64_t limit = nr < P ? nr : P;

  if (e < 0 || e >= E || r_base >= limit) {
    const int64_t rows = (P - r_base < BM) ? (P - r_base) : BM;
    const int64_t cols = (I - n0 < kBN) ? (I - n0) : kBN;
    if (rows > 0 && cols > 0) {
      for (int64_t idx = tid; idx < rows * cols; idx += kThreads) {
        act[(r_base + idx / cols) * I + n0 + (idx % cols)] = static_cast<T>(0);
      }
    }
    return;
  }

  if (tid < BM) {
    const int64_t gr = r_base + tid;
    int64_t tok = -1;
    if (gr < limit) {
      const int64_t id = ReadIndex(sorted_ids, gr, ids64);
      if (id >= 0 && id < num_tokens * topk) {
        tok = id / topk;
      }
    }
    s_token[tid] = tok;
  }
  __syncthreads();

  const T* w13_e = w13 + e * (2 * I) * K;
  const bool k_even = (K & 1) == 0;
  const int row_a = warp_m * 16 + (lane & 15);
  const int col_a = (lane >> 4) * 4;
  const int row_b = warp_n * kNTiles * 8 + (lane & 7);
  const int col_b = (lane & 8) ? 4 : 0;

  float acc_g[kNTiles][4];
  float acc_u[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc_g[nt][i] = 0.0f;
      acc_u[nt][i] = 0.0f;
    }
  }

  for (int64_t k0 = 0; k0 < K; k0 += kBK) {
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx / kWords;
      const int cw = idx % kWords;
      const int64_t tok = s_token[r];
      const int64_t gk = k0 + cw * 2;
      uint32_t word = 0u;
      if (tok >= 0 && gk < K) {
        if (k_even) {
          word = *reinterpret_cast<const uint32_t*>(hidden + tok * K + gk);
        } else {
          word = LoadPairU16<T>(hidden + tok * K + gk, K - gk);
        }
      }
      sA[r * kStride + cw] = word;
    }
#pragma unroll
    for (int it = 0; it < kBIter; ++it) {
      const int idx = tid + it * kThreads;
      const int c = idx / kWords;
      const int cw = idx % kWords;
      const int64_t gn = n0 + c;
      const int64_t gk = k0 + cw * 2;
      uint32_t wg = 0u;
      uint32_t wu = 0u;
      if (gn < I && gk < K) {
        if (k_even) {
          wg = *reinterpret_cast<const uint32_t*>(w13_e + gn * K + gk);
          wu = *reinterpret_cast<const uint32_t*>(w13_e + (I + gn) * K + gk);
        } else {
          wg = LoadPairU16<T>(w13_e + gn * K + gk, K - gk);
          wu = LoadPairU16<T>(w13_e + (I + gn) * K + gk, K - gk);
        }
      }
      sBg[c * kStride + cw] = wg;
      sBu[c * kStride + cw] = wu;
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      LdMatrixX4(a, &sA[row_a * kStride + ks * 8 + col_a]);
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        uint32_t bg[2];
        uint32_t bu[2];
        const int b_row = row_b + nt * 8;
        LdMatrixX2(bg, &sBg[b_row * kStride + ks * 8 + col_b]);
        LdMatrixX2(bu, &sBu[b_row * kStride + ks * 8 + col_b]);
        MmaF16<T>::Run(acc_g[nt], a, bg);
        MmaF16<T>::Run(acc_u[nt], a, bu);
      }
    }
    __syncthreads();
  }

  const int64_t row_base = r_base + warp_m * 16;
  const int64_t col_base = n0 + warp_n * kNTiles * 8;
  const int64_t r0 = row_base + group_id;
  const int64_t r1 = r0 + 8;

  auto emit = [&](int64_t gr, int64_t col, float gacc, float uacc) {
    if (gr >= P || col >= I) {
      return;
    }
    T val = static_cast<T>(0);
    if (gr < limit) {
      const float g = RoundToDtype<T>(gacc);
      const float u = RoundToDtype<T>(uacc);
      const float activated = RoundToDtype<T>(SiluFloat(g));
      val = static_cast<T>(activated * u);
    }
    act[gr * I + col] = val;
  };

#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int64_t col = col_base + nt * 8 + tid_in_group * 2;
    emit(r0, col, acc_g[nt][0], acc_u[nt][0]);
    emit(r0, col + 1, acc_g[nt][1], acc_u[nt][1]);
    emit(r1, col, acc_g[nt][2], acc_u[nt][2]);
    emit(r1, col + 1, acc_g[nt][3], acc_u[nt][3]);
  }
}

template <typename T, int BM>
__global__ void FusedExpertsDownTcKernel(
    const T* __restrict__ act, const T* __restrict__ w2, const void* __restrict__ sorted_ids,
    bool ids64, const void* __restrict__ expert_ids, bool eids64,
    const void* __restrict__ num_rows_ptr, bool nr64, const float* __restrict__ topk_weights,
    float* __restrict__ acc_out, int64_t num_tokens, int64_t H, int64_t I, int64_t E, int64_t topk,
    int64_t P) {
  constexpr int kBN = 64;
  constexpr int kBK = 32;
  constexpr int kWords = kBK / 2;
  constexpr int kStride = 20;
  constexpr int kThreads = 128;
  constexpr int kWarpsM = BM / 16;
  constexpr int kWarpsN = 4 / kWarpsM;
  constexpr int kNTiles = kBN / kWarpsN / 8;
  constexpr int kAIter = (BM * kWords) / kThreads;
  constexpr int kBIter = (kBN * kWords) / kThreads;

  __shared__ __align__(16) uint32_t sA[BM * kStride];
  __shared__ __align__(16) uint32_t sB[kBN * kStride];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  const int64_t block = static_cast<int64_t>(blockIdx.y);
  const int64_t r_base = block * BM;
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBN;
  const int64_t e = ReadIndex(expert_ids, block, eids64);
  const int64_t nr = num_rows_ptr != nullptr ? ReadIndex(num_rows_ptr, 0, nr64) : P;
  const int64_t limit = nr < P ? nr : P;
  if (e < 0 || e >= E || r_base >= limit) {
    return;
  }

  const T* w2_e = w2 + e * H * I;
  const bool i_even = (I & 1) == 0;
  const int row_a = warp_m * 16 + (lane & 15);
  const int col_a = (lane >> 4) * 4;
  const int row_b = warp_n * kNTiles * 8 + (lane & 7);
  const int col_b = (lane & 8) ? 4 : 0;

  float acc[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[nt][i] = 0.0f;
    }
  }

  for (int64_t k0 = 0; k0 < I; k0 += kBK) {
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx / kWords;
      const int cw = idx % kWords;
      const int64_t gr = r_base + r;
      const int64_t gk = k0 + cw * 2;
      uint32_t word = 0u;
      if (gr < limit && gk < I) {
        if (i_even) {
          word = *reinterpret_cast<const uint32_t*>(act + gr * I + gk);
        } else {
          word = LoadPairU16<T>(act + gr * I + gk, I - gk);
        }
      }
      sA[r * kStride + cw] = word;
    }
#pragma unroll
    for (int it = 0; it < kBIter; ++it) {
      const int idx = tid + it * kThreads;
      const int c = idx / kWords;
      const int cw = idx % kWords;
      const int64_t gn = n0 + c;
      const int64_t gk = k0 + cw * 2;
      uint32_t word = 0u;
      if (gn < H && gk < I) {
        if (i_even) {
          word = *reinterpret_cast<const uint32_t*>(w2_e + gn * I + gk);
        } else {
          word = LoadPairU16<T>(w2_e + gn * I + gk, I - gk);
        }
      }
      sB[c * kStride + cw] = word;
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      LdMatrixX4(a, &sA[row_a * kStride + ks * 8 + col_a]);
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        uint32_t b[2];
        LdMatrixX2(b, &sB[(row_b + nt * 8) * kStride + ks * 8 + col_b]);
        MmaF16<T>::Run(acc[nt], a, b);
      }
    }
    __syncthreads();
  }

  const int64_t row_base = r_base + warp_m * 16;
  const int64_t col_base = n0 + warp_n * kNTiles * 8;
  const int64_t r0 = row_base + group_id;
  const int64_t r1 = r0 + 8;

  auto scatter = [&](int64_t gr, int64_t col, float acc_val) {
    if (gr >= limit || col >= H) {
      return;
    }
    const int64_t id = ReadIndex(sorted_ids, gr, ids64);
    if (id < 0 || id >= num_tokens * topk) {
      return;
    }
    const int64_t token = id / topk;
    const float w = topk_weights[id];
    const float d = RoundToDtype<T>(acc_val);
    atomicAdd(&acc_out[token * H + col], w * d);
  };

#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int64_t col = col_base + nt * 8 + tid_in_group * 2;
    scatter(r0, col, acc[nt][0]);
    scatter(r0, col + 1, acc[nt][1]);
    scatter(r1, col, acc[nt][2]);
    scatter(r1, col + 1, acc[nt][3]);
  }
}

// ---------------------------------------------------------------------------
// CUDA: pipelined Tensor Core variants (16-byte weight/activation chunks
// prefetched into registers while the current k-tile's mma.sync runs).
// Requires K % 8 == 0 and 16-byte aligned tensors; other shapes use the
// generic Tc kernels above.
// ---------------------------------------------------------------------------
template <typename T, int BM, int kBNW, int kThreadsW, int kBK>
__global__ void FusedExpertsGateUpTcFastKernel(
    const T* __restrict__ hidden, const T* __restrict__ w13,
    const void* __restrict__ sorted_ids, bool ids64, const void* __restrict__ expert_ids,
    bool eids64, const void* __restrict__ num_rows_ptr, bool nr64, T* __restrict__ act,
    int64_t num_tokens, int64_t K, int64_t I, int64_t E, int64_t topk, int64_t P) {
  static_assert(kBK == 32 || kBK == 64, "kBK must be 32 or 64");
  constexpr int kChunks = kBK / 8;  // 16-byte chunks (8 halves) per row
  constexpr int kChunkBits = (kBK == 64) ? 3 : 2;
  constexpr int kStride = kBK / 2 + 4;  // data words + 4 padding words
  constexpr int kKs = kBK / 16;
  constexpr int kWarps = kThreadsW / 32;
  constexpr int kWarpsM = BM / 16;
  constexpr int kWarpsN = kWarps / kWarpsM;
  constexpr int kNTiles = kBNW / kWarpsN / 8;
  constexpr int kAChunks = BM * kChunks;
  constexpr int kBChunks = kBNW * kChunks;
  constexpr int kAIter = (kAChunks + kThreadsW - 1) / kThreadsW;
  constexpr int kBIter = (kBChunks + kThreadsW - 1) / kThreadsW;

  __shared__ __align__(16) uint32_t sA[BM * kStride];
  __shared__ __align__(16) uint32_t sBg[kBNW * kStride];
  __shared__ __align__(16) uint32_t sBu[kBNW * kStride];
  __shared__ int64_t s_token[BM];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  const int64_t block = static_cast<int64_t>(blockIdx.y);
  const int64_t r_base = block * BM;
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBNW;
  const int64_t e = ReadIndex(expert_ids, block, eids64);
  const int64_t nr = num_rows_ptr != nullptr ? ReadIndex(num_rows_ptr, 0, nr64) : P;
  const int64_t limit = nr < P ? nr : P;

  if (e < 0 || e >= E || r_base >= limit) {
    const int64_t rows = (P - r_base < BM) ? (P - r_base) : BM;
    const int64_t cols = (I - n0 < kBNW) ? (I - n0) : kBNW;
    if (rows > 0 && cols > 0) {
      for (int64_t idx = tid; idx < rows * cols; idx += kThreadsW) {
        act[(r_base + idx / cols) * I + n0 + (idx % cols)] = static_cast<T>(0);
      }
    }
    return;
  }

  for (int r = tid; r < BM; r += kThreadsW) {
    int64_t tok = -1;
    const int64_t gr = r_base + r;
    if (gr < limit) {
      const int64_t id = ReadIndex(sorted_ids, gr, ids64);
      if (id >= 0 && id < num_tokens * topk) {
        tok = id / topk;
      }
    }
    s_token[r] = tok;
  }
  __syncthreads();

  // A 16-row warp_m group whose rows are all padding / invalid skips mma.
  const int64_t tok_check = (lane < 16) ? s_token[warp_m * 16 + lane] : -1;
  const bool warp_has_rows = __any_sync(0xffffffffu, tok_check >= 0);

  const T* w13_e = w13 + e * (2 * I) * K;
  const int row_a = warp_m * 16 + (lane & 15);
  const int col_a = (lane >> 4) * 4;
  const int row_b = warp_n * kNTiles * 8 + (lane & 7);
  const int col_b = (lane & 8) ? 4 : 0;

  float acc_g[kNTiles][4];
  float acc_u[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc_g[nt][i] = 0.0f;
      acc_u[nt][i] = 0.0f;
    }
  }

  uint4 ra[kAIter];
  uint4 rbg[kBIter];
  uint4 rbu[kBIter];
#pragma unroll
  for (int it = 0; it < kAIter; ++it) {
    ra[it] = make_uint4(0u, 0u, 0u, 0u);
  }
#pragma unroll
  for (int it = 0; it < kBIter; ++it) {
    rbg[it] = make_uint4(0u, 0u, 0u, 0u);
    rbu[it] = make_uint4(0u, 0u, 0u, 0u);
  }

  auto load_tile = [&](int64_t k0) {
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreadsW;
      if (idx < kAChunks) {
        const int r = idx >> kChunkBits;
        const int cq = idx & (kChunks - 1);
        const int64_t tok = s_token[r];
        const int64_t gk = k0 + cq * 8;
        ra[it] = (tok >= 0 && gk < K)
                     ? *reinterpret_cast<const uint4*>(hidden + tok * K + gk)
                     : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int it = 0; it < kBIter; ++it) {
      const int idx = tid + it * kThreadsW;
      if (idx < kBChunks) {
        const int c = idx >> kChunkBits;
        const int cq = idx & (kChunks - 1);
        const int64_t gn = n0 + c;
        const int64_t gk = k0 + cq * 8;
        if (gn < I && gk < K) {
          rbg[it] = *reinterpret_cast<const uint4*>(w13_e + gn * K + gk);
          rbu[it] = *reinterpret_cast<const uint4*>(w13_e + (I + gn) * K + gk);
        } else {
          rbg[it] = make_uint4(0u, 0u, 0u, 0u);
          rbu[it] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
  };
  auto store_tile = [&]() {
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreadsW;
      if (idx < kAChunks) {
        const int r = idx >> kChunkBits;
        const int cq = idx & (kChunks - 1);
        *reinterpret_cast<uint4*>(&sA[r * kStride + cq * 4]) = ra[it];
      }
    }
#pragma unroll
    for (int it = 0; it < kBIter; ++it) {
      const int idx = tid + it * kThreadsW;
      if (idx < kBChunks) {
        const int c = idx >> kChunkBits;
        const int cq = idx & (kChunks - 1);
        *reinterpret_cast<uint4*>(&sBg[c * kStride + cq * 4]) = rbg[it];
        *reinterpret_cast<uint4*>(&sBu[c * kStride + cq * 4]) = rbu[it];
      }
    }
  };

  load_tile(0);
  for (int64_t k0 = 0; k0 < K; k0 += kBK) {
    store_tile();
    __syncthreads();
    if (k0 + kBK < K) {
      load_tile(k0 + kBK);
    }
    if (warp_has_rows) {
#pragma unroll
      for (int ks = 0; ks < kKs; ++ks) {
        uint32_t a[4];
        LdMatrixX4(a, &sA[row_a * kStride + ks * 8 + col_a]);
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
          uint32_t bg[2];
          uint32_t bu[2];
          const int b_row = row_b + nt * 8;
          LdMatrixX2(bg, &sBg[b_row * kStride + ks * 8 + col_b]);
          LdMatrixX2(bu, &sBu[b_row * kStride + ks * 8 + col_b]);
          MmaF16<T>::Run(acc_g[nt], a, bg);
          MmaF16<T>::Run(acc_u[nt], a, bu);
        }
      }
    }
    __syncthreads();
  }

  const int64_t row_base = r_base + warp_m * 16;
  const int64_t col_base = n0 + warp_n * kNTiles * 8;
  const int64_t r0 = row_base + group_id;
  const int64_t r1 = r0 + 8;

  auto emit = [&](int64_t gr, int64_t col, float gacc, float uacc) {
    if (gr >= P || col >= I) {
      return;
    }
    T val = static_cast<T>(0);
    if (gr < limit) {
      const float g = RoundToDtype<T>(gacc);
      const float u = RoundToDtype<T>(uacc);
      const float activated = RoundToDtype<T>(SiluFloat(g));
      val = static_cast<T>(activated * u);
    }
    act[gr * I + col] = val;
  };

#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int64_t col = col_base + nt * 8 + tid_in_group * 2;
    emit(r0, col, acc_g[nt][0], acc_u[nt][0]);
    emit(r0, col + 1, acc_g[nt][1], acc_u[nt][1]);
    emit(r1, col, acc_g[nt][2], acc_u[nt][2]);
    emit(r1, col + 1, acc_g[nt][3], acc_u[nt][3]);
  }
}

template <typename T, int BM, int kBNW, int kThreadsW, int kBK>
__global__ void FusedExpertsDownTcFastKernel(
    const T* __restrict__ act, const T* __restrict__ w2, const void* __restrict__ sorted_ids,
    bool ids64, const void* __restrict__ expert_ids, bool eids64,
    const void* __restrict__ num_rows_ptr, bool nr64, const float* __restrict__ topk_weights,
    float* __restrict__ acc_out, int64_t num_tokens, int64_t H, int64_t I, int64_t E, int64_t topk,
    int64_t P) {
  static_assert(kBK == 32 || kBK == 64, "kBK must be 32 or 64");
  constexpr int kChunks = kBK / 8;
  constexpr int kChunkBits = (kBK == 64) ? 3 : 2;
  constexpr int kStride = kBK / 2 + 4;
  constexpr int kKs = kBK / 16;
  constexpr int kWarps = kThreadsW / 32;
  constexpr int kWarpsM = BM / 16;
  constexpr int kWarpsN = kWarps / kWarpsM;
  constexpr int kNTiles = kBNW / kWarpsN / 8;
  constexpr int kAChunks = BM * kChunks;
  constexpr int kBChunks = kBNW * kChunks;
  constexpr int kAIter = (kAChunks + kThreadsW - 1) / kThreadsW;
  constexpr int kBIter = (kBChunks + kThreadsW - 1) / kThreadsW;

  __shared__ __align__(16) uint32_t sA[BM * kStride];
  __shared__ __align__(16) uint32_t sB[kBNW * kStride];
  __shared__ int s_valid[BM];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  const int64_t block = static_cast<int64_t>(blockIdx.y);
  const int64_t r_base = block * BM;
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBNW;
  const int64_t e = ReadIndex(expert_ids, block, eids64);
  const int64_t nr = num_rows_ptr != nullptr ? ReadIndex(num_rows_ptr, 0, nr64) : P;
  const int64_t limit = nr < P ? nr : P;
  if (e < 0 || e >= E || r_base >= limit) {
    return;
  }

  for (int r = tid; r < BM; r += kThreadsW) {
    const int64_t gr = r_base + r;
    int valid = 0;
    if (gr < limit) {
      const int64_t id = ReadIndex(sorted_ids, gr, ids64);
      valid = (id >= 0 && id < num_tokens * topk) ? 1 : 0;
    }
    s_valid[r] = valid;
  }
  __syncthreads();

  const int valid_check = (lane < 16) ? s_valid[warp_m * 16 + lane] : 0;
  const bool warp_has_rows = __any_sync(0xffffffffu, valid_check != 0);

  const T* w2_e = w2 + e * H * I;
  const int row_a = warp_m * 16 + (lane & 15);
  const int col_a = (lane >> 4) * 4;
  const int row_b = warp_n * kNTiles * 8 + (lane & 7);
  const int col_b = (lane & 8) ? 4 : 0;

  float acc[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[nt][i] = 0.0f;
    }
  }

  uint4 ra[kAIter];
  uint4 rb[kBIter];
#pragma unroll
  for (int it = 0; it < kAIter; ++it) {
    ra[it] = make_uint4(0u, 0u, 0u, 0u);
  }
#pragma unroll
  for (int it = 0; it < kBIter; ++it) {
    rb[it] = make_uint4(0u, 0u, 0u, 0u);
  }

  auto load_tile = [&](int64_t k0) {
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreadsW;
      if (idx < kAChunks) {
        const int r = idx >> kChunkBits;
        const int cq = idx & (kChunks - 1);
        const int64_t gr = r_base + r;
        const int64_t gk = k0 + cq * 8;
        ra[it] = (gr < limit && gk < I)
                     ? *reinterpret_cast<const uint4*>(act + gr * I + gk)
                     : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int it = 0; it < kBIter; ++it) {
      const int idx = tid + it * kThreadsW;
      if (idx < kBChunks) {
        const int c = idx >> kChunkBits;
        const int cq = idx & (kChunks - 1);
        const int64_t gn = n0 + c;
        const int64_t gk = k0 + cq * 8;
        rb[it] = (gn < H && gk < I)
                     ? *reinterpret_cast<const uint4*>(w2_e + gn * I + gk)
                     : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };
  auto store_tile = [&]() {
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreadsW;
      if (idx < kAChunks) {
        const int r = idx >> kChunkBits;
        const int cq = idx & (kChunks - 1);
        *reinterpret_cast<uint4*>(&sA[r * kStride + cq * 4]) = ra[it];
      }
    }
#pragma unroll
    for (int it = 0; it < kBIter; ++it) {
      const int idx = tid + it * kThreadsW;
      if (idx < kBChunks) {
        const int c = idx >> kChunkBits;
        const int cq = idx & (kChunks - 1);
        *reinterpret_cast<uint4*>(&sB[c * kStride + cq * 4]) = rb[it];
      }
    }
  };

  load_tile(0);
  for (int64_t k0 = 0; k0 < I; k0 += kBK) {
    store_tile();
    __syncthreads();
    if (k0 + kBK < I) {
      load_tile(k0 + kBK);
    }
    if (warp_has_rows) {
#pragma unroll
      for (int ks = 0; ks < kKs; ++ks) {
        uint32_t a[4];
        LdMatrixX4(a, &sA[row_a * kStride + ks * 8 + col_a]);
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
          uint32_t b[2];
          LdMatrixX2(b, &sB[(row_b + nt * 8) * kStride + ks * 8 + col_b]);
          MmaF16<T>::Run(acc[nt], a, b);
        }
      }
    }
    __syncthreads();
  }

  const int64_t row_base = r_base + warp_m * 16;
  const int64_t col_base = n0 + warp_n * kNTiles * 8;
  const int64_t r0 = row_base + group_id;
  const int64_t r1 = r0 + 8;

  auto scatter = [&](int64_t gr, int64_t col, float acc_val) {
    if (gr >= limit || col >= H) {
      return;
    }
    const int64_t id = ReadIndex(sorted_ids, gr, ids64);
    if (id < 0 || id >= num_tokens * topk) {
      return;
    }
    const int64_t token = id / topk;
    const float w = topk_weights[id];
    const float d = RoundToDtype<T>(acc_val);
    atomicAdd(&acc_out[token * H + col], w * d);
  };

#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int64_t col = col_base + nt * 8 + tid_in_group * 2;
    scatter(r0, col, acc[nt][0]);
    scatter(r0, col + 1, acc[nt][1]);
    scatter(r1, col, acc[nt][2]);
    scatter(r1, col + 1, acc[nt][3]);
  }
}

// ---------------------------------------------------------------------------
// CUDA: pipelined SIMT variants for float32 with block_m == 64: 16-byte
// prefetch of the next 32-wide k tile overlapped with the current tile's
// 4x4 register-tiled FMA, and skipping of 16-row/4-row groups that hold no
// valid token (padding rows only contribute zeros).
// ---------------------------------------------------------------------------
template <typename T>
__global__ void FusedExpertsGateUpTiledFastKernel(
    const T* __restrict__ hidden, const T* __restrict__ w13,
    const void* __restrict__ sorted_ids, bool ids64, const void* __restrict__ expert_ids,
    bool eids64, const void* __restrict__ num_rows_ptr, bool nr64, T* __restrict__ act,
    int64_t num_tokens, int64_t K, int64_t I, int64_t E, int64_t topk, int64_t P) {
  constexpr int kBM = 64;
  constexpr int kBK = 32;
  constexpr int kBN = 64;
  constexpr int kTM = 4;
  constexpr int kTN = 4;
  constexpr int kThreads = kBM * 4;
  constexpr int kPad = kBK + 1;
  constexpr int kChunks = kBK / 4;
  constexpr int kAIter = (kBM * kChunks) / kThreads;
  constexpr int kBIter = (kBN * kChunks) / kThreads;

  __shared__ float sx[kBM][kPad];
  __shared__ float swg[kBN][kPad];
  __shared__ float swu[kBN][kPad];
  __shared__ int64_t s_token[kBM];

  const int tid = static_cast<int>(threadIdx.x);
  const int64_t block = static_cast<int64_t>(blockIdx.y);
  const int64_t r_base = block * kBM;
  const int64_t n_base = static_cast<int64_t>(blockIdx.x) * kBN;
  const int64_t e = ReadIndex(expert_ids, block, eids64);
  const int64_t nr = (num_rows_ptr != nullptr) ? ReadIndex(num_rows_ptr, 0, nr64) : P;
  const int64_t limit = nr < P ? nr : P;

  if (e < 0 || e >= E || r_base >= limit) {
    for (int64_t idx = tid; idx < kBM * kBN; idx += kThreads) {
      const int r = static_cast<int>(idx / kBN);
      const int c = static_cast<int>(idx % kBN);
      const int64_t gr = r_base + r;
      const int64_t gn = n_base + c;
      if (gr < P && gn < I) {
        act[gr * I + gn] = static_cast<T>(0);
      }
    }
    return;
  }

  for (int r = tid; r < kBM; r += kThreads) {
    int64_t tok = -1;
    const int64_t gr = r_base + r;
    if (gr < limit) {
      const int64_t id = ReadIndex(sorted_ids, gr, ids64);
      if (id >= 0 && id < num_tokens * topk) {
        tok = id / topk;
      }
    }
    s_token[r] = tok;
  }
  __syncthreads();

  const int row_group = tid / (kBN / kTN);
  const int col_group = tid % (kBN / kTN);
  const int r0 = row_group * kTM;
  const int c0 = col_group * kTN;
  bool any_valid = false;
#pragma unroll
  for (int i = 0; i < kTM; ++i) {
    any_valid = any_valid || s_token[r0 + i] >= 0;
  }

  const T* w13_e = w13 + e * (2 * I) * K;
  float acc_g[kTM][kTN];
  float acc_u[kTM][kTN];
#pragma unroll
  for (int i = 0; i < kTM; ++i) {
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      acc_g[i][j] = 0.0f;
      acc_u[i][j] = 0.0f;
    }
  }

  float4 ra[kAIter];
  float4 rbg[kBIter];
  float4 rbu[kBIter];
  const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  auto load_tile = [&](int64_t k0) {
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 3;
      const int cq = idx & 7;
      const int64_t tok = s_token[r];
      const int64_t gk = k0 + cq * 4;
      ra[it] = (tok >= 0 && gk < K)
                   ? *reinterpret_cast<const float4*>(hidden + tok * K + gk)
                   : zero4;
    }
#pragma unroll
    for (int it = 0; it < kBIter; ++it) {
      const int idx = tid + it * kThreads;
      const int c = idx >> 3;
      const int cq = idx & 7;
      const int64_t gn = n_base + c;
      const int64_t gk = k0 + cq * 4;
      if (gn < I && gk < K) {
        rbg[it] = *reinterpret_cast<const float4*>(w13_e + gn * K + gk);
        rbu[it] = *reinterpret_cast<const float4*>(w13_e + (I + gn) * K + gk);
      } else {
        rbg[it] = zero4;
        rbu[it] = zero4;
      }
    }
  };
  auto store_tile = [&]() {
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 3;
      const int cq = idx & 7;
      float* dst = &sx[r][cq * 4];
      dst[0] = ra[it].x;
      dst[1] = ra[it].y;
      dst[2] = ra[it].z;
      dst[3] = ra[it].w;
    }
#pragma unroll
    for (int it = 0; it < kBIter; ++it) {
      const int idx = tid + it * kThreads;
      const int c = idx >> 3;
      const int cq = idx & 7;
      float* dg = &swg[c][cq * 4];
      float* du = &swu[c][cq * 4];
      dg[0] = rbg[it].x;
      dg[1] = rbg[it].y;
      dg[2] = rbg[it].z;
      dg[3] = rbg[it].w;
      du[0] = rbu[it].x;
      du[1] = rbu[it].y;
      du[2] = rbu[it].z;
      du[3] = rbu[it].w;
    }
  };

  load_tile(0);
  for (int64_t k0 = 0; k0 < K; k0 += kBK) {
    store_tile();
    __syncthreads();
    if (k0 + kBK < K) {
      load_tile(k0 + kBK);
    }
    if (any_valid) {
#pragma unroll
      for (int kk = 0; kk < kBK; ++kk) {
        float xv[kTM];
        float wg[kTN];
        float wu[kTN];
#pragma unroll
        for (int i = 0; i < kTM; ++i) {
          xv[i] = sx[r0 + i][kk];
        }
#pragma unroll
        for (int j = 0; j < kTN; ++j) {
          wg[j] = swg[c0 + j][kk];
          wu[j] = swu[c0 + j][kk];
        }
#pragma unroll
        for (int i = 0; i < kTM; ++i) {
#pragma unroll
          for (int j = 0; j < kTN; ++j) {
            acc_g[i][j] += xv[i] * wg[j];
            acc_u[i][j] += xv[i] * wu[j];
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kTM; ++i) {
    const int64_t gr = r_base + r0 + i;
    if (gr >= P) {
      continue;
    }
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      const int64_t gn = n_base + c0 + j;
      if (gn >= I) {
        continue;
      }
      T val = static_cast<T>(0);
      if (gr < limit) {
        const float g = RoundToDtype<T>(acc_g[i][j]);
        const float u = RoundToDtype<T>(acc_u[i][j]);
        const float activated = RoundToDtype<T>(SiluFloat(g));
        val = static_cast<T>(activated * u);
      }
      act[gr * I + gn] = val;
    }
  }
}

template <typename T>
__global__ void FusedExpertsDownTiledFastKernel(
    const T* __restrict__ act, const T* __restrict__ w2, const void* __restrict__ sorted_ids,
    bool ids64, const void* __restrict__ expert_ids, bool eids64,
    const void* __restrict__ num_rows_ptr, bool nr64, const float* __restrict__ topk_weights,
    float* __restrict__ acc_out, int64_t num_tokens, int64_t H, int64_t I, int64_t E, int64_t topk,
    int64_t P) {
  constexpr int kBM = 64;
  constexpr int kBK = 32;
  constexpr int kBN = 64;
  constexpr int kTM = 4;
  constexpr int kTN = 4;
  constexpr int kThreads = kBM * 4;
  constexpr int kPad = kBK + 1;
  constexpr int kChunks = kBK / 4;
  constexpr int kAIter = (kBM * kChunks) / kThreads;
  constexpr int kBIter = (kBN * kChunks) / kThreads;

  __shared__ float sx[kBM][kPad];
  __shared__ float sw[kBN][kPad];
  __shared__ int s_valid[kBM];

  const int tid = static_cast<int>(threadIdx.x);
  const int64_t block = static_cast<int64_t>(blockIdx.y);
  const int64_t r_base = block * kBM;
  const int64_t n_base = static_cast<int64_t>(blockIdx.x) * kBN;
  const int64_t e = ReadIndex(expert_ids, block, eids64);
  const int64_t nr = (num_rows_ptr != nullptr) ? ReadIndex(num_rows_ptr, 0, nr64) : P;
  const int64_t limit = nr < P ? nr : P;
  if (e < 0 || e >= E || r_base >= limit) {
    return;
  }

  for (int r = tid; r < kBM; r += kThreads) {
    const int64_t gr = r_base + r;
    int valid = 0;
    if (gr < limit) {
      const int64_t id = ReadIndex(sorted_ids, gr, ids64);
      valid = (id >= 0 && id < num_tokens * topk) ? 1 : 0;
    }
    s_valid[r] = valid;
  }
  __syncthreads();

  const int row_group = tid / (kBN / kTN);
  const int col_group = tid % (kBN / kTN);
  const int r0 = row_group * kTM;
  const int c0 = col_group * kTN;
  bool any_valid = false;
#pragma unroll
  for (int i = 0; i < kTM; ++i) {
    any_valid = any_valid || s_valid[r0 + i] != 0;
  }

  const T* w2_e = w2 + e * H * I;
  float acc[kTM][kTN];
#pragma unroll
  for (int i = 0; i < kTM; ++i) {
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      acc[i][j] = 0.0f;
    }
  }

  float4 ra[kAIter];
  float4 rb[kBIter];
  const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  auto load_tile = [&](int64_t k0) {
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 3;
      const int cq = idx & 7;
      const int64_t gr = r_base + r;
      const int64_t gk = k0 + cq * 4;
      ra[it] = (gr < limit && gk < I)
                   ? *reinterpret_cast<const float4*>(act + gr * I + gk)
                   : zero4;
    }
#pragma unroll
    for (int it = 0; it < kBIter; ++it) {
      const int idx = tid + it * kThreads;
      const int c = idx >> 3;
      const int cq = idx & 7;
      const int64_t gn = n_base + c;
      const int64_t gk = k0 + cq * 4;
      rb[it] = (gn < H && gk < I)
                   ? *reinterpret_cast<const float4*>(w2_e + gn * I + gk)
                   : zero4;
    }
  };
  auto store_tile = [&]() {
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 3;
      const int cq = idx & 7;
      float* dst = &sx[r][cq * 4];
      dst[0] = ra[it].x;
      dst[1] = ra[it].y;
      dst[2] = ra[it].z;
      dst[3] = ra[it].w;
    }
#pragma unroll
    for (int it = 0; it < kBIter; ++it) {
      const int idx = tid + it * kThreads;
      const int c = idx >> 3;
      const int cq = idx & 7;
      float* d = &sw[c][cq * 4];
      d[0] = rb[it].x;
      d[1] = rb[it].y;
      d[2] = rb[it].z;
      d[3] = rb[it].w;
    }
  };

  load_tile(0);
  for (int64_t k0 = 0; k0 < I; k0 += kBK) {
    store_tile();
    __syncthreads();
    if (k0 + kBK < I) {
      load_tile(k0 + kBK);
    }
    if (any_valid) {
#pragma unroll
      for (int kk = 0; kk < kBK; ++kk) {
        float xv[kTM];
        float wv[kTN];
#pragma unroll
        for (int i = 0; i < kTM; ++i) {
          xv[i] = sx[r0 + i][kk];
        }
#pragma unroll
        for (int j = 0; j < kTN; ++j) {
          wv[j] = sw[c0 + j][kk];
        }
#pragma unroll
        for (int i = 0; i < kTM; ++i) {
#pragma unroll
          for (int j = 0; j < kTN; ++j) {
            acc[i][j] += xv[i] * wv[j];
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kTM; ++i) {
    const int64_t gr = r_base + r0 + i;
    if (gr >= limit) {
      continue;
    }
    const int64_t id = ReadIndex(sorted_ids, gr, ids64);
    if (id < 0 || id >= num_tokens * topk) {
      continue;
    }
    const int64_t token = id / topk;
    const float w = topk_weights[id];
    float* out_row = acc_out + token * H;
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      const int64_t gn = n_base + c0 + j;
      if (gn >= H) {
        continue;
      }
      const float d = RoundToDtype<T>(acc[i][j]);
      atomicAdd(&out_row[gn], w * d);
    }
  }
}

template <typename T>
__global__ void FusedExpertsCastKernel(const float* __restrict__ acc, T* __restrict__ out,
                                       int64_t total) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += stride) {
    out[i] = static_cast<T>(acc[i]);
  }
}

// ---------------------------------------------------------------------------
// CPU reference
// ---------------------------------------------------------------------------
template <typename T>
void FusedExpertsCpu(const T* hidden, const T* w13, const T* w2, const float* topk_weights,
                     const void* topk_ids, bool ids64, T* out, int64_t num_tokens, int64_t H,
                     int64_t I, int64_t E, int64_t topk) {
  std::vector<T> act(static_cast<size_t>(I));
  std::vector<double> acc(static_cast<size_t>(H));
  for (int64_t t = 0; t < num_tokens; ++t) {
    std::fill(acc.begin(), acc.end(), 0.0);
    const T* xr = hidden + t * H;
    for (int64_t j = 0; j < topk; ++j) {
      const int64_t e = ReadIndex(topk_ids, t * topk + j, ids64);
      TORCH_CHECK(e >= 0 && e < E, "tinyops.fused_experts: topk_ids[", t, ", ", j, "] = ", e,
                  " is out of range [0, ", E, ")");
      const float w = topk_weights[t * topk + j];
      const T* w13_e = w13 + e * (2 * I) * H;
      for (int64_t n = 0; n < I; ++n) {
        const T* wg = w13_e + n * H;
        const T* wu = w13_e + (I + n) * H;
        double ag = 0.0;
        double au = 0.0;
        for (int64_t k = 0; k < H; ++k) {
          const double xv = static_cast<double>(static_cast<float>(xr[k]));
          ag += xv * static_cast<double>(static_cast<float>(wg[k]));
          au += xv * static_cast<double>(static_cast<float>(wu[k]));
        }
        const float g = RoundToDtype<T>(static_cast<float>(ag));
        const float u = RoundToDtype<T>(static_cast<float>(au));
        const float activated = RoundToDtype<T>(SiluFloat(g));
        act[static_cast<size_t>(n)] = static_cast<T>(activated * u);
      }
      const T* w2_e = w2 + e * H * I;
      for (int64_t n = 0; n < H; ++n) {
        const T* wd = w2_e + n * I;
        double d = 0.0;
        for (int64_t k = 0; k < I; ++k) {
          d += static_cast<double>(static_cast<float>(act[static_cast<size_t>(k)])) *
               static_cast<double>(static_cast<float>(wd[k]));
        }
        const float dv = RoundToDtype<T>(static_cast<float>(d));
        acc[static_cast<size_t>(n)] += static_cast<double>(w) * static_cast<double>(dv);
      }
    }
    for (int64_t n = 0; n < H; ++n) {
      out[t * H + n] = static_cast<T>(static_cast<float>(acc[static_cast<size_t>(n)]));
    }
  }
}

template <typename T>
void LaunchFusedExpertsGateUp(const T* hidden, const T* w13, const void* sorted_ids, bool ids64,
                              const void* expert_ids, bool eids64, const void* num_rows_ptr,
                              bool nr64, T* act, int64_t num_tokens, int64_t K, int64_t I,
                              int64_t E, int64_t topk, int64_t P, int64_t num_blocks,
                              int64_t block_m, cudaStream_t stream) {
  if constexpr (std::is_same_v<T, at::Half> || std::is_same_v<T, at::BFloat16>) {
    if ((block_m == 16 || block_m == 32 || block_m == 64) && num_blocks <= 65535 &&
        K % 8 == 0 && IsAligned16(hidden) && IsAligned16(w13)) {
      const int64_t narrow_tiles = CeilDiv(I, 64);
      if (narrow_tiles <= 65535) {
        const dim3 grid(static_cast<unsigned int>(narrow_tiles),
                        static_cast<unsigned int>(num_blocks));
        if (block_m == 16) {
          FusedExpertsGateUpTcFastKernel<T, 16, 64, 128, 32><<<grid, 128, 0, stream>>>(
              hidden, w13, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, act,
              num_tokens, K, I, E, topk, P);
        } else if (block_m == 32) {
          FusedExpertsGateUpTcFastKernel<T, 32, 64, 128, 32><<<grid, 128, 0, stream>>>(
              hidden, w13, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, act,
              num_tokens, K, I, E, topk, P);
        } else {
          FusedExpertsGateUpTcFastKernel<T, 64, 64, 128, 64><<<grid, 128, 0, stream>>>(
              hidden, w13, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, act,
              num_tokens, K, I, E, topk, P);
        }
        return;
      }
    }
    if ((block_m == 16 || block_m == 32 || block_m == 64) && num_blocks <= 65535 &&
        CeilDiv(I, 64) <= 65535) {
      const dim3 grid(static_cast<unsigned int>(CeilDiv(I, 64)),
                      static_cast<unsigned int>(num_blocks));
      if (block_m == 16) {
        FusedExpertsGateUpTcKernel<T, 16><<<grid, 128, 0, stream>>>(
            hidden, w13, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, act, num_tokens,
            K, I, E, topk, P);
      } else if (block_m == 32) {
        FusedExpertsGateUpTcKernel<T, 32><<<grid, 128, 0, stream>>>(
            hidden, w13, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, act, num_tokens,
            K, I, E, topk, P);
      } else {
        FusedExpertsGateUpTcKernel<T, 64><<<grid, 128, 0, stream>>>(
            hidden, w13, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, act, num_tokens,
            K, I, E, topk, P);
      }
      return;
    }
  }
  if constexpr (std::is_same_v<T, float>) {
    if (block_m == 64 && num_blocks <= 65535 && CeilDiv(I, 64) <= 65535 && K % 4 == 0 &&
        IsAligned16(hidden) && IsAligned16(w13)) {
      const dim3 grid(static_cast<unsigned int>(CeilDiv(I, 64)),
                      static_cast<unsigned int>(num_blocks));
      FusedExpertsGateUpTiledFastKernel<T><<<grid, 256, 0, stream>>>(
          hidden, w13, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, act, num_tokens,
          K, I, E, topk, P);
      return;
    }
  }
  if (block_m == 8 || block_m == 16 || block_m == 32 || block_m == 64) {
    if (num_blocks <= 65535 && CeilDiv(I, 64) <= 65535) {
      const dim3 grid(static_cast<unsigned int>(CeilDiv(I, 64)),
                      static_cast<unsigned int>(num_blocks));
      if (block_m == 8) {
        FusedExpertsGateUpTiledKernel<T, 8><<<grid, 32, 0, stream>>>(
            hidden, w13, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, act, num_tokens,
            K, I, E, topk, P);
      } else if (block_m == 16) {
        FusedExpertsGateUpTiledKernel<T, 16><<<grid, 64, 0, stream>>>(
            hidden, w13, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, act, num_tokens,
            K, I, E, topk, P);
      } else if (block_m == 32) {
        FusedExpertsGateUpTiledKernel<T, 32><<<grid, 128, 0, stream>>>(
            hidden, w13, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, act, num_tokens,
            K, I, E, topk, P);
      } else {
        FusedExpertsGateUpTiledKernel<T, 64><<<grid, 256, 0, stream>>>(
            hidden, w13, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, act, num_tokens,
            K, I, E, topk, P);
      }
      return;
    }
  }
  const dim3 grid(NumBlocks(P, 1), static_cast<unsigned int>(CeilDiv(I, 256)));
  FusedExpertsGateUpNaiveKernel<T><<<grid, 256, 0, stream>>>(
      hidden, w13, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, act, num_tokens, K,
      I, E, topk, P, block_m);
}

template <typename T>
void LaunchFusedExpertsDown(const T* act, const T* w2, const void* sorted_ids, bool ids64,
                            const void* expert_ids, bool eids64, const void* num_rows_ptr,
                            bool nr64, const float* topk_weights, float* acc_out,
                            int64_t num_tokens, int64_t H, int64_t I, int64_t E, int64_t topk,
                            int64_t P, int64_t num_blocks, int64_t block_m, cudaStream_t stream) {
  if constexpr (std::is_same_v<T, at::Half> || std::is_same_v<T, at::BFloat16>) {
    if ((block_m == 16 || block_m == 32 || block_m == 64) && num_blocks <= 65535 &&
        I > 0 && I % 8 == 0 && IsAligned16(act) && IsAligned16(w2)) {
      const int64_t narrow_tiles = CeilDiv(H, 64);
      if (narrow_tiles <= 65535) {
        const dim3 grid(static_cast<unsigned int>(narrow_tiles),
                        static_cast<unsigned int>(num_blocks));
        if (block_m == 16) {
          FusedExpertsDownTcFastKernel<T, 16, 64, 128, 32><<<grid, 128, 0, stream>>>(
              act, w2, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, topk_weights,
              acc_out, num_tokens, H, I, E, topk, P);
        } else if (block_m == 32) {
          FusedExpertsDownTcFastKernel<T, 32, 64, 128, 32><<<grid, 128, 0, stream>>>(
              act, w2, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, topk_weights,
              acc_out, num_tokens, H, I, E, topk, P);
        } else {
          FusedExpertsDownTcFastKernel<T, 64, 64, 128, 64><<<grid, 128, 0, stream>>>(
              act, w2, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, topk_weights,
              acc_out, num_tokens, H, I, E, topk, P);
        }
        return;
      }
    }
    if ((block_m == 16 || block_m == 32 || block_m == 64) && num_blocks <= 65535 &&
        CeilDiv(H, 64) <= 65535) {
      const dim3 grid(static_cast<unsigned int>(CeilDiv(H, 64)),
                      static_cast<unsigned int>(num_blocks));
      if (block_m == 16) {
        FusedExpertsDownTcKernel<T, 16><<<grid, 128, 0, stream>>>(
            act, w2, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, topk_weights,
            acc_out, num_tokens, H, I, E, topk, P);
      } else if (block_m == 32) {
        FusedExpertsDownTcKernel<T, 32><<<grid, 128, 0, stream>>>(
            act, w2, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, topk_weights,
            acc_out, num_tokens, H, I, E, topk, P);
      } else {
        FusedExpertsDownTcKernel<T, 64><<<grid, 128, 0, stream>>>(
            act, w2, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, topk_weights,
            acc_out, num_tokens, H, I, E, topk, P);
      }
      return;
    }
  }
  if constexpr (std::is_same_v<T, float>) {
    if (block_m == 64 && num_blocks <= 65535 && CeilDiv(H, 64) <= 65535 && I > 0 && I % 4 == 0 &&
        IsAligned16(act) && IsAligned16(w2)) {
      const dim3 grid(static_cast<unsigned int>(CeilDiv(H, 64)),
                      static_cast<unsigned int>(num_blocks));
      FusedExpertsDownTiledFastKernel<T><<<grid, 256, 0, stream>>>(
          act, w2, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, topk_weights,
          acc_out, num_tokens, H, I, E, topk, P);
      return;
    }
  }
  if (block_m == 8 || block_m == 16 || block_m == 32 || block_m == 64) {
    if (num_blocks <= 65535 && CeilDiv(H, 64) <= 65535) {
      const dim3 grid(static_cast<unsigned int>(CeilDiv(H, 64)),
                      static_cast<unsigned int>(num_blocks));
      if (block_m == 8) {
        FusedExpertsDownTiledKernel<T, 8><<<grid, 32, 0, stream>>>(
            act, w2, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, topk_weights,
            acc_out, num_tokens, H, I, E, topk, P);
      } else if (block_m == 16) {
        FusedExpertsDownTiledKernel<T, 16><<<grid, 64, 0, stream>>>(
            act, w2, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, topk_weights,
            acc_out, num_tokens, H, I, E, topk, P);
      } else if (block_m == 32) {
        FusedExpertsDownTiledKernel<T, 32><<<grid, 128, 0, stream>>>(
            act, w2, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, topk_weights,
            acc_out, num_tokens, H, I, E, topk, P);
      } else {
        FusedExpertsDownTiledKernel<T, 64><<<grid, 256, 0, stream>>>(
            act, w2, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, topk_weights,
            acc_out, num_tokens, H, I, E, topk, P);
      }
      return;
    }
  }
  const dim3 grid(NumBlocks(P, 1), static_cast<unsigned int>(CeilDiv(H, 256)));
  FusedExpertsDownNaiveKernel<T><<<grid, 256, 0, stream>>>(
      act, w2, sorted_ids, ids64, expert_ids, eids64, num_rows_ptr, nr64, topk_weights, acc_out,
      num_tokens, H, I, E, topk, P, block_m);
}

}  // namespace

torch::Tensor FusedExperts(const torch::Tensor& hidden, const torch::Tensor& w13,
                           const torch::Tensor& w2, const torch::Tensor& topk_weights,
                           const torch::Tensor& topk_ids, int64_t block_m) {
  TORCH_CHECK(hidden.is_cpu() || hidden.is_cuda(),
              "tinyops.fused_experts: expected a CPU or CUDA tensor, got device ", hidden.device());
  TORCH_CHECK(hidden.scalar_type() == at::kFloat || hidden.scalar_type() == at::kHalf ||
                  hidden.scalar_type() == at::kBFloat16,
              "tinyops.fused_experts: hidden must be float32, float16 or bfloat16, got ",
              hidden.scalar_type());
  TORCH_CHECK(hidden.is_contiguous(), "tinyops.fused_experts: hidden must be contiguous");
  TORCH_CHECK(hidden.dim() == 2, "tinyops.fused_experts: hidden must be 2-D (T, H), got ",
              hidden.sizes());
  TORCH_CHECK(w13.scalar_type() == hidden.scalar_type() && w2.scalar_type() == hidden.scalar_type(),
              "tinyops.fused_experts: w13 and w2 must have hidden's dtype");
  TORCH_CHECK(w13.device() == hidden.device() && w2.device() == hidden.device(),
              "tinyops.fused_experts: w13 and w2 must be on hidden's device");
  TORCH_CHECK(w13.is_contiguous() && w2.is_contiguous(),
              "tinyops.fused_experts: w13 and w2 must be contiguous");
  TORCH_CHECK(w13.dim() == 3, "tinyops.fused_experts: w13 must be 3-D (E, 2*I, H), got ",
              w13.sizes());
  TORCH_CHECK(w2.dim() == 3, "tinyops.fused_experts: w2 must be 3-D (E, H, I), got ", w2.sizes());
  const int64_t T = hidden.size(0);
  const int64_t H = hidden.size(1);
  const int64_t E = w13.size(0);
  const int64_t N13 = w13.size(1);
  TORCH_CHECK(E >= 1, "tinyops.fused_experts: w13 must have at least one expert");
  TORCH_CHECK(N13 % 2 == 0, "tinyops.fused_experts: w13.size(1) must be even (2*I), got ", N13);
  const int64_t I = N13 / 2;
  TORCH_CHECK(w13.size(2) == H, "tinyops.fused_experts: w13.size(2) (", w13.size(2),
              ") must match hidden.size(1) (", H, ")");
  TORCH_CHECK(w2.size(0) == E && w2.size(1) == H && w2.size(2) == I,
              "tinyops.fused_experts: w2 must have shape (", E, ", ", H, ", ", I, "), got ",
              w2.sizes());
  TORCH_CHECK(topk_weights.is_contiguous() && topk_ids.is_contiguous(),
              "tinyops.fused_experts: topk_weights and topk_ids must be contiguous");
  TORCH_CHECK(topk_weights.dim() == 2 && topk_ids.dim() == 2,
              "tinyops.fused_experts: topk_weights and topk_ids must be 2-D (T, K)");
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat,
              "tinyops.fused_experts: topk_weights must be float32, got ",
              topk_weights.scalar_type());
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt || topk_ids.scalar_type() == at::kLong,
              "tinyops.fused_experts: topk_ids must be int32 or int64, got ",
              topk_ids.scalar_type());
  TORCH_CHECK(topk_weights.device() == hidden.device() && topk_ids.device() == hidden.device(),
              "tinyops.fused_experts: topk_weights and topk_ids must be on hidden's device");
  TORCH_CHECK(topk_weights.size(0) == T && topk_ids.size(0) == T &&
                  topk_ids.size(1) == topk_weights.size(1),
              "tinyops.fused_experts: topk_weights/topk_ids must have shape (T, K) matching hidden");
  TORCH_CHECK(block_m >= 1, "tinyops.fused_experts: block_m must be >= 1, got ", block_m);
  const int64_t K = topk_weights.size(1);

  auto out = torch::empty({T, H}, hidden.options());
  if (T == 0 || H == 0) {
    return out;
  }
  if (K == 0 || I == 0) {
    out.zero_();
    return out;
  }

  const bool ids64 = topk_ids.scalar_type() == at::kLong;
  if (hidden.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, hidden.scalar_type(), "fused_experts_cpu", [&] {
          FusedExpertsCpu<scalar_t>(hidden.data_ptr<scalar_t>(), w13.data_ptr<scalar_t>(),
                                    w2.data_ptr<scalar_t>(), topk_weights.data_ptr<float>(),
                                    topk_ids.data_ptr(), ids64, out.data_ptr<scalar_t>(), T, H, I,
                                    E, K);
        });
    return out;
  }

  const c10::cuda::CUDAGuard device_guard(hidden.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto [sorted_ids, expert_ids, num_post] = MoeAlignBlockSize(topk_ids, E, block_m);
  const int64_t P = sorted_ids.numel();
  const int64_t num_blocks = expert_ids.numel();
  auto act = torch::empty({P, I}, hidden.options());
  auto acc = torch::zeros({T, H}, hidden.options().dtype(at::kFloat));
  const bool sids64 = sorted_ids.scalar_type() == at::kLong;
  const bool eids64 = expert_ids.scalar_type() == at::kLong;
  const bool nr64 = num_post.scalar_type() == at::kLong;

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, hidden.scalar_type(), "fused_experts_cuda", [&] {
        if constexpr (!std::is_same_v<scalar_t, double>) {
          LaunchFusedExpertsGateUp<scalar_t>(
              hidden.data_ptr<scalar_t>(), w13.data_ptr<scalar_t>(), sorted_ids.data_ptr(),
              sids64, expert_ids.data_ptr(), eids64, num_post.data_ptr(), nr64,
              act.data_ptr<scalar_t>(), T, H, I, E, K, P, num_blocks, block_m, stream);
          LaunchFusedExpertsDown<scalar_t>(
              act.data_ptr<scalar_t>(), w2.data_ptr<scalar_t>(), sorted_ids.data_ptr(), sids64,
              expert_ids.data_ptr(), eids64, num_post.data_ptr(), nr64,
              topk_weights.data_ptr<float>(), acc.data_ptr<float>(), T, H, I, E, K, P, num_blocks,
              block_m, stream);
          FusedExpertsCastKernel<scalar_t><<<NumBlocks(T * H), kThreadsPerBlock, 0, stream>>>(
              acc.data_ptr<float>(), out.data_ptr<scalar_t>(), T * H);
          TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
        }
      });
  return out;
}

}  // namespace tinyops
