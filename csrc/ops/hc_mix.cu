/*!
 * \file tinyops/ops/hc_mix.cu
 * \brief Qwen4 mHC low-rank mix: down -> silu(/hc) -> up -> sigmoid -> stream average.
 *
 * Inputs:
 *   x      : (..., K) with K = hc * hs (e.g. hc=4 streams of hidden=2560)
 *   w_down : (L, K)  (nn.Linear weight for K -> L, L = hc_lowrank e.g. 320)
 *   w_up   : (K, L)  (nn.Linear weight for L -> K)
 * Output:
 *   y      : (..., hs)
 *
 * Math (matches sglang's ``_mix_compute`` / fused_hc_mix):
 *   a   = (x @ w_down^T) / hc                    # fp32 accumulation
 *   t   = cast(silu(a))                          # rounded to x's dtype
 *   g   = sigmoid(t @ w_up^T)                    # fp32 accumulation, (..., hc, hs)
 *   y   = mean_hc(g * x.reshape(..., hc, hs))    # fp32, rounded once to x's dtype
 *
 * CUDA implementation: two fused GEMM kernels (down + silu, up + sigmoid + mix).
 * float16 / bfloat16 use Tensor Core ``mma.sync.m16n8k16`` with fp32
 * accumulation (BN = 64 j-columns, BK = 32, BM = 16 for decode and 64 for
 * prefill; double-buffered shared memory with register prefetch, vectorized
 * 16-byte loads when the k dimension is a multiple of 32 and aligned; the down
 * GEMM adds split-K with a fused reduce when the output grid is too small to
 * fill the GPU). float32 uses tiled SIMT GEMM kernels.
 */
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "tinyops/awq.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

constexpr int kThreads = 128;
constexpr int kBN = 64;
constexpr int kBK = 32;
// Row stride (in 4-byte words) of the shared-memory A / B tiles: BK = 32
// 16-bit elements = 16 words plus 4 words of padding, conflict free for the
// ldmatrix fragment pattern (same layout as linear_w4a16).
constexpr int kStrideWords = 20;

__device__ __forceinline__ float SigmoidF(float v) { return 1.0f / (1.0f + expf(-v)); }

__device__ __forceinline__ bool IsAligned16Dev(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline float SigmoidHost(float v) { return 1.0f / (1.0f + std::exp(-v)); }

// Unpack two consecutive 16-bit values stored in one 32-bit word to float2.
template <typename T>
__device__ __forceinline__ float2 UnpackPair(uint32_t raw);

template <>
__device__ __forceinline__ float2 UnpackPair<at::Half>(uint32_t raw) {
  return __half22float2(*reinterpret_cast<const __half2*>(&raw));
}

template <>
__device__ __forceinline__ float2 UnpackPair<at::BFloat16>(uint32_t raw) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
}

// Load two consecutive 16-bit elements at row[k], row[k + 1], zero-padding
// past ``K`` and falling back to scalar loads when not 4-byte aligned.
template <typename T>
__device__ __forceinline__ uint32_t LoadPairBitsChecked(const T* row, int64_t k, int64_t K) {
  if (k >= K) {
    return 0u;
  }
  if (k + 1 < K && (reinterpret_cast<uintptr_t>(row + k) & 3u) == 0u) {
    return *reinterpret_cast<const uint32_t*>(row + k);
  }
  const uint32_t lo = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(row + k));
  const uint32_t hi = k + 1 < K
                          ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(row + k + 1))
                          : 0u;
  return lo | (hi << 16);
}

// Load two consecutive values of x as floats (second is 0 past ``remaining``).
template <typename T>
__device__ __forceinline__ void LoadPairFloatChecked(const T* p, int64_t remaining, float* v0,
                                                     float* v1) {
  if (remaining >= 2 && (reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
    const float2 f = UnpackPair<T>(*reinterpret_cast<const uint32_t*>(p));
    *v0 = f.x;
    *v1 = f.y;
  } else {
    *v0 = static_cast<float>(p[0]);
    *v1 = remaining >= 2 ? static_cast<float>(p[1]) : 0.0f;
  }
}

// Store two consecutive 16-bit outputs at row[col], row[col + 1] (only the
// first when col + 1 >= N), using the vector store only when 4-byte aligned.
template <typename T>
__device__ __forceinline__ void StorePairChecked(T* row, int64_t col, int64_t N, float v0,
                                                 float v1) {
  if (col + 1 < N && (reinterpret_cast<uintptr_t>(row + col) & 3u) == 0u) {
    StoreOut2<T>(row + col, v0, v1);
  } else {
    row[col] = static_cast<T>(v0);
    if (col + 1 < N) {
      row[col + 1] = static_cast<T>(v1);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: stage 1 (down GEMM + silu(/hc)) Tensor Core kernel
// ---------------------------------------------------------------------------
template <typename T, int BM>
__global__ void HcMixDownKernel(const T* __restrict__ x, const T* __restrict__ w_down,
                                T* __restrict__ t, float* __restrict__ partial, int64_t M,
                                int64_t N, int64_t K, float inv_hc) {
  constexpr int kWarpsM = BM / 16;
  constexpr int kWarpsN = 4 / kWarpsM;
  constexpr int kNTiles = kBN / kWarpsN / 8;
  constexpr int kAIters = (BM * 4 + kThreads - 1) / kThreads;  // uint4 per thread (fast path)
  constexpr int kAIter = (BM * (kBK / 2)) / kThreads;         // words per thread (slow path)

  __shared__ __align__(16) uint32_t sA[2][BM * kStrideWords];
  __shared__ __align__(16) uint32_t sB[2][kBN * kStrideWords];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBN;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;

  const int z = static_cast<int>(blockIdx.z);
  const int split = static_cast<int>(gridDim.z);
  const int64_t k_tiles_all = (K + kBK - 1) / kBK;
  const int64_t k_begin = (k_tiles_all * z / split) * kBK;
  const int64_t k_end_raw = (k_tiles_all * (z + 1) / split) * kBK;
  const int64_t k_end = k_end_raw < K ? k_end_raw : K;

  const int row_a = warp_m * 16 + (lane & 15);
  const int col_a = (lane >> 4) * 4;
  const int row_b = warp_n * kNTiles * 8 + (lane & 7);
  const int col_b = (lane & 8) ? 4 : 0;

  const int r_b = tid & (kBN - 1);
  const int kh = tid >> 6;
  const int64_t gn = n0 + r_b;
  const bool b_valid = gn < N;
  const T* wrow = b_valid ? (w_down + gn * K) : nullptr;

  float acc[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[nt][i] = 0.0f;
    }
  }

  auto mma_tile = [&](int buf) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      LdMatrixX4(a, &sA[buf][row_a * kStrideWords + ks * 8 + col_a]);
      uint32_t b[2];
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        LdMatrixX2(b, &sB[buf][(row_b + nt * 8) * kStrideWords + ks * 8 + col_b]);
        MmaF16<T>::Run(acc[nt], a, b);
      }
    }
  };

  const bool fast = ((K & (kBK - 1)) == 0) && IsAligned16Dev(x) && IsAligned16Dev(w_down);
  if (fast) {
    struct TileRegs {
      uint4 a[kAIters];
      uint4 b[2];
    };
    auto load_tile = [&](int64_t k0, TileRegs& rg) {
#pragma unroll
      for (int it = 0; it < kAIters; ++it) {
        const int idx = tid + it * kThreads;
        if (idx < BM * 4) {
          const int ra = idx >> 2;
          const int cq = idx & 3;
          const int64_t gm = m0 + ra;
          rg.a[it] = gm < M ? *reinterpret_cast<const uint4*>(x + gm * K + k0 + cq * 8)
                            : make_uint4(0u, 0u, 0u, 0u);
        } else {
          rg.a[it] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      if (b_valid) {
        const uint4* p = reinterpret_cast<const uint4*>(wrow + k0 + kh * 16);
        rg.b[0] = p[0];
        rg.b[1] = p[1];
      } else {
        rg.b[0] = make_uint4(0u, 0u, 0u, 0u);
        rg.b[1] = make_uint4(0u, 0u, 0u, 0u);
      }
    };
    auto store_tile = [&](int buf, const TileRegs& rg) {
#pragma unroll
      for (int it = 0; it < kAIters; ++it) {
        const int idx = tid + it * kThreads;
        if (idx < BM * 4) {
          const int ra = idx >> 2;
          const int cq = idx & 3;
          uint32_t* dst = &sA[buf][ra * kStrideWords + cq * 4];
          dst[0] = rg.a[it].x;
          dst[1] = rg.a[it].y;
          dst[2] = rg.a[it].z;
          dst[3] = rg.a[it].w;
        }
      }
      uint32_t* dst = &sB[buf][r_b * kStrideWords + kh * 8];
      dst[0] = rg.b[0].x;
      dst[1] = rg.b[0].y;
      dst[2] = rg.b[0].z;
      dst[3] = rg.b[0].w;
      dst[4] = rg.b[1].x;
      dst[5] = rg.b[1].y;
      dst[6] = rg.b[1].z;
      dst[7] = rg.b[1].w;
    };
    TileRegs rg;
    load_tile(k_begin, rg);
    int buf = 0;
    for (int64_t k0 = k_begin; k0 < k_end; k0 += kBK) {
      store_tile(buf, rg);
      __syncthreads();
      if (k0 + kBK < k_end) {
        load_tile(k0 + kBK, rg);
      }
      mma_tile(buf);
      __syncthreads();
      buf ^= 1;
    }
  } else {
    for (int64_t k0 = k_begin; k0 < k_end; k0 += kBK) {
#pragma unroll
      for (int it = 0; it < kAIter; ++it) {
        const int idx = tid + it * kThreads;
        const int ra = idx >> 4;
        const int cw = idx & 15;
        const int64_t gm = m0 + ra;
        const int64_t gk = k0 + cw * 2;
        sA[0][ra * kStrideWords + cw] = gm < M ? LoadPairBitsChecked<T>(x + gm * K, gk, K) : 0u;
      }
      if (b_valid) {
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          const int64_t gk = k0 + kh * 16 + w * 2;
          sB[0][r_b * kStrideWords + kh * 8 + w] = LoadPairBitsChecked<T>(wrow, gk, K);
        }
      } else {
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          sB[0][r_b * kStrideWords + kh * 8 + w] = 0u;
        }
      }
      __syncthreads();
      mma_tile(0);
      __syncthreads();
    }
  }

  const int64_t row_base = m0 + warp_m * 16;
  const int64_t col_base = n0 + warp_n * kNTiles * 8;
  const int64_t r0 = row_base + group_id;
  const int64_t r1 = r0 + 8;
  if (partial != nullptr) {
    float* pbase = partial + static_cast<int64_t>(z) * M * N;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int64_t col = col_base + nt * 8 + tid_in_group * 2;
      if (col >= N) {
        continue;
      }
      if (r0 < M) {
        pbase[r0 * N + col] = acc[nt][0];
        if (col + 1 < N) {
          pbase[r0 * N + col + 1] = acc[nt][1];
        }
      }
      if (r1 < M) {
        pbase[r1 * N + col] = acc[nt][2];
        if (col + 1 < N) {
          pbase[r1 * N + col + 1] = acc[nt][3];
        }
      }
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int64_t col = col_base + nt * 8 + tid_in_group * 2;
      if (col >= N) {
        continue;
      }
      const float a0 = acc[nt][0] * inv_hc;
      const float a1 = acc[nt][1] * inv_hc;
      const float a2 = acc[nt][2] * inv_hc;
      const float a3 = acc[nt][3] * inv_hc;
      if (r0 < M) {
        StorePairChecked<T>(t + r0 * N, col, N, a0 * SigmoidF(a0), a1 * SigmoidF(a1));
      }
      if (r1 < M) {
        StorePairChecked<T>(t + r1 * N, col, N, a2 * SigmoidF(a2), a3 * SigmoidF(a3));
      }
    }
  }
}

// Split-K reduction for stage 1: sum fp32 partials, apply silu(acc / hc), round.
template <typename T>
__global__ void HcMixDownReduceKernel(const float* __restrict__ partial, int split, int64_t total,
                                      float inv_hc, T* __restrict__ t) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    float acc = 0.0f;
    for (int s = 0; s < split; ++s) {
      acc += partial[static_cast<int64_t>(s) * total + idx];
    }
    const float a = acc * inv_hc;
    t[idx] = static_cast<T>(a * SigmoidF(a));
  }
}

// ---------------------------------------------------------------------------
// CUDA: stage 2 (up GEMM + sigmoid + stream average) Tensor Core kernel
// ---------------------------------------------------------------------------
// Output column j in [0, hs) receives hc gate GEMMs: for group g the weight
// rows are w_up[g * hs + j, :]. The kernel loops g = 0..hc-1, accumulating one
// fp32 GEMM per group, then folds sigmoid(acc) * x_g into ``comb`` in registers
// so the (M, hc * hs) gate matrix is never materialized. ``BN`` is a template
// parameter so small batches can use a narrower N tile (more blocks) to keep
// the GPU busy.
template <typename T, int BM, int BN, bool kSplitGroups>
__global__ void HcMixUpKernel(const T* __restrict__ t, const T* __restrict__ w_up,
                              const T* __restrict__ x, T* __restrict__ out,
                              float* __restrict__ up_partial, int64_t M, int64_t L, int64_t K,
                              int64_t hs, int64_t hc, float inv_hc) {
  constexpr int kWarpsM = BM / 16;
  constexpr int kWarpsN = 4 / kWarpsM;
  constexpr int kNTiles = BN / kWarpsN / 8;
  constexpr int kAIters = (BM * 4 + kThreads - 1) / kThreads;
  constexpr int kAIter = (BM * (kBK / 2)) / kThreads;
  constexpr int kThreadsPerRow = kThreads / BN;
  constexpr int kBVec = (BN * kBK) / (kThreads * 8);  // uint4 loads per thread per k-tile
  constexpr int kBWords = (kBK / 2) / kThreadsPerRow;  // 32-bit words per thread per k-tile

  __shared__ __align__(16) uint32_t sA[2][BM * kStrideWords];
  __shared__ __align__(16) uint32_t sB[2][BN * kStrideWords];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  // blockIdx.x sweeps M so concurrent blocks share the same w_up j-tile in L2.
  const int64_t m0 = static_cast<int64_t>(blockIdx.x) * BM;
  const int64_t j0 = static_cast<int64_t>(blockIdx.y) * BN;

  const int row_a = warp_m * 16 + (lane & 15);
  const int col_a = (lane >> 4) * 4;
  const int row_b = warp_n * kNTiles * 8 + (lane & 7);
  const int col_b = (lane & 8) ? 4 : 0;

  const int r_b = tid & (BN - 1);
  const int kh = tid / BN;
  const int64_t jj = j0 + r_b;
  const bool b_valid = jj < hs;

  const int64_t row_base = m0 + warp_m * 16;
  const int64_t col_base = j0 + warp_n * kNTiles * 8;
  const int64_t r0 = row_base + group_id;
  const int64_t r1 = r0 + 8;

  float comb[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      comb[nt][i] = 0.0f;
    }
  }

  const bool fast = ((L & (kBK - 1)) == 0) && IsAligned16Dev(t) && IsAligned16Dev(w_up);
  const int64_t g_begin = kSplitGroups ? static_cast<int64_t>(blockIdx.z) : 0;
  const int64_t g_end = kSplitGroups ? g_begin + 1 : hc;

  float acc[kNTiles][4];
  for (int64_t g = g_begin; g < g_end; ++g) {
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[nt][i] = 0.0f;
      }
    }
    const T* wrow = b_valid ? (w_up + (g * hs + jj) * L) : nullptr;

    auto mma_tile = [&](int buf) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t a[4];
        LdMatrixX4(a, &sA[buf][row_a * kStrideWords + ks * 8 + col_a]);
        uint32_t b[2];
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
          LdMatrixX2(b, &sB[buf][(row_b + nt * 8) * kStrideWords + ks * 8 + col_b]);
          MmaF16<T>::Run(acc[nt], a, b);
        }
      }
    };

    if (fast) {
      struct TileRegs {
        uint4 a[kAIters];
        uint4 b[kBVec];
      };
      auto load_tile = [&](int64_t k0, TileRegs& rg) {
#pragma unroll
        for (int it = 0; it < kAIters; ++it) {
          const int idx = tid + it * kThreads;
          if (idx < BM * 4) {
            const int ra = idx >> 2;
            const int cq = idx & 3;
            const int64_t gm = m0 + ra;
            rg.a[it] = gm < M ? *reinterpret_cast<const uint4*>(t + gm * L + k0 + cq * 8)
                              : make_uint4(0u, 0u, 0u, 0u);
          } else {
            rg.a[it] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        if (b_valid) {
          const uint4* p = reinterpret_cast<const uint4*>(wrow + k0 + kh * (kBVec * 8));
#pragma unroll
          for (int u = 0; u < kBVec; ++u) {
            rg.b[u] = p[u];
          }
        } else {
#pragma unroll
          for (int u = 0; u < kBVec; ++u) {
            rg.b[u] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      };
      auto store_tile = [&](int buf, const TileRegs& rg) {
#pragma unroll
        for (int it = 0; it < kAIters; ++it) {
          const int idx = tid + it * kThreads;
          if (idx < BM * 4) {
            const int ra = idx >> 2;
            const int cq = idx & 3;
            uint32_t* dst = &sA[buf][ra * kStrideWords + cq * 4];
            dst[0] = rg.a[it].x;
            dst[1] = rg.a[it].y;
            dst[2] = rg.a[it].z;
            dst[3] = rg.a[it].w;
          }
        }
        uint32_t* dst = &sB[buf][r_b * kStrideWords + kh * (kBVec * 4)];
#pragma unroll
        for (int u = 0; u < kBVec; ++u) {
          dst[u * 4 + 0] = rg.b[u].x;
          dst[u * 4 + 1] = rg.b[u].y;
          dst[u * 4 + 2] = rg.b[u].z;
          dst[u * 4 + 3] = rg.b[u].w;
        }
      };
      TileRegs rg;
      load_tile(0, rg);
      int buf = 0;
      for (int64_t k0 = 0; k0 < L; k0 += kBK) {
        store_tile(buf, rg);
        __syncthreads();
        if (k0 + kBK < L) {
          load_tile(k0 + kBK, rg);
        }
        mma_tile(buf);
        __syncthreads();
        buf ^= 1;
      }
    } else {
      for (int64_t k0 = 0; k0 < L; k0 += kBK) {
#pragma unroll
        for (int it = 0; it < kAIter; ++it) {
          const int idx = tid + it * kThreads;
          const int ra = idx >> 4;
          const int cw = idx & 15;
          const int64_t gm = m0 + ra;
          const int64_t gk = k0 + cw * 2;
          sA[0][ra * kStrideWords + cw] = gm < M ? LoadPairBitsChecked<T>(t + gm * L, gk, L) : 0u;
        }
        if (b_valid) {
#pragma unroll
          for (int w = 0; w < kBWords; ++w) {
            const int64_t gk = k0 + kh * (kBWords * 2) + w * 2;
            sB[0][r_b * kStrideWords + kh * kBWords + w] = LoadPairBitsChecked<T>(wrow, gk, L);
          }
        } else {
#pragma unroll
          for (int w = 0; w < kBWords; ++w) {
            sB[0][r_b * kStrideWords + kh * kBWords + w] = 0u;
          }
        }
        __syncthreads();
        mma_tile(0);
        __syncthreads();
      }
    }

    // ---- Fold sigmoid(acc) * x_g into comb ----
    const int64_t xoff_g = g * hs;
    if constexpr (!kSplitGroups) {
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        const int64_t col = col_base + nt * 8 + tid_in_group * 2;
        if (col >= hs) {
          continue;
        }
        if (r0 < M) {
          float xv0;
          float xv1;
          LoadPairFloatChecked<T>(x + r0 * K + xoff_g + col, hs - col, &xv0, &xv1);
          comb[nt][0] += SigmoidF(acc[nt][0]) * xv0;
          comb[nt][1] += SigmoidF(acc[nt][1]) * xv1;
        }
        if (r1 < M) {
          float xv0;
          float xv1;
          LoadPairFloatChecked<T>(x + r1 * K + xoff_g + col, hs - col, &xv0, &xv1);
          comb[nt][2] += SigmoidF(acc[nt][2]) * xv0;
          comb[nt][3] += SigmoidF(acc[nt][3]) * xv1;
        }
      }
    }
  }

  if constexpr (kSplitGroups) {
    // ---- Split-group epilogue: write this group's fp32 contribution ----
    const int64_t g = g_begin;
    const int64_t xoff_g = g * hs;
    float* pbase = up_partial + g * M * hs;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int64_t col = col_base + nt * 8 + tid_in_group * 2;
      if (col >= hs) {
        continue;
      }
      if (r0 < M) {
        float xv0;
        float xv1;
        LoadPairFloatChecked<T>(x + r0 * K + xoff_g + col, hs - col, &xv0, &xv1);
        pbase[r0 * hs + col] = SigmoidF(acc[nt][0]) * xv0;
        if (col + 1 < hs) {
          pbase[r0 * hs + col + 1] = SigmoidF(acc[nt][1]) * xv1;
        }
      }
      if (r1 < M) {
        float xv0;
        float xv1;
        LoadPairFloatChecked<T>(x + r1 * K + xoff_g + col, hs - col, &xv0, &xv1);
        pbase[r1 * hs + col] = SigmoidF(acc[nt][2]) * xv0;
        if (col + 1 < hs) {
          pbase[r1 * hs + col + 1] = SigmoidF(acc[nt][3]) * xv1;
        }
      }
    }
    return;
  }

  // ---- Epilogue: average over hc, round once to T ----
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int64_t col = col_base + nt * 8 + tid_in_group * 2;
    if (col >= hs) {
      continue;
    }
    if (r0 < M) {
      StorePairChecked<T>(out + r0 * hs, col, hs, comb[nt][0] * inv_hc, comb[nt][1] * inv_hc);
    }
    if (r1 < M) {
      StorePairChecked<T>(out + r1 * hs, col, hs, comb[nt][2] * inv_hc, comb[nt][3] * inv_hc);
    }
  }
}

template <typename T>
__global__ void HcMixUpReduceKernel(const float* __restrict__ partial, int64_t total, int64_t hc,
                                    float inv_hc, T* __restrict__ out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  float acc = 0.0f;
  for (int64_t g = 0; g < hc; ++g) {
    acc += partial[g * total + idx];
  }
  out[idx] = static_cast<T>(acc * inv_hc);
}

// ---------------------------------------------------------------------------
// CUDA: decode GEMV fast path (M == 1, 16-bit dtypes)
// ---------------------------------------------------------------------------
// One warp per down output (K = hc * hs dot product) and one warp per up output
// j (hc dot products of length L). x / t vectors are staged in shared memory so
// every warp in a block reuses them; weights are read once in 16-byte vectors.
template <typename T, int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
HcMixDownGemvKernel(const T* __restrict__ x, const T* __restrict__ w_down, T* __restrict__ t,
                    int64_t N, int64_t K, float inv_hc) {
  extern __shared__ __align__(16) unsigned char smem[];
  uint4* x_shared = reinterpret_cast<uint4*>(smem);
  const int64_t xvec = (K * static_cast<int64_t>(sizeof(T))) >> 4;
  const uint4* x_vec = reinterpret_cast<const uint4*>(x);
  for (int64_t i = threadIdx.x; i < xvec; i += kWarps * 32) {
    x_shared[i] = x_vec[i];
  }
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t l = static_cast<int64_t>(blockIdx.x) * kWarps + warp;
  if (l >= N) {
    return;
  }
  const uint4* wrow = reinterpret_cast<const uint4*>(w_down + l * K);
  float acc = 0.0f;
  for (int64_t i = lane; i < xvec; i += 32) {
    const uint4 wv = wrow[i];
    const uint4 xv = x_shared[i];
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(&wv);
    const uint32_t* xp = reinterpret_cast<const uint32_t*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 wf = UnpackPair<T>(wp[j]);
      const float2 xf = UnpackPair<T>(xp[j]);
      acc = fmaf(wf.x, xf.x, acc);
      acc = fmaf(wf.y, xf.y, acc);
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, offset);
  }
  if (lane == 0) {
    const float a = acc * inv_hc;
    t[l] = static_cast<T>(a * SigmoidF(a));
  }
}

template <typename T, int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
HcMixUpGemvKernel(const T* __restrict__ t, const T* __restrict__ w_up, const T* __restrict__ x,
                  T* __restrict__ out, int64_t L, int64_t hs, int64_t hc, float inv_hc) {
  extern __shared__ __align__(16) unsigned char smem[];
  uint4* t_shared = reinterpret_cast<uint4*>(smem);
  const int64_t tvec = (L * static_cast<int64_t>(sizeof(T))) >> 4;
  const uint4* t_vec = reinterpret_cast<const uint4*>(t);
  for (int64_t i = threadIdx.x; i < tvec; i += kWarps * 32) {
    t_shared[i] = t_vec[i];
  }
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t j = static_cast<int64_t>(blockIdx.x) * kWarps + warp;
  if (j >= hs) {
    return;
  }
  float comb = 0.0f;
  for (int64_t g = 0; g < hc; ++g) {
    const uint4* wrow = reinterpret_cast<const uint4*>(w_up + (g * hs + j) * L);
    float acc = 0.0f;
    for (int64_t i = lane; i < tvec; i += 32) {
      const uint4 wv = wrow[i];
      const uint4 tv = t_shared[i];
      const uint32_t* wp = reinterpret_cast<const uint32_t*>(&wv);
      const uint32_t* tp = reinterpret_cast<const uint32_t*>(&tv);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 wf = UnpackPair<T>(wp[q]);
        const float2 tf = UnpackPair<T>(tp[q]);
        acc = fmaf(wf.x, tf.x, acc);
        acc = fmaf(wf.y, tf.y, acc);
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
      const float xv = static_cast<float>(x[g * hs + j]);
      comb += SigmoidF(acc) * xv;
    }
  }
  if (lane == 0) {
    out[j] = static_cast<T>(comb * inv_hc);
  }
}

template <typename T>
bool TryLaunchHcMixGemvCuda(const T* x, const T* w_down, const T* w_up, T* out, T* t_buf,
                            int64_t M, int64_t K, int64_t L, int64_t hs, int64_t hc,
                            cudaStream_t stream) {
  if (M != 1 || (K & 15) != 0 || (L & 7) != 0) {
    return false;
  }
  const size_t x_smem = static_cast<size_t>(K) * sizeof(T);
  const size_t t_smem = static_cast<size_t>(L) * sizeof(T);
  if (x_smem > 48 * 1024 || t_smem > 48 * 1024) {
    return false;
  }
  if (!IsAligned16(x) || !IsAligned16(w_down) || !IsAligned16(w_up) || !IsAligned16(out) ||
      !IsAligned16(t_buf)) {
    return false;
  }
  constexpr int kWarps = 4;
  constexpr int kBlock = kWarps * 32;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const unsigned int down_blocks = static_cast<unsigned int>(CeilDiv(L, kWarps));
  HcMixDownGemvKernel<T, kWarps><<<down_blocks, kBlock, x_smem, stream>>>(x, w_down, t_buf, L, K,
                                                                        inv_hc);
  const unsigned int up_blocks = static_cast<unsigned int>(CeilDiv(hs, kWarps));
  HcMixUpGemvKernel<T, kWarps><<<up_blocks, kBlock, t_smem, stream>>>(t_buf, w_up, x, out, L, hs,
                                                                     hc, inv_hc);
  return true;
}

__global__ void __launch_bounds__(128)
HcMixDownGemvF32Kernel(const float* __restrict__ x, const float* __restrict__ w_down,
                       float* __restrict__ t, int64_t N, int64_t K, float inv_hc) {
  extern __shared__ __align__(16) unsigned char smem[];
  float4* x_shared = reinterpret_cast<float4*>(smem);
  const int64_t xvec = K / 4;
  const float4* x_vec = reinterpret_cast<const float4*>(x);
  for (int64_t i = threadIdx.x; i < xvec; i += 128) {
    x_shared[i] = x_vec[i];
  }
  __syncthreads();
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t l = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  if (l >= N) {
    return;
  }
  const float4* wrow = reinterpret_cast<const float4*>(w_down + l * K);
  float acc = 0.0f;
  for (int64_t i = lane; i < xvec; i += 32) {
    const float4 wv = wrow[i];
    const float4 xv = x_shared[i];
    acc = fmaf(wv.x, xv.x, acc);
    acc = fmaf(wv.y, xv.y, acc);
    acc = fmaf(wv.z, xv.z, acc);
    acc = fmaf(wv.w, xv.w, acc);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, offset);
  }
  if (lane == 0) {
    const float a = acc * inv_hc;
    t[l] = a * SigmoidF(a);
  }
}

__global__ void __launch_bounds__(128)
HcMixUpGemvF32Kernel(const float* __restrict__ t, const float* __restrict__ w_up,
                     const float* __restrict__ x, float* __restrict__ out, int64_t L, int64_t hs,
                     int64_t hc, float inv_hc) {
  extern __shared__ __align__(16) unsigned char smem[];
  float4* t_shared = reinterpret_cast<float4*>(smem);
  const int64_t tvec = L / 4;
  const float4* t_vec = reinterpret_cast<const float4*>(t);
  for (int64_t i = threadIdx.x; i < tvec; i += 128) {
    t_shared[i] = t_vec[i];
  }
  __syncthreads();
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t j = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  if (j >= hs) {
    return;
  }
  float comb = 0.0f;
  for (int64_t g = 0; g < hc; ++g) {
    const float4* wrow = reinterpret_cast<const float4*>(w_up + (g * hs + j) * L);
    float acc = 0.0f;
    for (int64_t i = lane; i < tvec; i += 32) {
      const float4 wv = wrow[i];
      const float4 tv = t_shared[i];
      acc = fmaf(wv.x, tv.x, acc);
      acc = fmaf(wv.y, tv.y, acc);
      acc = fmaf(wv.z, tv.z, acc);
      acc = fmaf(wv.w, tv.w, acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
      comb += SigmoidF(acc) * x[g * hs + j];
    }
  }
  if (lane == 0) {
    out[j] = comb * inv_hc;
  }
}

bool TryLaunchHcMixF32GemvCuda(const float* x, const float* w_down, const float* w_up, float* out,
                               float* t_buf, int64_t M, int64_t K, int64_t L, int64_t hs,
                               int64_t hc, cudaStream_t stream) {
  if (M != 1 || (K & 3) != 0 || (L & 3) != 0) {
    return false;
  }
  const size_t x_smem = static_cast<size_t>(K) * sizeof(float);
  const size_t t_smem = static_cast<size_t>(L) * sizeof(float);
  if (x_smem > 48 * 1024 || t_smem > 48 * 1024) {
    return false;
  }
  if (!IsAligned16(x) || !IsAligned16(w_down) || !IsAligned16(w_up) || !IsAligned16(out) ||
      !IsAligned16(t_buf)) {
    return false;
  }
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const unsigned int down_blocks = static_cast<unsigned int>(CeilDiv(L, 4));
  HcMixDownGemvF32Kernel<<<down_blocks, 128, x_smem, stream>>>(x, w_down, t_buf, L, K, inv_hc);
  const unsigned int up_blocks = static_cast<unsigned int>(CeilDiv(hs, 4));
  HcMixUpGemvF32Kernel<<<up_blocks, 128, t_smem, stream>>>(t_buf, w_up, x, out, L, hs, hc,
                                                           inv_hc);
  return true;
}

// ---------------------------------------------------------------------------
// cp.async helpers (sm_80+): 16-byte global -> shared copies with a predicate
// that zero-fills the destination instead of reading memory.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void HcMixCpAsync16(void* smem, const void* gmem, bool pred) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int src_size = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr), "l"(gmem),
               "r"(src_size));
}

__device__ __forceinline__ void HcMixCpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void HcMixCpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// ---------------------------------------------------------------------------
// CUDA: float32 tiled SIMT kernels (256 threads, BM x 64 tile, 4 columns per
// thread; BM = 16 for small batches and BM = 64 otherwise)
// ---------------------------------------------------------------------------
template <int BM>
__global__ void HcMixDownF32Kernel(const float* __restrict__ x, const float* __restrict__ w_down,
                                   float* __restrict__ t, float* __restrict__ partial, int64_t M,
                                   int64_t N, int64_t K, float inv_hc) {
  constexpr int BN = 64;
  constexpr int BK = 16;
  constexpr int kRowsPerThread = BM / 16;
  __shared__ float sA[BM][BK + 1];
  __shared__ float sB[BN][BK + 1];
  const int tx = threadIdx.x & 15;
  const int ty = threadIdx.x >> 4;
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * BN;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
  const int z = static_cast<int>(blockIdx.z);
  const int split = static_cast<int>(gridDim.z);
  const int64_t k_tiles_all = (K + BK - 1) / BK;
  const int64_t k_begin = (k_tiles_all * z / split) * BK;
  const int64_t k_end_raw = (k_tiles_all * (z + 1) / split) * BK;
  const int64_t k_end = k_end_raw < K ? k_end_raw : K;

  float acc[kRowsPerThread][4] = {};

  for (int64_t k0 = k_begin; k0 < k_end; k0 += BK) {
#pragma unroll
    for (int it = 0; it < kRowsPerThread; ++it) {
      const int idx = threadIdx.x + it * 256;
      const int ra = idx >> 4;
      const int ca = idx & 15;
      const int64_t gk = k0 + ca;
      const int64_t gm = m0 + ra;
      sA[ra][ca] = (gm < M && gk < K) ? x[gm * K + gk] : 0.0f;
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = threadIdx.x + it * 256;
      const int rn = idx >> 4;
      const int cn = idx & 15;
      const int64_t gk = k0 + cn;
      const int64_t gn = n0 + rn;
      sB[rn][cn] = (gn < N && gk < K) ? w_down[gn * K + gk] : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float a[kRowsPerThread];
      float b[4];
#pragma unroll
      for (int i = 0; i < kRowsPerThread; ++i) {
        a[i] = sA[ty * kRowsPerThread + i][kk];
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        b[j] = sB[tx * 4 + j][kk];
      }
#pragma unroll
      for (int i = 0; i < kRowsPerThread; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[i][j] += a[i] * b[j];
        }
      }
    }
    __syncthreads();
  }

  if (partial != nullptr) {
    float* pbase = partial + static_cast<int64_t>(z) * M * N;
#pragma unroll
    for (int i = 0; i < kRowsPerThread; ++i) {
      const int64_t gm = m0 + ty * kRowsPerThread + i;
      if (gm >= M) {
        continue;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int64_t gn = n0 + tx * 4 + j;
        if (gn >= N) {
          continue;
        }
        pbase[gm * N + gn] = acc[i][j];
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < kRowsPerThread; ++i) {
      const int64_t gm = m0 + ty * kRowsPerThread + i;
      if (gm >= M) {
        continue;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int64_t gn = n0 + tx * 4 + j;
        if (gn >= N) {
          continue;
        }
        const float a = acc[i][j] * inv_hc;
        t[gm * N + gn] = a * SigmoidF(a);
      }
    }
  }
}

template <int BM, bool kSplitGroups>
__global__ void HcMixUpF32Kernel(const float* __restrict__ t, const float* __restrict__ w_up,
                                 const float* __restrict__ x, float* __restrict__ out,
                                 float* __restrict__ up_partial, int64_t M, int64_t L, int64_t K,
                                 int64_t hs, int64_t hc, float inv_hc) {
  constexpr int BJ = 64;
  constexpr int BK = 16;
  constexpr int kRowsPerThread = BM / 16;
  __shared__ float sA[BM][BK + 1];
  __shared__ float sB[BJ][BK + 1];
  const int tx = threadIdx.x & 15;
  const int ty = threadIdx.x >> 4;
  const int64_t m0 = static_cast<int64_t>(blockIdx.x) * BM;
  const int64_t j0 = static_cast<int64_t>(blockIdx.y) * BJ;
  float comb[kRowsPerThread][4] = {};
  const int64_t g_begin = kSplitGroups ? static_cast<int64_t>(blockIdx.z) : 0;
  const int64_t g_end = kSplitGroups ? g_begin + 1 : hc;

  for (int64_t g = g_begin; g < g_end; ++g) {
    float acc[kRowsPerThread][4] = {};
    for (int64_t k0 = 0; k0 < L; k0 += BK) {
#pragma unroll
      for (int it = 0; it < kRowsPerThread; ++it) {
        const int idx = threadIdx.x + it * 256;
        const int ra = idx >> 4;
        const int ca = idx & 15;
        const int64_t gk = k0 + ca;
        const int64_t gm = m0 + ra;
        sA[ra][ca] = (gm < M && gk < L) ? t[gm * L + gk] : 0.0f;
      }
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = threadIdx.x + it * 256;
        const int rn = idx >> 4;
        const int cn = idx & 15;
        const int64_t gk = k0 + cn;
        const int64_t jr = j0 + rn;
        sB[rn][cn] = (jr < hs && gk < L) ? w_up[(g * hs + jr) * L + gk] : 0.0f;
      }
      __syncthreads();
#pragma unroll
      for (int kk = 0; kk < BK; ++kk) {
        float a[kRowsPerThread];
        float b[4];
#pragma unroll
        for (int i = 0; i < kRowsPerThread; ++i) {
          a[i] = sA[ty * kRowsPerThread + i][kk];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          b[j] = sB[tx * 4 + j][kk];
        }
#pragma unroll
        for (int i = 0; i < kRowsPerThread; ++i) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            acc[i][j] += a[i] * b[j];
          }
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < kRowsPerThread; ++i) {
      const int64_t gm = m0 + ty * kRowsPerThread + i;
      if (gm >= M) {
        continue;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int64_t jj = j0 + tx * 4 + j;
        if (jj >= hs) {
          continue;
        }
        const float contrib = SigmoidF(acc[i][j]) * x[gm * K + g * hs + jj];
        if constexpr (kSplitGroups) {
          up_partial[(g * M + gm) * hs + jj] = contrib;
        } else {
          comb[i][j] += contrib;
        }
      }
    }
  }

  if constexpr (!kSplitGroups) {
#pragma unroll
    for (int i = 0; i < kRowsPerThread; ++i) {
      const int64_t gm = m0 + ty * kRowsPerThread + i;
      if (gm >= M) {
        continue;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int64_t jj = j0 + tx * 4 + j;
        if (jj >= hs) {
          continue;
        }
        out[gm * hs + jj] = comb[i][j] * inv_hc;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: float32 stage-2 fast kernel (cp.async 4-stage pipeline, float4 shared
// loads, 256 threads, BM x 64 tile, per-thread kTM x 4 register tile). Loops
// over the hc groups inside the block and folds sigmoid(acc) * x into comb so
// the gate matrix is never materialized. Requires L % 4 == 0 and 16B aligned
// t / w_up.
// ---------------------------------------------------------------------------
template <int BM, int BN, int kStages>
__global__ void HcMixUpF32FastKernel(const float* __restrict__ t, const float* __restrict__ w_up,
                                     const float* __restrict__ x, float* __restrict__ out,
                                     int64_t M, int64_t L, int64_t K, int64_t hs, int64_t hc,
                                     float inv_hc) {
  constexpr int BK = 32;
  constexpr int kThreads = 256;
  constexpr int kStride = BK + 4;
  constexpr int kTM = BM / 16;
  constexpr int kMG = BM / kTM;      // 16
  constexpr int kNG = kThreads / kMG;  // 16
  constexpr int kTN = BN / kNG;        // 4
  constexpr int kChunks = BK / 4;      // 8 chunks of 4 floats per row
  constexpr int kAChunks = BM * kChunks;
  constexpr int kBChunks = BN * kChunks;
  constexpr int kAIters = (kAChunks + kThreads - 1) / kThreads;
  constexpr int kBIters = kBChunks / kThreads;

  extern __shared__ __align__(16) uint32_t smem_raw[];
  float* smem = reinterpret_cast<float*>(smem_raw);
  float* sA = smem;
  float* sB = smem + kStages * BM * kStride;

  const int tid = threadIdx.x;
  const int m_g = tid / kNG;
  const int n_g = tid % kNG;
  const int64_t m0 = static_cast<int64_t>(blockIdx.x) * BM;
  const int64_t j0 = static_cast<int64_t>(blockIdx.y) * BN;

  float comb[kTM][kTN];
#pragma unroll
  for (int i = 0; i < kTM; ++i) {
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      comb[i][j] = 0.0f;
    }
  }

  const int64_t k_tiles = (L + BK - 1) / BK;
  for (int64_t g = 0; g < hc; ++g) {
    float acc[kTM][kTN];
#pragma unroll
    for (int i = 0; i < kTM; ++i) {
#pragma unroll
      for (int j = 0; j < kTN; ++j) {
        acc[i][j] = 0.0f;
      }
    }
    auto issue_tile = [&](int64_t k0, int stage) {
      float* sa = &sA[stage * BM * kStride];
      float* sb = &sB[stage * BN * kStride];
#pragma unroll
      for (int it = 0; it < kAIters; ++it) {
        const int idx = tid + it * kThreads;
        if (idx < kAChunks) {
          const int r = idx >> 3;
          const int c4 = idx & 7;
          const int64_t gm = m0 + r;
          const int64_t gk = k0 + c4 * 4;
          HcMixCpAsync16(&sa[r * kStride + c4 * 4], t + gm * L + gk, gm < M && gk < L);
        }
      }
#pragma unroll
      for (int it = 0; it < kBIters; ++it) {
        const int idx = tid + it * kThreads;
        const int r = idx >> 3;
        const int c4 = idx & 7;
        const int64_t jn = j0 + r;
        const int64_t gk = k0 + c4 * 4;
        HcMixCpAsync16(&sb[r * kStride + c4 * 4], w_up + (g * hs + jn) * L + gk,
                       jn < hs && gk < L);
      }
    };
    auto compute_tile = [&](int stage) {
      const float* sa = &sA[stage * BM * kStride];
      const float* sb = &sB[stage * BN * kStride];
#pragma unroll
      for (int ks = 0; ks < BK; ks += 4) {
        float4 av[kTM];
#pragma unroll
        for (int i = 0; i < kTM; ++i) {
          av[i] = *reinterpret_cast<const float4*>(&sa[(m_g + i * kMG) * kStride + ks]);
        }
        float4 bv[kTN];
#pragma unroll
        for (int j = 0; j < kTN; ++j) {
          bv[j] = *reinterpret_cast<const float4*>(&sb[(n_g + j * kNG) * kStride + ks]);
        }
#pragma unroll
        for (int i = 0; i < kTM; ++i) {
#pragma unroll
          for (int j = 0; j < kTN; ++j) {
            acc[i][j] = fmaf(av[i].x, bv[j].x, acc[i][j]);
            acc[i][j] = fmaf(av[i].y, bv[j].y, acc[i][j]);
            acc[i][j] = fmaf(av[i].z, bv[j].z, acc[i][j]);
            acc[i][j] = fmaf(av[i].w, bv[j].w, acc[i][j]);
          }
        }
      }
    };

    for (int s = 0; s < kStages - 1 && s < k_tiles; ++s) {
      issue_tile(static_cast<int64_t>(s) * BK, s);
      HcMixCpAsyncCommit();
    }
    for (int64_t t = 0; t < k_tiles; ++t) {
      const int stage = static_cast<int>(t % kStages);
      const int64_t remaining = k_tiles - 1 - t;
      if (remaining >= kStages - 2) {
        HcMixCpAsyncWait<kStages - 2>();
      } else if (remaining == 1) {
        HcMixCpAsyncWait<1>();
      } else {
        HcMixCpAsyncWait<0>();
      }
      __syncthreads();
      compute_tile(stage);
      if (t + kStages - 1 < k_tiles) {
        issue_tile((t + kStages - 1) * BK, static_cast<int>((t + kStages - 1) % kStages));
        HcMixCpAsyncCommit();
      }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kTM; ++i) {
      const int64_t gm = m0 + m_g + i * kMG;
      if (gm >= M) {
        continue;
      }
#pragma unroll
      for (int j = 0; j < kTN; ++j) {
        const int64_t jj = j0 + n_g + j * kNG;
        if (jj < hs) {
          comb[i][j] += SigmoidF(acc[i][j]) * x[gm * K + g * hs + jj];
        }
      }
    }
  }

#pragma unroll
  for (int i = 0; i < kTM; ++i) {
    const int64_t gm = m0 + m_g + i * kMG;
    if (gm >= M) {
      continue;
    }
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      const int64_t jj = j0 + n_g + j * kNG;
      if (jj < hs) {
        out[gm * hs + jj] = comb[i][j] * inv_hc;
      }
    }
  }
}

template <int BM, int BN, int kStages>
void LaunchHcMixUpF32Fast(const float* t, const float* w_up, const float* x, float* out, int64_t M,
                          int64_t L, int64_t K, int64_t hs, int64_t hc, float inv_hc,
                          cudaStream_t stream) {
  constexpr int kSmemBytes = kStages * (BM + BN) * 36 * 4;
  if constexpr (kSmemBytes > 48 * 1024) {
    cudaFuncSetAttribute(HcMixUpF32FastKernel<BM, BN, kStages>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
  }
  const dim3 grid(static_cast<unsigned int>(CeilDiv(M, BM)),
                  static_cast<unsigned int>(CeilDiv(hs, BN)));
  HcMixUpF32FastKernel<BM, BN, kStages><<<grid, 256, kSmemBytes, stream>>>(
      t, w_up, x, out, M, L, K, hs, hc, inv_hc);
}

// ---------------------------------------------------------------------------
// CUDA: float32 stage-1 fast kernel (cp.async 4-stage pipeline, float4 shared
// loads, 128 threads, BM x 64 tile, kTM x kTN register tile; supports split-K
// partials). Requires K % 4 == 0 and 16B aligned x / w_down.
// ---------------------------------------------------------------------------
template <int BM>
__global__ void HcMixDownF32FastKernel(const float* __restrict__ x,
                                       const float* __restrict__ w_down, float* __restrict__ t,
                                       float* __restrict__ partial, int64_t M, int64_t N,
                                       int64_t K, float inv_hc) {
  constexpr int BN = 64;
  constexpr int BK = 32;
  constexpr int kThreads = 128;
  constexpr int kStages = 4;
  constexpr int kStride = BK + 4;
  constexpr int kTM = 4;
  constexpr int kMG = BM / kTM;     // BM=32: 8, BM=64: 16
  constexpr int kNG = kThreads / kMG;  // BM=32: 16, BM=64: 8
  constexpr int kTN = BN / kNG;        // BM=32: 4, BM=64: 8
  constexpr int kChunks = BK / 4;      // 8 chunks of 4 floats per row
  constexpr int kAChunks = BM * kChunks;
  constexpr int kBChunks = BN * kChunks;
  constexpr int kAIters = kAChunks / kThreads;
  constexpr int kBIters = kBChunks / kThreads;

  extern __shared__ __align__(16) uint32_t smem_raw[];
  float* smem = reinterpret_cast<float*>(smem_raw);
  float* sA = smem;
  float* sB = smem + kStages * BM * kStride;

  const int tid = threadIdx.x;
  const int m_g = tid / kNG;
  const int n_g = tid % kNG;
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * BN;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
  const int z = static_cast<int>(blockIdx.z);
  const int split = static_cast<int>(gridDim.z);
  const int64_t k_tiles_all = (K + BK - 1) / BK;
  const int64_t t_begin = k_tiles_all * z / split;
  const int64_t t_end_raw = k_tiles_all * (z + 1) / split;
  const int64_t k_begin = t_begin * BK;
  const int64_t k_end_raw = t_end_raw * BK;
  const int64_t k_end = k_end_raw < K ? k_end_raw : K;
  const int64_t k_tiles =
      k_end > k_begin ? (k_end - k_begin + BK - 1) / BK : 0;

  float acc[kTM][kTN];
#pragma unroll
  for (int i = 0; i < kTM; ++i) {
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      acc[i][j] = 0.0f;
    }
  }

  auto issue_tile = [&](int64_t k0, int stage) {
    float* sa = &sA[stage * BM * kStride];
    float* sb = &sB[stage * BN * kStride];
#pragma unroll
    for (int it = 0; it < kAIters; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 3;
      const int c4 = idx & 7;
      const int64_t gm = m0 + r;
      const int64_t gk = k0 + c4 * 4;
      HcMixCpAsync16(&sa[r * kStride + c4 * 4], x + gm * K + gk, gm < M && gk < K);
    }
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 3;
      const int c4 = idx & 7;
      const int64_t gn = n0 + r;
      const int64_t gk = k0 + c4 * 4;
      HcMixCpAsync16(&sb[r * kStride + c4 * 4], w_down + gn * K + gk, gn < N && gk < K);
    }
  };
  auto compute_tile = [&](int stage) {
    const float* sa = &sA[stage * BM * kStride];
    const float* sb = &sB[stage * BN * kStride];
#pragma unroll
    for (int ks = 0; ks < BK; ks += 4) {
      float4 av[kTM];
#pragma unroll
      for (int i = 0; i < kTM; ++i) {
        av[i] = *reinterpret_cast<const float4*>(&sa[(m_g + i * kMG) * kStride + ks]);
      }
      float4 bv[kTN];
#pragma unroll
      for (int j = 0; j < kTN; ++j) {
        bv[j] = *reinterpret_cast<const float4*>(&sb[(n_g + j * kNG) * kStride + ks]);
      }
#pragma unroll
      for (int i = 0; i < kTM; ++i) {
#pragma unroll
        for (int j = 0; j < kTN; ++j) {
          acc[i][j] = fmaf(av[i].x, bv[j].x, acc[i][j]);
          acc[i][j] = fmaf(av[i].y, bv[j].y, acc[i][j]);
          acc[i][j] = fmaf(av[i].z, bv[j].z, acc[i][j]);
          acc[i][j] = fmaf(av[i].w, bv[j].w, acc[i][j]);
        }
      }
    }
  };

  for (int s = 0; s < kStages - 1 && s < k_tiles; ++s) {
    issue_tile(k_begin + static_cast<int64_t>(s) * BK, s);
    HcMixCpAsyncCommit();
  }
  for (int64_t t = 0; t < k_tiles; ++t) {
    const int stage = static_cast<int>(t % kStages);
    const int64_t remaining = k_tiles - 1 - t;
    if (remaining >= 2) {
      HcMixCpAsyncWait<2>();
    } else if (remaining == 1) {
      HcMixCpAsyncWait<1>();
    } else {
      HcMixCpAsyncWait<0>();
    }
    __syncthreads();
    compute_tile(stage);
    if (t + kStages - 1 < k_tiles) {
      issue_tile(k_begin + (t + kStages - 1) * BK,
                 static_cast<int>((t + kStages - 1) % kStages));
      HcMixCpAsyncCommit();
    }
  }

  if (partial != nullptr) {
    float* pbase = partial + static_cast<int64_t>(z) * M * N;
#pragma unroll
    for (int i = 0; i < kTM; ++i) {
      const int64_t gm = m0 + m_g + i * kMG;
      if (gm >= M) {
        continue;
      }
#pragma unroll
      for (int j = 0; j < kTN; ++j) {
        const int64_t gn = n0 + n_g + j * kNG;
        if (gn < N) {
          pbase[gm * N + gn] = acc[i][j];
        }
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < kTM; ++i) {
      const int64_t gm = m0 + m_g + i * kMG;
      if (gm >= M) {
        continue;
      }
#pragma unroll
      for (int j = 0; j < kTN; ++j) {
        const int64_t gn = n0 + n_g + j * kNG;
        if (gn < N) {
          const float a = acc[i][j] * inv_hc;
          t[gm * N + gn] = a * SigmoidF(a);
        }
      }
    }
  }
}

template <int BM>
void LaunchHcMixDownF32Fast(const float* x, const float* w_down, float* t, float* partial,
                            int64_t M, int64_t N, int64_t K, float inv_hc, int split,
                            cudaStream_t stream) {
  constexpr int kSmemBytes = 4 * (BM + 64) * 36 * 4;
  if constexpr (kSmemBytes > 48 * 1024) {
    cudaFuncSetAttribute(HcMixDownF32FastKernel<BM>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
  }
  const dim3 grid(static_cast<unsigned int>(CeilDiv(N, 64)),
                  static_cast<unsigned int>(CeilDiv(M, BM)),
                  static_cast<unsigned int>(split));
  HcMixDownF32FastKernel<BM><<<grid, 128, kSmemBytes, stream>>>(x, w_down, t, partial, M, N, K,
                                                               inv_hc);
}

// ---------------------------------------------------------------------------
// CUDA launchers
// ---------------------------------------------------------------------------
template <typename T>
void LaunchHcMixCuda(const T* x, const T* w_down, const T* w_up, T* out, T* t_buf,
                     float* partial_buf, int split, float* up_partial_buf, int64_t M, int64_t K,
                     int64_t L, int64_t hs, int64_t hc, cudaStream_t stream) {
  const float inv_hc = 1.0f / static_cast<float>(hc);
  // Stage 1: t = cast(silu((x @ w_down^T) / hc))
  const int bm1 = (M <= 16) ? 16 : 64;
  const dim3 grid1(static_cast<unsigned int>(CeilDiv(L, kBN)),
                   static_cast<unsigned int>(CeilDiv(M, bm1)),
                   static_cast<unsigned int>(split));
  if (split > 1) {
    if (bm1 == 16) {
      HcMixDownKernel<T, 16><<<grid1, kThreads, 0, stream>>>(x, w_down, t_buf, partial_buf, M, L,
                                                             K, inv_hc);
    } else if (bm1 == 32) {
      HcMixDownKernel<T, 32><<<grid1, kThreads, 0, stream>>>(x, w_down, t_buf, partial_buf, M, L,
                                                             K, inv_hc);
    } else {
      HcMixDownKernel<T, 64><<<grid1, kThreads, 0, stream>>>(x, w_down, t_buf, partial_buf, M, L,
                                                             K, inv_hc);
    }
    const int64_t total = M * L;
    HcMixDownReduceKernel<T><<<NumBlocks(total), kThreadsPerBlock, 0, stream>>>(
        partial_buf, split, total, inv_hc, t_buf);
  } else {
    if (bm1 == 16) {
      HcMixDownKernel<T, 16><<<grid1, kThreads, 0, stream>>>(x, w_down, t_buf, nullptr, M, L, K,
                                                             inv_hc);
    } else if (bm1 == 32) {
      HcMixDownKernel<T, 32><<<grid1, kThreads, 0, stream>>>(x, w_down, t_buf, nullptr, M, L, K,
                                                             inv_hc);
    } else {
      HcMixDownKernel<T, 64><<<grid1, kThreads, 0, stream>>>(x, w_down, t_buf, nullptr, M, L, K,
                                                             inv_hc);
    }
  }
  // Stage 2: out = mean_hc(sigmoid(t @ w_up^T) * x)
  const int bm2 = (M <= 16) ? 16 : ((M <= 64) ? 32 : 64);
  if (bm2 <= 32 && hc > 1 && up_partial_buf != nullptr) {
    // Split the hc groups across blocks (grid.z) to raise SM occupancy for
    // small batches, then reduce the fp32 partials in group order.
    if (bm2 == 16) {
      const dim3 grid2(static_cast<unsigned int>(CeilDiv(M, 16)),
                       static_cast<unsigned int>(CeilDiv(hs, 32)),
                       static_cast<unsigned int>(hc));
      HcMixUpKernel<T, 16, 32, true><<<grid2, kThreads, 0, stream>>>(
          t_buf, w_up, x, out, up_partial_buf, M, L, K, hs, hc, inv_hc);
    } else {
      // M <= 64: one 64-row m-block reads each weight row once and BN = 32
      // keeps 80 n-blocks x hc groups = 320 CTAs.
      const dim3 grid2(1u, static_cast<unsigned int>(CeilDiv(hs, 32)),
                       static_cast<unsigned int>(hc));
      HcMixUpKernel<T, 64, 32, true><<<grid2, kThreads, 0, stream>>>(
          t_buf, w_up, x, out, up_partial_buf, M, L, K, hs, hc, inv_hc);
    }
    const int64_t total = M * hs;
    HcMixUpReduceKernel<T><<<NumBlocks(total), kThreadsPerBlock, 0, stream>>>(
        up_partial_buf, total, hc, inv_hc, out);
    return;
  }
  const int bn2 = (bm2 == 16 || M <= 32) ? 32 : kBN;
  const dim3 grid2(static_cast<unsigned int>(CeilDiv(M, bm2)),
                   static_cast<unsigned int>(CeilDiv(hs, bn2)));
  if (bm2 == 16) {
    HcMixUpKernel<T, 16, 32, false><<<grid2, kThreads, 0, stream>>>(
        t_buf, w_up, x, out, nullptr, M, L, K, hs, hc, inv_hc);
  } else if (bm2 == 32) {
    if (bn2 == 32) {
      HcMixUpKernel<T, 32, 32, false><<<grid2, kThreads, 0, stream>>>(
          t_buf, w_up, x, out, nullptr, M, L, K, hs, hc, inv_hc);
    } else {
      HcMixUpKernel<T, 32, 64, false><<<grid2, kThreads, 0, stream>>>(
          t_buf, w_up, x, out, nullptr, M, L, K, hs, hc, inv_hc);
    }
  } else {
    HcMixUpKernel<T, 64, kBN, false><<<grid2, kThreads, 0, stream>>>(
        t_buf, w_up, x, out, nullptr, M, L, K, hs, hc, inv_hc);
  }
}

void LaunchHcMixF32Cuda(const float* x, const float* w_down, const float* w_up, float* out,
                        float* t_buf, float* partial_buf, float* up_partial_buf, int split,
                        int64_t M, int64_t K, int64_t L, int64_t hs, int64_t hc,
                        cudaStream_t stream) {
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const int bm1 = (M <= 16) ? 16 : ((M <= 64) ? 32 : 64);
  const dim3 grid1(static_cast<unsigned int>(CeilDiv(L, 64)),
                   static_cast<unsigned int>(CeilDiv(M, bm1)),
                   static_cast<unsigned int>(split));
  if (bm1 >= 32 && (K & 3) == 0 && IsAligned16(x) && IsAligned16(w_down)) {
    if (bm1 == 32) {
      LaunchHcMixDownF32Fast<32>(x, w_down, t_buf, partial_buf, M, L, K, inv_hc, split, stream);
    } else {
      LaunchHcMixDownF32Fast<64>(x, w_down, t_buf, partial_buf, M, L, K, inv_hc, split, stream);
    }
  } else if (bm1 == 16) {
    HcMixDownF32Kernel<16><<<grid1, 256, 0, stream>>>(x, w_down, t_buf, partial_buf, M, L, K,
                                                      inv_hc);
  } else if (bm1 == 32) {
    HcMixDownF32Kernel<32><<<grid1, 256, 0, stream>>>(x, w_down, t_buf, partial_buf, M, L, K,
                                                      inv_hc);
  } else {
    HcMixDownF32Kernel<64><<<grid1, 256, 0, stream>>>(x, w_down, t_buf, partial_buf, M, L, K,
                                                      inv_hc);
  }
  if (split > 1) {
    const int64_t total = M * L;
    HcMixDownReduceKernel<float><<<NumBlocks(total), kThreadsPerBlock, 0, stream>>>(
        partial_buf, split, total, inv_hc, t_buf);
  }
  const int bm2 = (M <= 16) ? 16 : ((M <= 64) ? 32 : 64);
  if (bm2 == 16 && hc > 1 && up_partial_buf != nullptr) {
    const dim3 grid2(static_cast<unsigned int>(CeilDiv(M, bm2)),
                     static_cast<unsigned int>(CeilDiv(hs, 64)),
                     static_cast<unsigned int>(hc));
    HcMixUpF32Kernel<16, true><<<grid2, 256, 0, stream>>>(t_buf, w_up, x, out, up_partial_buf, M,
                                                          L, K, hs, hc, inv_hc);
    const int64_t total = M * hs;
    HcMixUpReduceKernel<float><<<NumBlocks(total), kThreadsPerBlock, 0, stream>>>(
        up_partial_buf, total, hc, inv_hc, out);
    return;
  }
  const dim3 grid2(static_cast<unsigned int>(CeilDiv(M, bm2)),
                   static_cast<unsigned int>(CeilDiv(hs, 64)));
  if (bm2 >= 32 && (L & 3) == 0 && IsAligned16(t_buf) && IsAligned16(w_up)) {
    if (bm2 == 32) {
      LaunchHcMixUpF32Fast<32, 64, 4>(t_buf, w_up, x, out, M, L, K, hs, hc, inv_hc, stream);
    } else {
      // Wide 64x128 tile (8 warps/SM, 4x8 register tile -> 1.5 B/FMA) for the
      // compute-bound large batch shapes.
      LaunchHcMixUpF32Fast<64, 128, 3>(t_buf, w_up, x, out, M, L, K, hs, hc, inv_hc, stream);
    }
    return;
  }
  if (bm2 == 16) {
    HcMixUpF32Kernel<16, false><<<grid2, 256, 0, stream>>>(t_buf, w_up, x, out, nullptr, M, L, K,
                                                           hs, hc, inv_hc);
  } else if (bm2 == 32) {
    HcMixUpF32Kernel<32, false><<<grid2, 256, 0, stream>>>(t_buf, w_up, x, out, nullptr, M, L, K,
                                                           hs, hc, inv_hc);
  } else {
    HcMixUpF32Kernel<64, false><<<grid2, 256, 0, stream>>>(t_buf, w_up, x, out, nullptr, M, L, K,
                                                           hs, hc, inv_hc);
  }
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename T>
void HcMixCpu(const T* x, const T* w_down, const T* w_up, T* out, int64_t M, int64_t K,
              int64_t L, int64_t hs, int64_t hc) {
  const float inv_hc = 1.0f / static_cast<float>(hc);
  std::vector<float> t(static_cast<size_t>(M * L));
  for (int64_t m = 0; m < M; ++m) {
    const T* xr = x + m * K;
    for (int64_t l = 0; l < L; ++l) {
      const T* wr = w_down + l * K;
      float acc = 0.0f;
      for (int64_t k = 0; k < K; ++k) {
        acc += static_cast<float>(xr[k]) * static_cast<float>(wr[k]);
      }
      const float a = acc * inv_hc;
      const float silu = a * SigmoidHost(a);
      t[static_cast<size_t>(m * L + l)] = static_cast<float>(static_cast<T>(silu));
    }
  }
  for (int64_t m = 0; m < M; ++m) {
    const T* xr = x + m * K;
    const float* tr = t.data() + m * L;
    for (int64_t j = 0; j < hs; ++j) {
      float comb = 0.0f;
      for (int64_t g = 0; g < hc; ++g) {
        const T* wr = w_up + (g * hs + j) * L;
        float acc = 0.0f;
        for (int64_t r = 0; r < L; ++r) {
          acc += tr[r] * static_cast<float>(wr[r]);
        }
        comb += SigmoidHost(acc) * static_cast<float>(xr[g * hs + j]);
      }
      out[m * hs + j] = static_cast<T>(comb * inv_hc);
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------
torch::Tensor HcMix(const torch::Tensor& x, const torch::Tensor& w_down,
                    const torch::Tensor& w_up, int64_t hc) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.hc_mix: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.hc_mix: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.hc_mix: x must be contiguous");
  TORCH_CHECK(x.dim() >= 1, "tinyops.hc_mix: x must have at least 1 dimension");
  TORCH_CHECK(w_down.scalar_type() == x.scalar_type() && w_up.scalar_type() == x.scalar_type(),
              "tinyops.hc_mix: w_down and w_up must have the same dtype as x");
  TORCH_CHECK(w_down.is_contiguous() && w_up.is_contiguous(),
              "tinyops.hc_mix: w_down and w_up must be contiguous");
  TORCH_CHECK(w_down.dim() == 2, "tinyops.hc_mix: w_down must be 2-D (lowrank, hc * hidden), got ",
              w_down.sizes());
  TORCH_CHECK(w_up.dim() == 2, "tinyops.hc_mix: w_up must be 2-D (hc * hidden, lowrank), got ",
              w_up.sizes());
  TORCH_CHECK(w_down.device() == x.device() && w_up.device() == x.device(),
              "tinyops.hc_mix: x, w_down and w_up must be on the same device");

  const int64_t K = x.size(-1);
  const int64_t L = w_down.size(0);
  TORCH_CHECK(K > 0, "tinyops.hc_mix: last dimension must be > 0");
  TORCH_CHECK(L > 0, "tinyops.hc_mix: lowrank must be > 0, got ", L);
  TORCH_CHECK(hc >= 1, "tinyops.hc_mix: hc must be >= 1, got ", hc);
  TORCH_CHECK(K % hc == 0, "tinyops.hc_mix: last dimension (", K,
              ") must be divisible by hc (", hc, ")");
  const int64_t hs = K / hc;
  TORCH_CHECK(w_down.size(1) == K, "tinyops.hc_mix: w_down shape ", w_down.sizes(),
              " does not match x last dim ", K);
  TORCH_CHECK(w_up.size(0) == K && w_up.size(1) == L, "tinyops.hc_mix: w_up shape ",
              w_up.sizes(), " does not match (", K, ", ", L, ")");

  const int64_t M = x.numel() / K;
  std::vector<int64_t> out_shape(x.sizes().begin(), x.sizes().end() - 1);
  out_shape.push_back(hs);
  torch::Tensor out = torch::empty(out_shape, x.options());
  if (M == 0) {
    return out;
  }

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor t_buf = torch::empty({M, L}, x.options());
    if (x.scalar_type() == at::kFloat) {
      if (M == 1 &&
          TryLaunchHcMixF32GemvCuda(x.data_ptr<float>(), w_down.data_ptr<float>(),
                                    w_up.data_ptr<float>(), out.data_ptr<float>(),
                                    t_buf.data_ptr<float>(), M, K, L, hs, hc, stream)) {
        TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
        return out;
      }
      // Split-K for the down GEMM when its output grid is too small to fill the GPU.
      const int bm1 = (M <= 16) ? 16 : ((M <= 64) ? 32 : 64);
      const int64_t blocks_mn = CeilDiv(M, bm1) * CeilDiv(L, 64);
      const int64_t k_tiles = CeilDiv(K, 16);
      int split = 1;
      while (split < 64 && blocks_mn * split < 320 && split * 4 <= k_tiles) {
        split *= 2;
      }
      torch::Tensor partial;
      float* partial_ptr = nullptr;
      if (split > 1) {
        partial = torch::empty({split, M, L}, x.options().dtype(at::kFloat));
        partial_ptr = partial.data_ptr<float>();
      }
      torch::Tensor up_partial;
      float* up_partial_ptr = nullptr;
      if (M <= 16 && hc > 1) {
        up_partial = torch::empty({hc, M, hs}, x.options().dtype(at::kFloat));
        up_partial_ptr = up_partial.data_ptr<float>();
      }
      LaunchHcMixF32Cuda(x.data_ptr<float>(), w_down.data_ptr<float>(), w_up.data_ptr<float>(),
                         out.data_ptr<float>(), t_buf.data_ptr<float>(), partial_ptr,
                         up_partial_ptr, split, M, K, L, hs, hc, stream);
    } else {
      if (M == 1) {
        const bool launched =
            x.scalar_type() == at::kHalf
                ? TryLaunchHcMixGemvCuda<at::Half>(
                      x.data_ptr<at::Half>(), w_down.data_ptr<at::Half>(),
                      w_up.data_ptr<at::Half>(), out.data_ptr<at::Half>(),
                      t_buf.data_ptr<at::Half>(), M, K, L, hs, hc, stream)
                : TryLaunchHcMixGemvCuda<at::BFloat16>(
                      x.data_ptr<at::BFloat16>(), w_down.data_ptr<at::BFloat16>(),
                      w_up.data_ptr<at::BFloat16>(), out.data_ptr<at::BFloat16>(),
                      t_buf.data_ptr<at::BFloat16>(), M, K, L, hs, hc, stream);
        if (launched) {
          TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
          return out;
        }
      }
      // Split-K for the down GEMM when its output grid is too small to fill the GPU.
      const int bm1 = (M <= 16) ? 16 : 64;
      const int64_t blocks_mn = CeilDiv(M, bm1) * CeilDiv(L, kBN);
      const int64_t k_tiles = CeilDiv(K, kBK);
      int split = 1;
      while (split < 64 && blocks_mn * split < 160 && split * 4 <= k_tiles) {
        split *= 2;
      }
      torch::Tensor partial;
      float* partial_ptr = nullptr;
      if (split > 1) {
        partial = torch::empty({split, M, L}, x.options().dtype(at::kFloat));
        partial_ptr = partial.data_ptr<float>();
      }
      torch::Tensor up_partial;
      float* up_partial_ptr = nullptr;
      if (M <= 64 && hc > 1) {
        up_partial = torch::empty({hc, M, hs}, x.options().dtype(at::kFloat));
        up_partial_ptr = up_partial.data_ptr<float>();
      }
      if (x.scalar_type() == at::kHalf) {
        LaunchHcMixCuda<at::Half>(x.data_ptr<at::Half>(), w_down.data_ptr<at::Half>(),
                                  w_up.data_ptr<at::Half>(), out.data_ptr<at::Half>(),
                                  t_buf.data_ptr<at::Half>(), partial_ptr, split, up_partial_ptr,
                                  M, K, L, hs, hc, stream);
      } else {
        LaunchHcMixCuda<at::BFloat16>(x.data_ptr<at::BFloat16>(), w_down.data_ptr<at::BFloat16>(),
                                      w_up.data_ptr<at::BFloat16>(), out.data_ptr<at::BFloat16>(),
                                      t_buf.data_ptr<at::BFloat16>(), partial_ptr, split,
                                      up_partial_ptr, M, K, L, hs, hc, stream);
      }
    }
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "hc_mix_cpu", [&] {
    if constexpr (!std::is_same_v<scalar_t, double>) {
      HcMixCpu<scalar_t>(x.data_ptr<scalar_t>(), w_down.data_ptr<scalar_t>(),
                         w_up.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), M, K, L, hs, hc);
    }
  });
  return out;
}

}  // namespace tinyops
