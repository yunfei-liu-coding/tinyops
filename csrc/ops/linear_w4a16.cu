/*!
 * \file tinyops/ops/linear_w4a16.cu
 * \brief W4A16 AWQ linear: y = x @ dequant(qweight, scales, qzeros)^T + bias.
 *
 * ``x`` is a float16 / bfloat16 activation (..., K); the AWQ int4 weight
 * ``(qweight, scales, qzeros)`` describes W (N, K) with
 *   W[n, k] = (q[k, n] - zp[k / G, n]) * scale[k / G, n].
 * The dequantized weight is rounded to ``x``'s dtype (matching AWQ kernels),
 * multiplied with ``x`` through Tensor Core ``mma.sync.m16n8k16`` (fp32
 * accumulation), and the result is scaled by nothing further: bias is added
 * in fp32 and rounded once to ``out_dtype``.
 *
 * Tiles: BN = 64, BK = 32, 4 warps; BM = 16 for decode (M <= 16) and BM = 64
 * for prefill. Each k-tile dequantizes the AWQ weight straight into shared
 * memory in conflict-free padded layout. float32 activations use a naive
 * scalar kernel (reference path).
 */
#include <algorithm>
#include <cstdint>
#include <optional>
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
// 16-bit elements = 16 words plus 4 words of padding. With stride 20 the
// fragment loads {g * 20 + t : g = 0..7, t = 0..3} (+4 / +8) map to 32 distinct
// banks, so the mma operand loads are conflict free.
constexpr int kStrideWords = 20;

// ---------------------------------------------------------------------------
// CUDA: W4A16 Tensor Core kernel (float16 / bfloat16 activations)
// ---------------------------------------------------------------------------
template <typename T, typename out_t, int BM>
__global__ void LinearW4A16Kernel(const T* __restrict__ x, const int32_t* __restrict__ qweight,
                                  const T* __restrict__ scales, const int32_t* __restrict__ qzeros,
                                  const void* __restrict__ bias, int bias_code,
                                  out_t* __restrict__ y, float* __restrict__ partial, int64_t M,
                                  int64_t N, int64_t K, int64_t G, int64_t J) {
  constexpr int kWarpsM = BM / 16;
  constexpr int kWarpsN = 4 / kWarpsM;
  constexpr int kNTiles = kBN / kWarpsN / 8;
  constexpr int kAWords = BM * (kBK / 2);
  constexpr int kAIter = kAWords / kThreads;            // 2 (BM=16) or 8 (BM=64)
  constexpr int kBIter = (kBN * (kBK / 2)) / kThreads;  // 8

  constexpr int kBufs = (BM == 16) ? 3 : 1;
  __shared__ __align__(16) uint32_t sA[kBufs][BM * kStrideWords];
  __shared__ __align__(16) uint32_t sB[kBufs][kBN * kStrideWords];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  // blockIdx.x sweeps N and blockIdx.y sweeps M so that the blocks running
  // concurrently share the same activation rows (x is much larger than the
  // quantized weights at large M).
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBN;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
  const int G_i = static_cast<int>(G);

  // Split-K: blockIdx.z selects the [k_begin, k_end) slice of the k dimension.
  // With split == 1 this is the full [0, K) range.
  const int z = static_cast<int>(blockIdx.z);
  const int split = static_cast<int>(gridDim.z);
  const int64_t k_tiles_all = (K + kBK - 1) / kBK;
  const int64_t k_begin = (k_tiles_all * z / split) * kBK;
  const int64_t k_end_raw = (k_tiles_all * (z + 1) / split) * kBK;
  const int64_t k_end = k_end_raw < K ? k_end_raw : K;

  // Per-thread B-tile ownership: output channel n = n0 + (tid & 63), and k-pairs
  // k2 = (tid >> 6) + 2 * it. The nibble shift, qzeros and scale stay constant
  // across a tile (and across tiles in the same group).
  const int r_b = tid & (kBN - 1);
  const int k2_base = tid >> 6;
  const int64_t gn = n0 + r_b;
  const int64_t j = gn >> 3;
  const int shift = AwqNibbleShift(static_cast<int>(gn & 7));
  const bool b_valid = gn < N;

  float acc[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[nt][i] = 0.0f;
    }
  }

  const int row_a = warp_m * 16 + (lane & 15);
  const int col_a = (lane >> 4) * 4;
  const int row_b = warp_n * kNTiles * 8 + (lane & 7);
  const int col_b = (lane & 8) ? 4 : 0;

  // Fast path: group size is a multiple of BK (and K is even so activation rows
  // are 4-byte aligned). Every tile lies inside one group and is full.
  if ((G % kBK == 0) && ((K & 1) == 0)) {
    struct TileRegs {
      uint32_t a[kAIter];
      int32_t qw0[kBIter];
      int32_t qw1[kBIter];
      float s;
      int z0;
    };
    auto load_tile = [&](int64_t k0, int64_t g0, TileRegs& rg) {
#pragma unroll
      for (int it = 0; it < kAIter; ++it) {
        const int idx = tid + it * kThreads;
        const int ra = idx >> 4;
        const int cw = idx & 15;
        const int64_t gm = m0 + ra;
        rg.a[it] = gm < M ? *reinterpret_cast<const uint32_t*>(x + gm * K + k0 + cw * 2) : 0u;
      }
      if (b_valid) {
        rg.s = static_cast<float>(scales[g0 * N + gn]);
        rg.z0 = (qzeros[g0 * J + j] >> shift) & 0xF;
        const int32_t* p = qweight + k0 * J + j + static_cast<int64_t>(2 * k2_base) * J;
#pragma unroll
        for (int it = 0; it < kBIter; ++it) {
          rg.qw0[it] = p[0];
          rg.qw1[it] = p[J];
          p += 4 * J;
        }
      }
    };
    auto store_tile = [&](const TileRegs& rg, int buf) {
#pragma unroll
      for (int it = 0; it < kAIter; ++it) {
        const int idx = tid + it * kThreads;
        const int ra = idx >> 4;
        const int cw = idx & 15;
        sA[buf][ra * kStrideWords + cw] = rg.a[it];
      }
      if (b_valid) {
#pragma unroll
        for (int it = 0; it < kBIter; ++it) {
          const int q0 = (rg.qw0[it] >> shift) & 0xF;
          const int q1 = (rg.qw1[it] >> shift) & 0xF;
          const float v0 = static_cast<float>(q0 - rg.z0) * rg.s;
          const float v1 = static_cast<float>(q1 - rg.z0) * rg.s;
          sB[buf][r_b * kStrideWords + k2_base + 2 * it] =
              PackPairBits<T>(static_cast<T>(v0), static_cast<T>(v1));
        }
      } else {
#pragma unroll
        for (int it = 0; it < kBIter; ++it) {
          sB[buf][r_b * kStrideWords + k2_base + 2 * it] = 0u;
        }
      }
    };
    auto mma_tile = [&](int buf) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t a[4];
        LdMatrixX4(a, &sA[buf][row_a * kStrideWords + ks * 8 + col_a]);
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
          uint32_t b[2];
          LdMatrixX2(b, &sB[buf][(row_b + nt * 8) * kStrideWords + ks * 8 + col_b]);
          MmaF16<T>::Run(acc[nt], a, b);
        }
      }
    };

    if (BM == 16) {
      // Decode path: 3-buffer shared-memory ring with 2 tiles of register
      // prefetch. Loads for tile t+2 are issued at iteration t and stored into
      // shared memory at iteration t+1, so each global load is separated from
      // its consumer by a full loop iteration instead of one mma.
      const int64_t tiles = (k_end - k_begin) / kBK;
      int64_t k_load = k_begin;
      int64_t g_load = k_begin / G;
      int64_t group_end = (g_load + 1) * G;
      auto advance_load = [&](TileRegs& rg) {
        load_tile(k_load, g_load, rg);
        k_load += kBK;
        while (k_load >= group_end) {
          ++g_load;
          group_end += G;
        }
      };
      TileRegs r1, r2;
      advance_load(r1);  // tile 0
      store_tile(r1, 0);
      __syncthreads();
      if (tiles > 1) {
        advance_load(r1);  // tile 1, stored during iteration 0
      }
      int buf = 0;
      int buf_next = 1;
      for (int64_t t = 0; t < tiles; ++t) {
        if (t + 2 < tiles) {
          advance_load(r2);
        }
        mma_tile(buf);
        if (t + 1 < tiles) {
          store_tile(r1, buf_next);
          r1 = r2;
        }
        __syncthreads();
        buf = buf_next;
        buf_next = (buf_next == kBufs - 1) ? 0 : buf_next + 1;
      }
    } else {
      // Prefill path: single buffer, batched loads, one sync per tile.
      int64_t g0 = k_begin / G;
      int64_t group_end = (g0 + 1) * G;
      for (int64_t k0 = k_begin; k0 < k_end; k0 += kBK) {
        while (k0 >= group_end) {
          ++g0;
          group_end += G;
        }
        TileRegs rg;
        load_tile(k0, g0, rg);
        store_tile(rg, 0);
        __syncthreads();
        mma_tile(0);
        __syncthreads();
      }
    }
  } else {
    // General path: handles partial k tiles, unaligned rows and group
    // boundaries inside a tile.
    int64_t g_tile = k_begin / G;
    int64_t group_end = (g_tile + 1) * G;
    for (int64_t k0 = k_begin; k0 < k_end; k0 += kBK) {
      while (k0 >= group_end) {
        ++g_tile;
        group_end += G;
      }
      const bool full_tile = k0 + kBK <= k_end;
      const bool single_group = full_tile && k0 + kBK <= group_end;
      const bool aligned = full_tile && ((K & 1) == 0);
#pragma unroll
      for (int it = 0; it < kAIter; ++it) {
        const int idx = tid + it * kThreads;
        const int ra = idx >> 4;
        const int cw = idx & 15;
        const int64_t gm = m0 + ra;
        const int64_t gk = k0 + cw * 2;
        uint32_t val = 0;
        if (aligned) {
          val = gm < M ? *reinterpret_cast<const uint32_t*>(x + gm * K + gk) : 0u;
        } else if (gm < M && gk < K) {
          val = LoadPairU16<T>(x + gm * K + gk, K - gk);
        }
        sA[0][ra * kStrideWords + cw] = val;
      }
      if (b_valid && single_group) {
        const int g0 = static_cast<int>(g_tile);
        const float s = static_cast<float>(scales[g0 * N + gn]);
        const int z0 = (qzeros[g0 * J + j] >> shift) & 0xF;
        const int32_t* p = qweight + k0 * J + j + static_cast<int64_t>(2 * k2_base) * J;
#pragma unroll
        for (int it = 0; it < kBIter; ++it) {
          const int q0 = (p[0] >> shift) & 0xF;
          const int q1 = (p[J] >> shift) & 0xF;
          const float v0 = static_cast<float>(q0 - z0) * s;
          const float v1 = static_cast<float>(q1 - z0) * s;
          sB[0][r_b * kStrideWords + k2_base + 2 * it] =
              PackPairBits<T>(static_cast<T>(v0), static_cast<T>(v1));
          p += 4 * J;
        }
      } else if (!b_valid) {
#pragma unroll
        for (int it = 0; it < kBIter; ++it) {
          sB[0][r_b * kStrideWords + k2_base + 2 * it] = 0u;
        }
      } else {
#pragma unroll
        for (int it = 0; it < kBIter; ++it) {
          const int k2 = k2_base + 2 * it;
          const int64_t gk0 = k0 + k2 * 2;
          uint32_t word = 0;
          if (gk0 < K) {
            const int g0 = static_cast<int>(gk0) / G_i;
            const int q0 = (qweight[gk0 * J + j] >> shift) & 0xF;
            const int z0 = (qzeros[g0 * J + j] >> shift) & 0xF;
            const float v0 = static_cast<float>(q0 - z0) * static_cast<float>(scales[g0 * N + gn]);
            float v1 = 0.0f;
            if (gk0 + 1 < K) {
              const int g1 = static_cast<int>(gk0 + 1) / G_i;
              const int q1 = (qweight[(gk0 + 1) * J + j] >> shift) & 0xF;
              const int z1 = (qzeros[g1 * J + j] >> shift) & 0xF;
              v1 = static_cast<float>(q1 - z1) * static_cast<float>(scales[g1 * N + gn]);
            }
            word = PackPairBits<T>(static_cast<T>(v0), static_cast<T>(v1));
          }
          sB[0][r_b * kStrideWords + k2] = word;
        }
      }
      __syncthreads();
      const int buf = 0;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t a[4];
        LdMatrixX4(a, &sA[buf][row_a * kStrideWords + ks * 8 + col_a]);
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
          uint32_t b[2];
          LdMatrixX2(b, &sB[buf][(row_b + nt * 8) * kStrideWords + ks * 8 + col_b]);
          MmaF16<T>::Run(acc[nt], a, b);
        }
      }
      __syncthreads();
    }
  }

  // ---- Epilogue: add bias in fp32, round once to out_t (or write fp32
  // partial sums when running split-K) ----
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
        pbase[r0 * N + col + 1] = acc[nt][1];
      }
      if (r1 < M) {
        pbase[r1 * N + col] = acc[nt][2];
        pbase[r1 * N + col + 1] = acc[nt][3];
      }
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int64_t col = col_base + nt * 8 + tid_in_group * 2;
      if (col >= N) {
        continue;
      }
      float b0 = 0.0f;
      float b1 = 0.0f;
      if (bias != nullptr) {
        LoadBias2(bias, col, bias_code, &b0, &b1);
      }
      if (r0 < M) {
        StoreOut2<out_t>(y + r0 * N + col, acc[nt][0] + b0, acc[nt][1] + b1);
      }
      if (r1 < M) {
        StoreOut2<out_t>(y + r1 * N + col, acc[nt][2] + b0, acc[nt][3] + b1);
      }
    }
  }
}

// Split-K reduction: sum the fp32 partial sums, add bias, round once to out_t.
template <typename out_t>
__global__ void LinearW4A16ReduceKernel(const float* __restrict__ partial, int split,
                                        int64_t total, const void* __restrict__ bias,
                                        int bias_code, out_t* __restrict__ y, int64_t N) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    float acc = 0.0f;
    for (int s = 0; s < split; ++s) {
      acc += partial[static_cast<int64_t>(s) * total + idx];
    }
    if (bias != nullptr) {
      acc += LoadBias1(bias, idx - (idx / N) * N, bias_code);
    }
    y[idx] = static_cast<out_t>(acc);
  }
}

// ---------------------------------------------------------------------------
// CUDA: naive scalar kernel for float32 activations (reference path)
// ---------------------------------------------------------------------------
template <typename out_t>
__global__ void LinearW4A16F32Kernel(const float* __restrict__ x,
                                     const int32_t* __restrict__ qweight,
                                     const float* __restrict__ scales,
                                     const int32_t* __restrict__ qzeros,
                                     const void* __restrict__ bias, int bias_code,
                                     out_t* __restrict__ y, int64_t M, int64_t N, int64_t K,
                                     int64_t G, int64_t J) {
  const int64_t total = M * N;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t m = idx / N;
    const int64_t n = idx - m * N;
    const int64_t j = n >> 3;
    const int shift = AwqNibbleShift(static_cast<int>(n & 7));
    const float* xr = x + m * K;
    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
      const int64_t g = k / G;
      const int q = (qweight[k * J + j] >> shift) & 0xF;
      const int z = (qzeros[g * J + j] >> shift) & 0xF;
      const float s = scales[g * N + n];
      acc += xr[k] * (static_cast<float>(q - z) * s);
    }
    if (bias != nullptr) {
      acc += LoadBias1(bias, n, bias_code);
    }
    y[idx] = static_cast<out_t>(acc);
  }
}

// ---------------------------------------------------------------------------
// CUDA launchers
// ---------------------------------------------------------------------------
template <typename T>
void LaunchW4A16Cuda(const T* x, const int32_t* qweight, const T* scales, const int32_t* qzeros,
                     const void* bias, int bias_code, void* y, at::ScalarType out_dtype,
                     int64_t M, int64_t N, int64_t K, int64_t G, int64_t J, cudaStream_t stream) {
  const int64_t blocks_n = CeilDiv(N, kBN);
  auto launch = [&](auto out_tag) {
    using out_t = decltype(out_tag);
    out_t* y_ptr = static_cast<out_t*>(y);
    const int bm = (M <= 16) ? 16 : 64;
    const int64_t blocks_m = CeilDiv(M, bm);
    const int64_t blocks_mn = blocks_m * blocks_n;
    const int64_t k_tiles = CeilDiv(K, kBK);
    // Split-K: when the output grid is too small to fill the GPU (decode and
    // small-batch shapes), split the k dimension across blocks to raise the
    // block count and shorten each block's serial k loop.
    int split = 1;
    while (split < 8 && blocks_mn * split < 256 && split * 4 <= k_tiles) {
      split *= 2;
    }
    if (split > 1) {
      auto partial = at::empty({split, M, N}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
      float* p_ptr = static_cast<float*>(partial.data_ptr());
      const dim3 grid(static_cast<unsigned int>(blocks_n), static_cast<unsigned int>(blocks_m),
                      static_cast<unsigned int>(split));
      if (bm == 16) {
        LinearW4A16Kernel<T, out_t, 16><<<grid, kThreads, 0, stream>>>(
            x, qweight, scales, qzeros, bias, bias_code, y_ptr, p_ptr, M, N, K, G, J);
      } else {
        LinearW4A16Kernel<T, out_t, 64><<<grid, kThreads, 0, stream>>>(
            x, qweight, scales, qzeros, bias, bias_code, y_ptr, p_ptr, M, N, K, G, J);
      }
      const int64_t total = M * N;
      LinearW4A16ReduceKernel<out_t><<<NumBlocks(total), kThreads, 0, stream>>>(
          p_ptr, split, total, bias, bias_code, y_ptr, N);
      return;
    }
    const dim3 grid(static_cast<unsigned int>(blocks_n), static_cast<unsigned int>(blocks_m));
    if (bm == 16) {
      LinearW4A16Kernel<T, out_t, 16><<<grid, kThreads, 0, stream>>>(
          x, qweight, scales, qzeros, bias, bias_code, y_ptr, nullptr, M, N, K, G, J);
    } else {
      LinearW4A16Kernel<T, out_t, 64><<<grid, kThreads, 0, stream>>>(
          x, qweight, scales, qzeros, bias, bias_code, y_ptr, nullptr, M, N, K, G, J);
    }
  };
  if (out_dtype == at::kFloat) {
    launch(float{});
  } else if (out_dtype == at::kHalf) {
    launch(at::Half{});
  } else {
    launch(at::BFloat16{});
  }
}

template <typename out_t>
void LaunchW4A16F32Cuda(const float* x, const int32_t* qweight, const float* scales,
                        const int32_t* qzeros, const void* bias, int bias_code, out_t* y,
                        int64_t M, int64_t N, int64_t K, int64_t G, int64_t J,
                        cudaStream_t stream) {
  const int64_t total = M * N;
  LinearW4A16F32Kernel<out_t><<<NumBlocks(total), kThreads, 0, stream>>>(
      x, qweight, scales, qzeros, bias, bias_code, y, M, N, K, G, J);
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename T, typename out_t>
void LinearW4A16Cpu(const T* x, const int32_t* qweight, const T* scales, const int32_t* qzeros,
                    const void* bias, int bias_code, out_t* y, int64_t M, int64_t N, int64_t K,
                    int64_t G, int64_t J) {
  for (int64_t m = 0; m < M; ++m) {
    const T* xr = x + m * K;
    for (int64_t n = 0; n < N; ++n) {
      const int64_t j = n >> 3;
      const int shift = AwqNibbleShift(static_cast<int>(n & 7));
      float acc = 0.0f;
      for (int64_t k = 0; k < K; ++k) {
        const int64_t g = k / G;
        const int q = (qweight[k * J + j] >> shift) & 0xF;
        const int z = (qzeros[g * J + j] >> shift) & 0xF;
        const float s = static_cast<float>(scales[g * N + n]);
        const T w = static_cast<T>(static_cast<float>(q - z) * s);
        acc += static_cast<float>(xr[k]) * static_cast<float>(w);
      }
      if (bias != nullptr) {
        acc += HostLoadBiasValue(bias, n, bias_code);
      }
      y[m * N + n] = static_cast<out_t>(acc);
    }
  }
}

template <typename T>
void DispatchCpuOut(const T* x, const int32_t* qweight, const T* scales, const int32_t* qzeros,
                    const void* bias, int bias_code, void* y, at::ScalarType out_dtype, int64_t M,
                    int64_t N, int64_t K, int64_t G, int64_t J) {
  if (out_dtype == at::kFloat) {
    LinearW4A16Cpu<T, float>(x, qweight, scales, qzeros, bias, bias_code,
                             static_cast<float*>(y), M, N, K, G, J);
  } else if (out_dtype == at::kHalf) {
    LinearW4A16Cpu<T, at::Half>(x, qweight, scales, qzeros, bias, bias_code,
                                static_cast<at::Half*>(y), M, N, K, G, J);
  } else {
    LinearW4A16Cpu<T, at::BFloat16>(x, qweight, scales, qzeros, bias, bias_code,
                                    static_cast<at::BFloat16*>(y), M, N, K, G, J);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------
torch::Tensor LinearW4A16(const torch::Tensor& x, const torch::Tensor& qweight,
                          const torch::Tensor& scales, const torch::Tensor& qzeros,
                          const std::optional<torch::Tensor>& bias,
                          const std::optional<at::ScalarType>& out_dtype) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.linear_w4a16: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.linear_w4a16: unsupported activation dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.linear_w4a16: x must be contiguous");
  TORCH_CHECK(x.dim() >= 1, "tinyops.linear_w4a16: x must have at least 1 dimension, got ",
              x.sizes());
  TORCH_CHECK(qweight.scalar_type() == at::kInt,
              "tinyops.linear_w4a16: qweight must be int32, got ", qweight.scalar_type());
  TORCH_CHECK(qweight.is_contiguous(), "tinyops.linear_w4a16: qweight must be contiguous");
  TORCH_CHECK(qweight.dim() == 2, "tinyops.linear_w4a16: qweight must be 2-D (K, N/8), got ",
              qweight.sizes());
  TORCH_CHECK(qweight.device() == x.device() && scales.device() == x.device() &&
                  qzeros.device() == x.device(),
              "tinyops.linear_w4a16: x, qweight, scales and qzeros must be on the same device");
  TORCH_CHECK(scales.scalar_type() == x.scalar_type(),
              "tinyops.linear_w4a16: scales dtype (", scales.scalar_type(),
              ") must match x dtype (", x.scalar_type(), ")");
  TORCH_CHECK(scales.is_contiguous() && qzeros.is_contiguous(),
              "tinyops.linear_w4a16: scales and qzeros must be contiguous");
  TORCH_CHECK(scales.dim() == 2, "tinyops.linear_w4a16: scales must be 2-D (K/G, N), got ",
              scales.sizes());
  TORCH_CHECK(qzeros.scalar_type() == at::kInt,
              "tinyops.linear_w4a16: qzeros must be int32, got ", qzeros.scalar_type());
  TORCH_CHECK(qzeros.dim() == 2, "tinyops.linear_w4a16: qzeros must be 2-D (K/G, N/8), got ",
              qzeros.sizes());
  const int64_t K = qweight.size(0);
  const int64_t J = qweight.size(1);
  const int64_t N = J * 8;
  TORCH_CHECK(K > 0, "tinyops.linear_w4a16: K must be positive, got ", K);
  TORCH_CHECK(x.size(x.dim() - 1) == K, "tinyops.linear_w4a16: x last dim (",
              x.size(x.dim() - 1), ") must match qweight K (", K, ")");
  TORCH_CHECK(scales.size(1) == N, "tinyops.linear_w4a16: scales N dim (", scales.size(1),
              ") must equal qweight columns * 8 (", N, ")");
  TORCH_CHECK(qzeros.size(0) == scales.size(0) && qzeros.size(1) == J,
              "tinyops.linear_w4a16: qzeros must have shape (", scales.size(0), ", ", J,
              "), got ", qzeros.sizes());
  const int64_t groups = scales.size(0);
  TORCH_CHECK(groups > 0 && K % groups == 0, "tinyops.linear_w4a16: K (", K,
              ") must be divisible by the group count (", groups, ")");
  const int64_t G = K / groups;
  const at::ScalarType od = out_dtype.value_or(at::kFloat);
  TORCH_CHECK(od == at::kFloat || od == at::kHalf || od == at::kBFloat16,
              "tinyops.linear_w4a16: unsupported out_dtype ", od,
              " (expected float32, float16 or bfloat16)");
  int bias_code = 0;
  if (bias.has_value()) {
    const torch::Tensor& b = *bias;
    TORCH_CHECK(b.device() == x.device(),
                "tinyops.linear_w4a16: bias must be on the same device as x");
    TORCH_CHECK(b.dim() == 1 && b.size(0) == N, "tinyops.linear_w4a16: bias must be 1-D (", N,
                "), got ", b.sizes());
    TORCH_CHECK(b.is_contiguous(), "tinyops.linear_w4a16: bias must be contiguous");
    TORCH_CHECK(b.scalar_type() == at::kFloat || b.scalar_type() == at::kHalf ||
                    b.scalar_type() == at::kBFloat16,
                "tinyops.linear_w4a16: unsupported bias dtype ", b.scalar_type(),
                " (expected float32, float16 or bfloat16)");
    bias_code = b.scalar_type() == at::kFloat ? 0 : (b.scalar_type() == at::kHalf ? 1 : 2);
  }
  const void* bias_ptr = bias.has_value() ? bias->data_ptr() : nullptr;

  std::vector<int64_t> out_shape(x.sizes().begin(), x.sizes().end() - 1);
  out_shape.push_back(N);
  torch::Tensor out = torch::empty(out_shape, x.options().dtype(od));
  const int64_t M = x.numel() / K;
  if (M == 0 || N == 0) {
    return out;
  }

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (x.scalar_type() == at::kFloat) {
      if (od == at::kFloat) {
        LaunchW4A16F32Cuda<float>(x.data_ptr<float>(), qweight.data_ptr<int32_t>(),
                                  scales.data_ptr<float>(), qzeros.data_ptr<int32_t>(), bias_ptr,
                                  bias_code, out.data_ptr<float>(), M, N, K, G, J, stream);
      } else if (od == at::kHalf) {
        LaunchW4A16F32Cuda<at::Half>(x.data_ptr<float>(), qweight.data_ptr<int32_t>(),
                                     scales.data_ptr<float>(), qzeros.data_ptr<int32_t>(), bias_ptr,
                                     bias_code, out.data_ptr<at::Half>(), M, N, K, G, J, stream);
      } else {
        LaunchW4A16F32Cuda<at::BFloat16>(
            x.data_ptr<float>(), qweight.data_ptr<int32_t>(), scales.data_ptr<float>(),
            qzeros.data_ptr<int32_t>(), bias_ptr, bias_code, out.data_ptr<at::BFloat16>(), M, N, K,
            G, J, stream);
      }
    } else if (x.scalar_type() == at::kHalf) {
      LaunchW4A16Cuda<at::Half>(x.data_ptr<at::Half>(), qweight.data_ptr<int32_t>(),
                                scales.data_ptr<at::Half>(), qzeros.data_ptr<int32_t>(), bias_ptr,
                                bias_code, out.data_ptr(), od, M, N, K, G, J, stream);
    } else {
      LaunchW4A16Cuda<at::BFloat16>(x.data_ptr<at::BFloat16>(), qweight.data_ptr<int32_t>(),
                                    scales.data_ptr<at::BFloat16>(), qzeros.data_ptr<int32_t>(),
                                    bias_ptr, bias_code, out.data_ptr(), od, M, N, K, G, J,
                                    stream);
    }
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }

  if (x.scalar_type() == at::kFloat) {
    DispatchCpuOut<float>(x.data_ptr<float>(), qweight.data_ptr<int32_t>(),
                          scales.data_ptr<float>(), qzeros.data_ptr<int32_t>(), bias_ptr,
                          bias_code, out.data_ptr(), od, M, N, K, G, J);
  } else if (x.scalar_type() == at::kHalf) {
    DispatchCpuOut<at::Half>(x.data_ptr<at::Half>(), qweight.data_ptr<int32_t>(),
                             scales.data_ptr<at::Half>(), qzeros.data_ptr<int32_t>(), bias_ptr,
                             bias_code, out.data_ptr(), od, M, N, K, G, J);
  } else {
    DispatchCpuOut<at::BFloat16>(x.data_ptr<at::BFloat16>(), qweight.data_ptr<int32_t>(),
                                 scales.data_ptr<at::BFloat16>(), qzeros.data_ptr<int32_t>(),
                                 bias_ptr, bias_code, out.data_ptr(), od, M, N, K, G, J);
  }
  return out;
}

}  // namespace tinyops
