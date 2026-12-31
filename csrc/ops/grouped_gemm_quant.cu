/*!
 * \file tinyops/ops/grouped_gemm_quant.cu
 * \brief Quantized grouped expert GEMMs for MoE (W8A8 and AWQ W4A8 int8).
 *
 * Block b (rows [b * block_m, (b + 1) * block_m)) uses expert e = expert_ids[b]:
 *
 *   W8A8:
 *     y[r, n] = fp32(sum_k x_q[r, k] * w_q[e, n, k])
 *               * (x_scale[r] * w_scale[e, n]) + bias[e, n]
 *
 *   W4A8 (AWQ int4 weight unpacked to int8 q - zp, per-group scaling):
 *     y[r, n] = sum_g (sum_{k in g} x_q[r, k] * (q[e, k, n] - zp[e, g, n]))
 *               * w_scales[e, g, n] * x_scale[r or (r, g)] + bias[e, n]
 *
 * The int8 dot products accumulate exactly in int32 through Tensor Core
 * ``mma.sync.m16n8k32`` (W8A8: per output tile; W4A8: per k-tile, flushed into
 * fp32 at every group boundary), and the result is rounded once to out_dtype.
 * Blocks with expert id < 0 / >= E, blocks starting at or after ``num_rows``
 * and rows at/after ``num_rows`` are zero-filled (without bias).
 *
 * Tiles: BN = 64, BK = 32, 4 warps; BM = block_m in {16, 32, 64}. The Tensor
 * Core path requires ``block_m`` in {16, 32, 64} (and K % 32 == 0 for W8A8,
 * group_size % 32 == 0 for W4A8); other shapes use a naive scalar kernel.
 */
#include <algorithm>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <cuda_runtime.h>

#include "tinyops/awq.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

constexpr int kThreads = 128;
constexpr int kBN = 64;
constexpr int kBK = 32;
// Row stride (in 4-byte words) of the shared-memory A / B tiles: BK = 32 int8
// bytes = 8 words plus 4 words of padding. With stride 12 the ldmatrix
// fragments {row * 12 + word} map to distinct bank groups, conflict free.
constexpr int kStrideWords = 12;

__host__ __device__ __forceinline__ int64_t ReadIndex(const void* ptr, int64_t i, bool is64) {
  return is64 ? reinterpret_cast<const int64_t*>(ptr)[i]
              : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

// Store two consecutive outputs at row[col], row[col + 1] (only the first when
// col + 1 >= N), using the vector store only when the address is aligned.
template <typename out_t>
__device__ __forceinline__ void StoreOutPairChecked(out_t* row, int64_t col, int64_t N, float v0,
                                                    float v1) {
  if (col + 1 < N &&
      (reinterpret_cast<uintptr_t>(row + col) & static_cast<uintptr_t>(2 * sizeof(out_t) - 1)) ==
          0) {
    StoreOut2<out_t>(row + col, v0, v1);
  } else {
    row[col] = static_cast<out_t>(v0);
    if (col + 1 < N) {
      row[col + 1] = static_cast<out_t>(v1);
    }
  }
}

// Load a pair of bias values (second is 0 past ``remaining`` = N - col), using
// the vector load only when aligned.
__device__ __forceinline__ void LoadBiasPairChecked(const void* bias, int64_t idx,
                                                    int64_t remaining, int bias_code, float* b0,
                                                    float* b1) {
  const int elem = bias_code == 0 ? 4 : 2;
  const uintptr_t addr =
      reinterpret_cast<uintptr_t>(static_cast<const uint8_t*>(bias) + idx * elem);
  if (remaining >= 2 && (addr & static_cast<uintptr_t>(2 * elem - 1)) == 0) {
    LoadBias2(bias, idx, bias_code, b0, b1);
  } else {
    *b0 = LoadBias1(bias, idx, bias_code);
    *b1 = remaining >= 2 ? LoadBias1(bias, idx + 1, bias_code) : 0.0f;
  }
}

// ---------------------------------------------------------------------------
// CUDA: W8A8 Tensor Core kernel
// ---------------------------------------------------------------------------
template <typename out_t, int BM>
__global__ void GroupedGemmW8A8Kernel(const int8_t* __restrict__ xq,
                                      const float* __restrict__ x_scale,
                                      const int8_t* __restrict__ wq,
                                      const float* __restrict__ w_scale,
                                      const void* __restrict__ bias, int bias_code,
                                      const void* __restrict__ expert_ids, bool ids64,
                                      const void* __restrict__ num_rows_ptr, bool nr64,
                                      out_t* __restrict__ y, int64_t M, int64_t N, int64_t K,
                                      int64_t E) {
  constexpr int kWarpsM = BM / 16;
  constexpr int kWarpsN = 4 / kWarpsM;
  constexpr int kNTiles = kBN / kWarpsN / 8;
  constexpr int kAWords = BM * (kBK / 4);
  constexpr int kAIter = kAWords / kThreads;
  constexpr int kBIter = kBK / 8;  // 4 words per 16-byte half-row

  __shared__ __align__(16) uint32_t sA[BM * kStrideWords];
  __shared__ __align__(16) uint32_t sB[kBN * kStrideWords];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  const int64_t block_id = static_cast<int64_t>(blockIdx.y);
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBN;
  const int64_t m0 = block_id * BM;
  const int64_t e = ReadIndex(expert_ids, block_id, ids64);
  const int64_t nr = num_rows_ptr != nullptr ? ReadIndex(num_rows_ptr, 0, nr64) : M;
  const int64_t limit = nr < M ? nr : M;

  const int row_a = warp_m * 16 + (lane & 15);
  const int col_a = (lane >> 4) * 4;
  const int row_b = warp_n * kNTiles * 8 + (lane & 7);
  const int col_b = (lane & 8) ? 4 : 0;

  const int64_t row_base = m0 + warp_m * 16;
  const int64_t col_base = n0 + warp_n * kNTiles * 8;
  const int64_t r0 = row_base + group_id;
  const int64_t r1 = r0 + 8;

  if (e < 0 || e >= E || m0 >= limit) {
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int64_t col = col_base + nt * 8 + tid_in_group * 2;
      if (col >= N) continue;
      if (r0 < M) StoreOutPairChecked<out_t>(y + r0 * N, col, N, 0.0f, 0.0f);
      if (r1 < M) StoreOutPairChecked<out_t>(y + r1 * N, col, N, 0.0f, 0.0f);
    }
    return;
  }

  // Per-thread B-tile ownership: output channel n = n0 + (tid & 63) and k half
  // kh = tid >> 6 (16 int8 values = 4 words of the 32-byte row).
  const int r_b = tid & (kBN - 1);
  const int kh = tid >> 6;
  const int64_t gn = n0 + r_b;
  const bool b_valid = gn < N;
  const int8_t* w_e = wq + e * N * K;
  const float* ws_e = w_scale + e * N;

  int32_t iacc[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[nt][i] = 0;
    }
  }

  for (int64_t k0 = 0; k0 < K; k0 += kBK) {
    // ---- Load the int8 activation tile A (BM x 32 bytes) ----
    uint32_t a_vals[kAIter];
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreads;
      const int ra = idx >> 3;
      const int cw = idx & 7;
      const int64_t gm = m0 + ra;
      a_vals[it] =
          gm < M ? *reinterpret_cast<const uint32_t*>(xq + gm * K + k0 + cw * 4) : 0u;
    }
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreads;
      const int ra = idx >> 3;
      const int cw = idx & 7;
      sA[ra * kStrideWords + cw] = a_vals[it];
    }

    // ---- Load the int8 weight tile B (64 x 32 bytes) ----
    if (b_valid) {
      const uint4 v = *reinterpret_cast<const uint4*>(w_e + gn * K + k0 + kh * 16);
      sB[r_b * kStrideWords + kh * kBIter + 0] = v.x;
      sB[r_b * kStrideWords + kh * kBIter + 1] = v.y;
      sB[r_b * kStrideWords + kh * kBIter + 2] = v.z;
      sB[r_b * kStrideWords + kh * kBIter + 3] = v.w;
    } else {
#pragma unroll
      for (int w = 0; w < kBIter; ++w) {
        sB[r_b * kStrideWords + kh * kBIter + w] = 0u;
      }
    }
    __syncthreads();

    // ---- int8 mma.m16n8k32 over the 32-wide k tile ----
    uint32_t a[4];
    LdMatrixX4(a, &sA[row_a * kStrideWords + col_a]);
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      uint32_t b[2];
      LdMatrixX2(b, &sB[(row_b + nt * 8) * kStrideWords + col_b]);
      MmaInt8::Run(iacc[nt], a, b);
    }
    __syncthreads();
  }

  // ---- Epilogue: scale in fp32, add bias, round once to out_t ----
  const float xs0 = r0 < limit ? x_scale[r0] : 0.0f;
  const float xs1 = r1 < limit ? x_scale[r1] : 0.0f;
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int64_t col = col_base + nt * 8 + tid_in_group * 2;
    if (col >= N) continue;
    const float ws0 = ws_e[col];
    const float ws1 = col + 1 < N ? ws_e[col + 1] : 0.0f;
    float b0 = 0.0f;
    float b1 = 0.0f;
    if (bias != nullptr) {
      LoadBiasPairChecked(bias, e * N + col, N - col, bias_code, &b0, &b1);
    }
    if (r0 < M) {
      const bool v = r0 < limit;
      const float v0 = v ? static_cast<float>(iacc[nt][0]) * (xs0 * ws0) + b0 : 0.0f;
      const float v1 = v ? static_cast<float>(iacc[nt][1]) * (xs0 * ws1) + b1 : 0.0f;
      StoreOutPairChecked<out_t>(y + r0 * N, col, N, v0, v1);
    }
    if (r1 < M) {
      const bool v = r1 < limit;
      const float v0 = v ? static_cast<float>(iacc[nt][2]) * (xs1 * ws0) + b0 : 0.0f;
      const float v1 = v ? static_cast<float>(iacc[nt][3]) * (xs1 * ws1) + b1 : 0.0f;
      StoreOutPairChecked<out_t>(y + r1 * N, col, N, v0, v1);
    }
  }
}

// Wide W8A8 Tensor Core kernel for block_m == 64: BN = 128 (8 warps) or 256
// (16 warps), halving / quartering the number of x re-reads across N tiles.
// Each 32-wide int8 K tile is prefetched into registers via 16-byte loads and
// overlapped with the current tile's mma.sync.m16n8k32 (exact int32
// accumulation, fp32 scale/bias epilogue rounded once to out_t).
template <typename out_t, int kBNW, int kThreadsW>
__global__ void GroupedGemmW8A8WideKernel(const int8_t* __restrict__ xq,
                                          const float* __restrict__ x_scale,
                                          const int8_t* __restrict__ wq,
                                          const float* __restrict__ w_scale,
                                          const void* __restrict__ bias, int bias_code,
                                          const void* __restrict__ expert_ids, bool ids64,
                                          const void* __restrict__ num_rows_ptr, bool nr64,
                                          out_t* __restrict__ y, int64_t M, int64_t N, int64_t K,
                                          int64_t E) {
  constexpr int kBM = 64;
  constexpr int kBK = 32;
  constexpr int kStride = 12;
  constexpr int kWarps = kThreadsW / 32;
  constexpr int kWarpsM = kBM / 16;
  constexpr int kWarpsN = kWarps / kWarpsM;
  constexpr int kNTiles = kBNW / kWarpsN / 8;
  static_assert(kNTiles == 8, "wide W8A8 kernel expects a 16x64 per-warp tile");
  constexpr int kAChunks = kBM * 2;
  constexpr int kBChunks = kBNW * 2;

  __shared__ __align__(16) uint32_t sA[kBM * kStride];
  __shared__ __align__(16) uint32_t sB[kBNW * kStride];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  const int64_t block_id = static_cast<int64_t>(blockIdx.y);
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBNW;
  const int64_t m0 = block_id * kBM;
  const int64_t e = ReadIndex(expert_ids, block_id, ids64);
  const int64_t nr = num_rows_ptr != nullptr ? ReadIndex(num_rows_ptr, 0, nr64) : M;
  const int64_t limit = nr < M ? nr : M;

  const int row_a = warp_m * 16 + (lane & 15);
  const int col_a = (lane >> 4) * 4;
  const int row_b = warp_n * kNTiles * 8 + (lane & 7);
  const int col_b = (lane & 8) ? 4 : 0;

  const int64_t row_base = m0 + warp_m * 16;
  const int64_t col_base = n0 + warp_n * kNTiles * 8;
  const int64_t r0 = row_base + group_id;
  const int64_t r1 = r0 + 8;

  if (e < 0 || e >= E || m0 >= limit) {
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int64_t col = col_base + nt * 8 + tid_in_group * 2;
      if (col >= N) continue;
      if (r0 < M) StoreOutPairChecked<out_t>(y + r0 * N, col, N, 0.0f, 0.0f);
      if (r1 < M) StoreOutPairChecked<out_t>(y + r1 * N, col, N, 0.0f, 0.0f);
    }
    return;
  }

  const int8_t* w_e = wq + e * N * K;
  const float* ws_e = w_scale + e * N;

  int32_t iacc[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[nt][i] = 0;
    }
  }

  auto mma_tile = [&]() {
    uint32_t a[4];
    LdMatrixX4(a, &sA[row_a * kStride + col_a]);
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      uint32_t b[2];
      LdMatrixX2(b, &sB[(row_b + nt * 8) * kStride + col_b]);
      MmaInt8::Run(iacc[nt], a, b);
    }
  };

  uint4 ra = make_uint4(0u, 0u, 0u, 0u);
  uint4 rb = make_uint4(0u, 0u, 0u, 0u);
  auto load_tile = [&](int64_t k0) {
    if (tid < kAChunks) {
      const int r = tid >> 1;
      const int cq = tid & 1;
      const int64_t gr = m0 + r;
      ra = gr < limit ? *reinterpret_cast<const uint4*>(xq + gr * K + k0 + cq * 16)
                      : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < kBChunks) {
      const int c = tid >> 1;
      const int cq = tid & 1;
      const int64_t gn = n0 + c;
      rb = gn < N ? *reinterpret_cast<const uint4*>(w_e + gn * K + k0 + cq * 16)
                  : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto store_tile = [&]() {
    if (tid < kAChunks) {
      const int r = tid >> 1;
      const int cq = tid & 1;
      uint32_t* dst = &sA[r * kStride + cq * 4];
      dst[0] = ra.x;
      dst[1] = ra.y;
      dst[2] = ra.z;
      dst[3] = ra.w;
    }
    if (tid < kBChunks) {
      const int c = tid >> 1;
      const int cq = tid & 1;
      uint32_t* dst = &sB[c * kStride + cq * 4];
      dst[0] = rb.x;
      dst[1] = rb.y;
      dst[2] = rb.z;
      dst[3] = rb.w;
    }
  };

  load_tile(0);
  for (int64_t k0 = 0; k0 < K; k0 += kBK) {
    store_tile();
    __syncthreads();
    if (k0 + kBK < K) {
      load_tile(k0 + kBK);
    }
    mma_tile();
    __syncthreads();
  }

  const float xs0 = r0 < limit ? x_scale[r0] : 0.0f;
  const float xs1 = r1 < limit ? x_scale[r1] : 0.0f;
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int64_t col = col_base + nt * 8 + tid_in_group * 2;
    if (col >= N) continue;
    const float ws0 = ws_e[col];
    const float ws1 = col + 1 < N ? ws_e[col + 1] : 0.0f;
    float b0 = 0.0f;
    float b1 = 0.0f;
    if (bias != nullptr) {
      LoadBiasPairChecked(bias, e * N + col, N - col, bias_code, &b0, &b1);
    }
    if (r0 < M) {
      const bool v = r0 < limit;
      const float v0 = v ? static_cast<float>(iacc[nt][0]) * (xs0 * ws0) + b0 : 0.0f;
      const float v1 = v ? static_cast<float>(iacc[nt][1]) * (xs0 * ws1) + b1 : 0.0f;
      StoreOutPairChecked<out_t>(y + r0 * N, col, N, v0, v1);
    }
    if (r1 < M) {
      const bool v = r1 < limit;
      const float v0 = v ? static_cast<float>(iacc[nt][2]) * (xs1 * ws0) + b0 : 0.0f;
      const float v1 = v ? static_cast<float>(iacc[nt][3]) * (xs1 * ws1) + b1 : 0.0f;
      StoreOutPairChecked<out_t>(y + r1 * N, col, N, v0, v1);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: W8A8 naive fallback (odd K, unaligned tensors, other block_m)
// ---------------------------------------------------------------------------
template <typename out_t>
__global__ void GroupedGemmW8A8NaiveKernel(const int8_t* __restrict__ xq,
                                           const float* __restrict__ x_scale,
                                           const int8_t* __restrict__ wq,
                                           const float* __restrict__ w_scale,
                                           const void* __restrict__ bias, int bias_code,
                                           const void* __restrict__ expert_ids, bool ids64,
                                           const void* __restrict__ num_rows_ptr, bool nr64,
                                           out_t* __restrict__ y, int64_t M, int64_t N, int64_t K,
                                           int64_t E, int64_t block_m) {
  const int64_t total = M * N;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t nr = num_rows_ptr != nullptr ? ReadIndex(num_rows_ptr, 0, nr64) : M;
  const int64_t limit = nr < M ? nr : M;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t r = idx / N;
    const int64_t n = idx - r * N;
    const int64_t b = r / block_m;
    const int64_t e = ReadIndex(expert_ids, b, ids64);
    if (e < 0 || e >= E || r >= limit) {
      y[idx] = static_cast<out_t>(0);
      continue;
    }
    const int8_t* xr = xq + r * K;
    const int8_t* wr = wq + (e * N + n) * K;
    int32_t acc = 0;
    for (int64_t k = 0; k < K; ++k) {
      acc += static_cast<int32_t>(xr[k]) * static_cast<int32_t>(wr[k]);
    }
    float val = static_cast<float>(acc) * (x_scale[r] * w_scale[e * N + n]);
    if (bias != nullptr) {
      val += LoadBias1(bias, e * N + n, bias_code);
    }
    y[idx] = static_cast<out_t>(val);
  }
}

// ---------------------------------------------------------------------------
// CUDA: W4A8 Tensor Core kernel
// ---------------------------------------------------------------------------
template <typename out_t, int BM>
__global__ void GroupedGemmW4A8Kernel(const int8_t* __restrict__ xq,
                                      const float* __restrict__ x_scale, int x_group,
                                      const int32_t* __restrict__ qweight,
                                      const float* __restrict__ w_scales,
                                      const int32_t* __restrict__ w_qzeros,
                                      const void* __restrict__ bias, int bias_code,
                                      const void* __restrict__ expert_ids, bool ids64,
                                      const void* __restrict__ num_rows_ptr, bool nr64,
                                      out_t* __restrict__ y, int64_t M, int64_t N, int64_t K,
                                      int64_t G, int64_t J, int64_t groups, int64_t E) {
  constexpr int kWarpsM = BM / 16;
  constexpr int kWarpsN = 4 / kWarpsM;
  constexpr int kNTiles = kBN / kWarpsN / 8;
  constexpr int kAWords = BM * (kBK / 4);
  constexpr int kAIter = kAWords / kThreads;
  constexpr int kBIter = kBK / 8;

  __shared__ __align__(16) uint32_t sA[BM * kStrideWords];
  __shared__ __align__(16) uint32_t sB[kBN * kStrideWords];
  __shared__ __align__(16) int32_t sRaw[kBK * 8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  const int64_t block_id = static_cast<int64_t>(blockIdx.y);
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBN;
  const int64_t m0 = block_id * BM;
  const int64_t e = ReadIndex(expert_ids, block_id, ids64);
  const int64_t nr = num_rows_ptr != nullptr ? ReadIndex(num_rows_ptr, 0, nr64) : M;
  const int64_t limit = nr < M ? nr : M;

  const int row_a = warp_m * 16 + (lane & 15);
  const int col_a = (lane >> 4) * 4;
  const int row_b = warp_n * kNTiles * 8 + (lane & 7);
  const int col_b = (lane & 8) ? 4 : 0;

  const int64_t row_base = m0 + warp_m * 16;
  const int64_t col_base = n0 + warp_n * kNTiles * 8;
  const int64_t r0 = row_base + group_id;
  const int64_t r1 = r0 + 8;

  if (e < 0 || e >= E || m0 >= limit) {
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int64_t col = col_base + nt * 8 + tid_in_group * 2;
      if (col >= N) continue;
      if (r0 < M) StoreOut2<out_t>(y + r0 * N + col, 0.0f, 0.0f);
      if (r1 < M) StoreOut2<out_t>(y + r1 * N + col, 0.0f, 0.0f);
    }
    return;
  }

  const int32_t* qw_e = qweight + e * K * J;
  const int32_t* qz_e = w_qzeros + e * groups * J;
  const float* ws_e = w_scales + e * groups * N;

  // Per-thread B-tile ownership: output channel n = n0 + (tid & 63) and k
  // half kh = tid >> 6 (16 int8 values = 4 words of the 32-byte row).
  const int r_b = tid & (kBN - 1);
  const int kh = tid >> 6;
  const int64_t gn = n0 + r_b;
  const int j_local = r_b >> 3;
  const int64_t j = gn >> 3;
  const int shift = AwqNibbleShift(static_cast<int>(gn & 7));
  const bool b_valid = gn < N;
  const int64_t j0 = n0 >> 3;

  int32_t iacc[kNTiles][4];
  float facc[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[nt][i] = 0;
      facc[nt][i] = 0.0f;
    }
  }

  // Raw AWQ int4 weight tile (32 k rows x 8 words = 1 KB) is loaded
  // cooperatively: each thread fetches two coalesced words instead of 16
  // strided ones (8x fewer load instructions / redundant sectors). The next
  // k-tile is prefetched into registers so its latency overlaps the unpack and
  // Tensor Core mma of the current tile.
  const int raw_row0 = tid >> 3;
  const int raw_w0 = tid & 7;
  const int raw_idx1 = tid + kThreads;
  const int raw_row1 = raw_idx1 >> 3;
  const int raw_w1 = raw_idx1 & 7;
  const bool raw_ok0 = j0 + raw_w0 < J;
  const bool raw_ok1 = j0 + raw_w1 < J;
  const int64_t tiles_per_group = G / kBK;
  const int64_t num_tiles = K / kBK;
  int32_t raw0 = raw_ok0 ? qw_e[raw_row0 * J + j0 + raw_w0] : 0;
  int32_t raw1 = raw_ok1 ? qw_e[raw_row1 * J + j0 + raw_w1] : 0;
  int64_t cur_g = -1;
  int z0 = 0;
  for (int64_t t = 0; t < num_tiles; ++t) {
    const int64_t k0 = t * kBK;
    const int64_t g = t / tiles_per_group;

    // ---- Load the int8 activation tile A (BM x 32 bytes) ----
    uint32_t a_vals[kAIter];
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreads;
      const int ra = idx >> 3;
      const int cw = idx & 7;
      const int64_t gm = m0 + ra;
      a_vals[it] = gm < M ? *reinterpret_cast<const uint32_t*>(xq + gm * K + k0 + cw * 4) : 0u;
    }
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreads;
      const int ra = idx >> 3;
      const int cw = idx & 7;
      sA[ra * kStrideWords + cw] = a_vals[it];
    }

    // ---- Stage the prefetched raw int4 tile in shared memory ----
    sRaw[raw_row0 * 8 + raw_w0] = raw0;
    sRaw[raw_row1 * 8 + raw_w1] = raw1;
    int32_t next0 = 0;
    int32_t next1 = 0;
    if (t + 1 < num_tiles) {
      const int64_t k_next = k0 + kBK;
      if (raw_ok0) next0 = qw_e[(k_next + raw_row0) * J + j0 + raw_w0];
      if (raw_ok1) next1 = qw_e[(k_next + raw_row1) * J + j0 + raw_w1];
    }
    if (b_valid && g != cur_g) {
      cur_g = g;
      z0 = (qz_e[g * J + j] >> shift) & 0xF;
    }
    __syncthreads();

    // ---- Unpack the raw int4 tile into sB (int8, q - zp) ----
    if (b_valid) {
      const int32_t* rp = &sRaw[kh * 16 * 8 + j_local];
#pragma unroll
      for (int w = 0; w < kBIter; ++w) {
        const uint32_t v0 =
            static_cast<uint32_t>(((rp[(4 * w + 0) * 8] >> shift) & 0xF) - z0) & 0xFFu;
        const uint32_t v1 =
            static_cast<uint32_t>(((rp[(4 * w + 1) * 8] >> shift) & 0xF) - z0) & 0xFFu;
        const uint32_t v2 =
            static_cast<uint32_t>(((rp[(4 * w + 2) * 8] >> shift) & 0xF) - z0) & 0xFFu;
        const uint32_t v3 =
            static_cast<uint32_t>(((rp[(4 * w + 3) * 8] >> shift) & 0xF) - z0) & 0xFFu;
        sB[r_b * kStrideWords + kh * kBIter + w] = v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
      }
    } else {
#pragma unroll
      for (int w = 0; w < kBIter; ++w) {
        sB[r_b * kStrideWords + kh * kBIter + w] = 0u;
      }
    }
    __syncthreads();

    // ---- int8 mma.m16n8k32 over the 32-wide k tile ----
    uint32_t a[4];
    LdMatrixX4(a, &sA[row_a * kStrideWords + col_a]);
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      uint32_t b[2];
      LdMatrixX2(b, &sB[(row_b + nt * 8) * kStrideWords + col_b]);
      MmaInt8::Run(iacc[nt], a, b);
    }
    __syncthreads();
    raw0 = next0;
    raw1 = next1;

    if ((t + 1) % tiles_per_group == 0) {
      // ---- Flush the group's int32 accumulator into fp32 ----
      float xs0;
      float xs1;
      if (x_group) {
        xs0 = r0 < limit ? x_scale[r0 * groups + g] : 0.0f;
        xs1 = r1 < limit ? x_scale[r1 * groups + g] : 0.0f;
      } else {
        xs0 = r0 < limit ? x_scale[r0] : 0.0f;
        xs1 = r1 < limit ? x_scale[r1] : 0.0f;
      }
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        const int64_t col = col_base + nt * 8 + tid_in_group * 2;
        float ws0 = 0.0f;
        float ws1 = 0.0f;
        if (col < N) {
          ws0 = ws_e[g * N + col];
          ws1 = ws_e[g * N + col + 1];
        }
        facc[nt][0] += static_cast<float>(iacc[nt][0]) * (ws0 * xs0);
        facc[nt][1] += static_cast<float>(iacc[nt][1]) * (ws1 * xs0);
        facc[nt][2] += static_cast<float>(iacc[nt][2]) * (ws0 * xs1);
        facc[nt][3] += static_cast<float>(iacc[nt][3]) * (ws1 * xs1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          iacc[nt][i] = 0;
        }
      }
    }
  }

  // ---- Epilogue: add bias in fp32 and round once to out_t ----
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int64_t col = col_base + nt * 8 + tid_in_group * 2;
    if (col >= N) continue;
    float b0 = 0.0f;
    float b1 = 0.0f;
    if (bias != nullptr) {
      LoadBias2(bias, e * N + col, bias_code, &b0, &b1);
    }
    if (r0 < M) {
      const float v0 = r0 < limit ? facc[nt][0] + b0 : 0.0f;
      const float v1 = r0 < limit ? facc[nt][1] + b1 : 0.0f;
      StoreOut2<out_t>(y + r0 * N + col, v0, v1);
    }
    if (r1 < M) {
      const float v0 = r1 < limit ? facc[nt][2] + b0 : 0.0f;
      const float v1 = r1 < limit ? facc[nt][3] + b1 : 0.0f;
      StoreOut2<out_t>(y + r1 * N + col, v0, v1);
    }
  }
}

// Wide W4A8 Tensor Core kernel for block_m == 64: BN = 128 (8 warps) or 256
// (16 warps). Same per-thread B ownership as the BN=64 kernel (one output
// channel and one 16-row k-half), so each thread unpacks 4 words; widening BN
// halves/quarters x re-reads and amortizes the sRaw staging syncs over more
// warps. Raw AWQ int4 words for the next k tile are prefetched into registers.
template <typename out_t, int kBNW, int kThreadsW>
__global__ void GroupedGemmW4A8WideKernel(const int8_t* __restrict__ xq,
                                          const float* __restrict__ x_scale, int x_group,
                                          const int32_t* __restrict__ qweight,
                                          const float* __restrict__ w_scales,
                                          const int32_t* __restrict__ w_qzeros,
                                          const void* __restrict__ bias, int bias_code,
                                          const void* __restrict__ expert_ids, bool ids64,
                                          const void* __restrict__ num_rows_ptr, bool nr64,
                                          out_t* __restrict__ y, int64_t M, int64_t N, int64_t K,
                                          int64_t G, int64_t J, int64_t groups, int64_t E) {
  constexpr int kBM = 64;
  constexpr int kWarps = kThreadsW / 32;
  constexpr int kWarpsM = kBM / 16;
  constexpr int kWarpsN = kWarps / kWarpsM;
  constexpr int kNTiles = kBNW / kWarpsN / 8;
  static_assert(kNTiles == 8, "wide W4A8 kernel expects a 16x64 per-warp tile");
  constexpr int kStride = 12;
  constexpr int kRawWidth = kBNW / 8;
  constexpr int kAWords = kBM * (kBK / 4);
  constexpr int kAIter = (kAWords + kThreadsW - 1) / kThreadsW;
  constexpr int kBIter = kBK / 8;

  __shared__ __align__(16) uint32_t sA[kBM * kStride];
  __shared__ __align__(16) uint32_t sB[kBNW * kStride];
  __shared__ __align__(16) int32_t sRaw[kBK * kRawWidth];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  const int64_t block_id = static_cast<int64_t>(blockIdx.y);
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBNW;
  const int64_t m0 = block_id * kBM;
  const int64_t e = ReadIndex(expert_ids, block_id, ids64);
  const int64_t nr = num_rows_ptr != nullptr ? ReadIndex(num_rows_ptr, 0, nr64) : M;
  const int64_t limit = nr < M ? nr : M;

  const int row_a = warp_m * 16 + (lane & 15);
  const int col_a = (lane >> 4) * 4;
  const int row_b = warp_n * kNTiles * 8 + (lane & 7);
  const int col_b = (lane & 8) ? 4 : 0;

  const int64_t row_base = m0 + warp_m * 16;
  const int64_t col_base = n0 + warp_n * kNTiles * 8;
  const int64_t r0 = row_base + group_id;
  const int64_t r1 = r0 + 8;

  if (e < 0 || e >= E || m0 >= limit) {
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int64_t col = col_base + nt * 8 + tid_in_group * 2;
      if (col >= N) continue;
      if (r0 < M) StoreOut2<out_t>(y + r0 * N + col, 0.0f, 0.0f);
      if (r1 < M) StoreOut2<out_t>(y + r1 * N + col, 0.0f, 0.0f);
    }
    return;
  }

  const int32_t* qw_e = qweight + e * K * J;
  const int32_t* qz_e = w_qzeros + e * groups * J;
  const float* ws_e = w_scales + e * groups * N;

  const int r_b = tid & (kBNW - 1);
  const int kh = tid / kBNW;
  const int64_t gn = n0 + r_b;
  const int j_local = r_b >> 3;
  const int64_t j = gn >> 3;
  const int shift = AwqNibbleShift(static_cast<int>(gn & 7));
  const bool b_valid = gn < N;
  const int64_t j0 = n0 >> 3;

  int32_t iacc[kNTiles][4];
  float facc[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[nt][i] = 0;
      facc[nt][i] = 0.0f;
    }
  }

  const int raw_row0 = tid / kRawWidth;
  const int raw_w0 = tid % kRawWidth;
  const int raw_idx1 = tid + kThreadsW;
  const int raw_row1 = raw_idx1 / kRawWidth;
  const int raw_w1 = raw_idx1 % kRawWidth;
  const bool raw_ok0 = j0 + raw_w0 < J;
  const bool raw_ok1 = j0 + raw_w1 < J;
  const int64_t tiles_per_group = G / kBK;
  const int64_t num_tiles = K / kBK;
  int32_t raw0 = raw_ok0 ? qw_e[raw_row0 * J + j0 + raw_w0] : 0;
  int32_t raw1 = raw_ok1 ? qw_e[raw_row1 * J + j0 + raw_w1] : 0;
  int64_t cur_g = -1;
  int z0 = 0;
  for (int64_t t = 0; t < num_tiles; ++t) {
    const int64_t k0 = t * kBK;
    const int64_t g = t / tiles_per_group;

    uint32_t a_vals[kAIter];
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreadsW;
      if (idx < kAWords) {
        const int ra = idx >> 3;
        const int cw = idx & 7;
        const int64_t gm = m0 + ra;
        a_vals[it] =
            gm < limit ? *reinterpret_cast<const uint32_t*>(xq + gm * K + k0 + cw * 4) : 0u;
      }
    }
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreadsW;
      if (idx < kAWords) {
        const int ra = idx >> 3;
        const int cw = idx & 7;
        sA[ra * kStride + cw] = a_vals[it];
      }
    }

    sRaw[raw_row0 * kRawWidth + raw_w0] = raw0;
    sRaw[raw_row1 * kRawWidth + raw_w1] = raw1;
    int32_t next0 = 0;
    int32_t next1 = 0;
    if (t + 1 < num_tiles) {
      const int64_t k_next = k0 + kBK;
      if (raw_ok0) next0 = qw_e[(k_next + raw_row0) * J + j0 + raw_w0];
      if (raw_ok1) next1 = qw_e[(k_next + raw_row1) * J + j0 + raw_w1];
    }
    if (b_valid && g != cur_g) {
      cur_g = g;
      z0 = (qz_e[g * J + j] >> shift) & 0xF;
    }
    __syncthreads();

    if (b_valid) {
      const int32_t* rp = &sRaw[kh * 16 * kRawWidth + j_local];
#pragma unroll
      for (int w = 0; w < kBIter; ++w) {
        const uint32_t v0 =
            static_cast<uint32_t>(((rp[(4 * w + 0) * kRawWidth] >> shift) & 0xF) - z0) & 0xFFu;
        const uint32_t v1 =
            static_cast<uint32_t>(((rp[(4 * w + 1) * kRawWidth] >> shift) & 0xF) - z0) & 0xFFu;
        const uint32_t v2 =
            static_cast<uint32_t>(((rp[(4 * w + 2) * kRawWidth] >> shift) & 0xF) - z0) & 0xFFu;
        const uint32_t v3 =
            static_cast<uint32_t>(((rp[(4 * w + 3) * kRawWidth] >> shift) & 0xF) - z0) & 0xFFu;
        sB[r_b * kStride + kh * kBIter + w] = v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
      }
    } else {
#pragma unroll
      for (int w = 0; w < kBIter; ++w) {
        sB[r_b * kStride + kh * kBIter + w] = 0u;
      }
    }
    __syncthreads();

    uint32_t a[4];
    LdMatrixX4(a, &sA[row_a * kStride + col_a]);
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      uint32_t b[2];
      LdMatrixX2(b, &sB[(row_b + nt * 8) * kStride + col_b]);
      MmaInt8::Run(iacc[nt], a, b);
    }
    __syncthreads();
    raw0 = next0;
    raw1 = next1;

    if ((t + 1) % tiles_per_group == 0) {
      float xs0;
      float xs1;
      if (x_group) {
        xs0 = r0 < limit ? x_scale[r0 * groups + g] : 0.0f;
        xs1 = r1 < limit ? x_scale[r1 * groups + g] : 0.0f;
      } else {
        xs0 = r0 < limit ? x_scale[r0] : 0.0f;
        xs1 = r1 < limit ? x_scale[r1] : 0.0f;
      }
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        const int64_t col = col_base + nt * 8 + tid_in_group * 2;
        float ws0 = 0.0f;
        float ws1 = 0.0f;
        if (col < N) {
          ws0 = ws_e[g * N + col];
          ws1 = ws_e[g * N + col + 1];
        }
        facc[nt][0] += static_cast<float>(iacc[nt][0]) * (ws0 * xs0);
        facc[nt][1] += static_cast<float>(iacc[nt][1]) * (ws1 * xs0);
        facc[nt][2] += static_cast<float>(iacc[nt][2]) * (ws0 * xs1);
        facc[nt][3] += static_cast<float>(iacc[nt][3]) * (ws1 * xs1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          iacc[nt][i] = 0;
        }
      }
    }
  }

#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int64_t col = col_base + nt * 8 + tid_in_group * 2;
    if (col >= N) continue;
    float b0 = 0.0f;
    float b1 = 0.0f;
    if (bias != nullptr) {
      LoadBias2(bias, e * N + col, bias_code, &b0, &b1);
    }
    if (r0 < M) {
      const float v0 = r0 < limit ? facc[nt][0] + b0 : 0.0f;
      const float v1 = r0 < limit ? facc[nt][1] + b1 : 0.0f;
      StoreOut2<out_t>(y + r0 * N + col, v0, v1);
    }
    if (r1 < M) {
      const float v0 = r1 < limit ? facc[nt][2] + b0 : 0.0f;
      const float v1 = r1 < limit ? facc[nt][3] + b1 : 0.0f;
      StoreOut2<out_t>(y + r1 * N + col, v0, v1);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: W4A8 naive fallback (group sizes not aligned to BK, other block_m)
// ---------------------------------------------------------------------------
template <typename out_t>
__global__ void GroupedGemmW4A8NaiveKernel(const int8_t* __restrict__ xq,
                                           const float* __restrict__ x_scale, int x_group,
                                           const int32_t* __restrict__ qweight,
                                           const float* __restrict__ w_scales,
                                           const int32_t* __restrict__ w_qzeros,
                                           const void* __restrict__ bias, int bias_code,
                                           const void* __restrict__ expert_ids, bool ids64,
                                           const void* __restrict__ num_rows_ptr, bool nr64,
                                           out_t* __restrict__ y, int64_t M, int64_t N, int64_t K,
                                           int64_t G, int64_t J, int64_t groups, int64_t E,
                                           int64_t block_m) {
  const int64_t total = M * N;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t nr = num_rows_ptr != nullptr ? ReadIndex(num_rows_ptr, 0, nr64) : M;
  const int64_t limit = nr < M ? nr : M;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t r = idx / N;
    const int64_t n = idx - r * N;
    const int64_t b = r / block_m;
    const int64_t e = ReadIndex(expert_ids, b, ids64);
    if (e < 0 || e >= E || r >= limit) {
      y[idx] = static_cast<out_t>(0);
      continue;
    }
    const int64_t j = n >> 3;
    const int shift = AwqNibbleShift(static_cast<int>(n & 7));
    const int8_t* xr = xq + r * K;
    const int32_t* qw_e = qweight + e * K * J;
    const int32_t* qz_e = w_qzeros + e * groups * J;
    const float* ws_e = w_scales + e * groups * N;
    float acc = 0.0f;
    for (int64_t g = 0; g < groups; ++g) {
      const int z0 = (qz_e[g * J + j] >> shift) & 0xF;
      const int8_t* xg = xr + g * G;
      const int32_t* qg = qw_e + g * G * J + j;
      int32_t iacc = 0;
      for (int64_t k = 0; k < G; ++k) {
        const int q = (qg[k * J] >> shift) & 0xF;
        iacc += static_cast<int32_t>(xg[k]) * (q - z0);
      }
      const float xs = x_group ? x_scale[r * groups + g] : x_scale[r];
      acc += static_cast<float>(iacc) * (ws_e[g * N + n] * xs);
    }
    if (bias != nullptr) {
      acc += LoadBias1(bias, e * N + n, bias_code);
    }
    y[idx] = static_cast<out_t>(acc);
  }
}

// ---------------------------------------------------------------------------
// CUDA: W4A8 decode GEMV (block_m == 1, one expert row per block)
// ---------------------------------------------------------------------------
// Each block owns one assignment row r and a 64-channel output tile (8 AWQ
// words). Every warp covers a subset of the K rows of a quantization group:
// lanes are laid out as 4 consecutive k-rows x 8 consecutive AWQ words so each
// warp load is four 32-byte (fully used) sectors. Eight int32 accumulators per
// lane hold the 8 channels packed in its AWQ word; after each group the 4
// k-row lanes are shuffled together, scaled, and accumulated in fp32. The
// per-warp partial sums are reduced through shared memory at the end.
constexpr int kGemvWarps = 8;
constexpr int kGemvThreads = kGemvWarps * 32;
constexpr int kGemvUnroll = 4;

template <typename out_t>
__global__ void __launch_bounds__(kGemvThreads)
GroupedGemmW4A8GemvKernel(const int8_t* __restrict__ xq, const float* __restrict__ x_scale,
                          int x_group, const int32_t* __restrict__ qweight,
                          const float* __restrict__ w_scales, const int32_t* __restrict__ w_qzeros,
                          const void* __restrict__ bias, int bias_code,
                          const void* __restrict__ expert_ids, bool ids64,
                          const void* __restrict__ num_rows_ptr, bool nr64, out_t* __restrict__ y,
                          int64_t M, int64_t N, int64_t K, int64_t G, int64_t J, int64_t groups,
                          int64_t E) {
  extern __shared__ __align__(16) unsigned char smem[];
  int8_t* sx = reinterpret_cast<int8_t*>(smem);
  __shared__ float sp[kGemvWarps][64];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_grp = lane >> 3;
  const int word = lane & 7;
  const int64_t r = static_cast<int64_t>(blockIdx.y);
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 64;
  const int64_t e = ReadIndex(expert_ids, r, ids64);
  const int64_t nr = num_rows_ptr != nullptr ? ReadIndex(num_rows_ptr, 0, nr64) : M;
  const int64_t limit = nr < M ? nr : M;

  if (e < 0 || e >= E || r >= limit) {
    if (tid < 64 && n0 + tid < N) {
      y[r * N + n0 + tid] = static_cast<out_t>(0);
    }
    return;
  }

  // Stage the int8 activation row in shared memory (16-byte vectors).
  const int64_t xvec = K >> 4;
  const uint4* xv = reinterpret_cast<const uint4*>(xq + r * K);
  uint4* sxv = reinterpret_cast<uint4*>(sx);
  for (int64_t i = tid; i < xvec; i += kGemvThreads) {
    sxv[i] = xv[i];
  }
  __syncthreads();

  const int64_t j0 = n0 >> 3;
  const int64_t j = j0 + word;
  const bool j_valid = j < J;
  const int32_t* qw_e = qweight + e * K * J;
  const int32_t* qz_e = w_qzeros + e * groups * J;
  const float* ws_e = w_scales + e * groups * N;

  float facc[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    facc[c] = 0.0f;
  }

  for (int64_t g = 0; g < groups; ++g) {
    int32_t z[8];
    const int32_t qz = j_valid ? qz_e[g * J + j] : 0;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      z[c] = (qz >> AwqNibbleShift(c)) & 0xF;
    }
    int32_t iacc[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      iacc[c] = 0;
    }
    for (int64_t kl_base = warp * 4 + k_grp; kl_base < G;
         kl_base += kGemvWarps * 4 * kGemvUnroll) {
      int32_t qwords[kGemvUnroll];
      int xks[kGemvUnroll];
#pragma unroll
      for (int u = 0; u < kGemvUnroll; ++u) {
        const int64_t kl = kl_base + static_cast<int64_t>(u) * kGemvWarps * 4;
        const bool ok = kl < G;
        const int64_t k_row = g * G + (ok ? kl : 0);
        qwords[u] = (ok && j_valid) ? qw_e[k_row * J + j] : 0;
        xks[u] = ok ? static_cast<int>(sx[k_row]) : 0;
      }
#pragma unroll
      for (int u = 0; u < kGemvUnroll; ++u) {
        const int32_t qword = qwords[u];
        const int xk = xks[u];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const int q = (qword >> AwqNibbleShift(c)) & 0xF;
          iacc[c] += xk * (q - z[c]);
        }
      }
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      int32_t v = iacc[c];
      v += __shfl_down_sync(0xffffffffu, v, 16);
      v += __shfl_down_sync(0xffffffffu, v, 8);
      iacc[c] = v;
    }
    if (lane < 8 && j_valid) {
      const float xs = x_group ? x_scale[r * groups + g] : x_scale[r];
      const float* sp_g = ws_e + g * N + n0 + word * 8;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        facc[c] += static_cast<float>(iacc[c]) * (sp_g[c] * xs);
      }
    }
  }

  if (lane < 8) {
    float4* dst = reinterpret_cast<float4*>(&sp[warp][word * 8]);
    dst[0] = make_float4(facc[0], facc[1], facc[2], facc[3]);
    dst[1] = make_float4(facc[4], facc[5], facc[6], facc[7]);
  }
  __syncthreads();
  if (tid < 64 && n0 + tid < N) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kGemvWarps; ++w) {
      sum += sp[w][tid];
    }
    if (bias != nullptr) {
      sum += LoadBias1(bias, e * N + n0 + tid, bias_code);
    }
    y[r * N + n0 + tid] = static_cast<out_t>(sum);
  }
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename out_t>
void GroupedGemmW8A8Cpu(const int8_t* xq, const float* x_scale, const int8_t* wq,
                        const float* w_scale, const void* bias, int bias_code,
                        const void* expert_ids, bool ids64, int64_t num_rows, out_t* y, int64_t M,
                        int64_t N, int64_t K, int64_t E, int64_t block_m) {
  const int64_t num_blocks = CeilDiv(M, block_m);
  const int64_t limit = std::min(M, num_rows);
  for (int64_t b = 0; b < num_blocks; ++b) {
    const int64_t e = ReadIndex(expert_ids, b, ids64);
    const int64_t r0 = b * block_m;
    const int64_t r1 = std::min(M, r0 + block_m);
    if (e < 0 || e >= E || r0 >= limit) {
      std::fill(y + r0 * N, y + r1 * N, static_cast<out_t>(0));
      continue;
    }
    for (int64_t r = r0; r < r1; ++r) {
      out_t* yr = y + r * N;
      if (r >= limit) {
        std::fill(yr, yr + N, static_cast<out_t>(0));
        continue;
      }
      const int8_t* xr = xq + r * K;
      const float xs = x_scale[r];
      for (int64_t n = 0; n < N; ++n) {
        const int8_t* wr = wq + (e * N + n) * K;
        int32_t acc = 0;
        for (int64_t k = 0; k < K; ++k) {
          acc += static_cast<int32_t>(xr[k]) * static_cast<int32_t>(wr[k]);
        }
        float val = static_cast<float>(acc) * (xs * w_scale[e * N + n]);
        if (bias != nullptr) {
          val += HostLoadBiasValue(bias, e * N + n, bias_code);
        }
        yr[n] = static_cast<out_t>(val);
      }
    }
  }
}

template <typename out_t>
void GroupedGemmW4A8Cpu(const int8_t* xq, const float* x_scale, int x_group,
                        const int32_t* qweight, const float* w_scales, const int32_t* w_qzeros,
                        const void* bias, int bias_code, const void* expert_ids, bool ids64,
                        int64_t num_rows, out_t* y, int64_t M, int64_t N, int64_t K, int64_t G,
                        int64_t J, int64_t groups, int64_t E, int64_t block_m) {
  const int64_t num_blocks = CeilDiv(M, block_m);
  const int64_t limit = std::min(M, num_rows);
  for (int64_t b = 0; b < num_blocks; ++b) {
    const int64_t e = ReadIndex(expert_ids, b, ids64);
    const int64_t r0 = b * block_m;
    const int64_t r1 = std::min(M, r0 + block_m);
    if (e < 0 || e >= E || r0 >= limit) {
      std::fill(y + r0 * N, y + r1 * N, static_cast<out_t>(0));
      continue;
    }
    const int32_t* qw_e = qweight + e * K * J;
    const int32_t* qz_e = w_qzeros + e * groups * J;
    const float* ws_e = w_scales + e * groups * N;
    for (int64_t r = r0; r < r1; ++r) {
      out_t* yr = y + r * N;
      if (r >= limit) {
        std::fill(yr, yr + N, static_cast<out_t>(0));
        continue;
      }
      const int8_t* xr = xq + r * K;
      for (int64_t n = 0; n < N; ++n) {
        const int64_t j = n >> 3;
        const int shift = AwqNibbleShift(static_cast<int>(n & 7));
        float acc = 0.0f;
        for (int64_t g = 0; g < groups; ++g) {
          const int z0 = (qz_e[g * J + j] >> shift) & 0xF;
          const int8_t* xg = xr + g * G;
          const int32_t* qg = qw_e + g * G * J + j;
          int32_t iacc = 0;
          for (int64_t k = 0; k < G; ++k) {
            const int q = (qg[k * J] >> shift) & 0xF;
            iacc += static_cast<int32_t>(xg[k]) * (q - z0);
          }
          const float xs = x_group ? x_scale[r * groups + g] : x_scale[r];
          acc += static_cast<float>(iacc) * (ws_e[g * N + n] * xs);
        }
        if (bias != nullptr) {
          acc += HostLoadBiasValue(bias, e * N + n, bias_code);
        }
        yr[n] = static_cast<out_t>(acc);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA launchers
// ---------------------------------------------------------------------------
template <typename out_t>
void LaunchGroupedGemmW8A8Cuda(const int8_t* xq, const float* x_scale, const int8_t* wq,
                               const float* w_scale, const void* bias, int bias_code,
                               const void* expert_ids, bool ids64, const void* num_rows_ptr,
                               bool nr64, out_t* y, int64_t M, int64_t N, int64_t K, int64_t E,
                               int64_t block_m, cudaStream_t stream) {
  const int64_t num_blocks = CeilDiv(M, block_m);
  const bool tiled = block_m == 16 || block_m == 32 || block_m == 64;
  if (tiled && K > 0 && K % kBK == 0 && IsAligned16(xq) && IsAligned16(wq) &&
      num_blocks <= 65535) {
    const dim3 grid(static_cast<unsigned int>(CeilDiv(N, kBN)),
                    static_cast<unsigned int>(num_blocks));
    if (block_m == 16) {
      GroupedGemmW8A8Kernel<out_t, 16><<<grid, kThreads, 0, stream>>>(
          xq, x_scale, wq, w_scale, bias, bias_code, expert_ids, ids64, num_rows_ptr, nr64, y, M, N,
          K, E);
    } else if (block_m == 32) {
      GroupedGemmW8A8Kernel<out_t, 32><<<grid, kThreads, 0, stream>>>(
          xq, x_scale, wq, w_scale, bias, bias_code, expert_ids, ids64, num_rows_ptr, nr64, y, M, N,
          K, E);
    } else {
      const int64_t tiles256 = CeilDiv(N, 256);
      if (num_blocks * tiles256 >= 64) {
        const dim3 wide_grid(static_cast<unsigned int>(tiles256),
                             static_cast<unsigned int>(num_blocks));
        GroupedGemmW8A8WideKernel<out_t, 256, 512><<<wide_grid, 512, 0, stream>>>(
            xq, x_scale, wq, w_scale, bias, bias_code, expert_ids, ids64, num_rows_ptr, nr64, y,
            M, N, K, E);
      } else {
        const dim3 wide_grid(static_cast<unsigned int>(CeilDiv(N, 128)),
                             static_cast<unsigned int>(num_blocks));
        GroupedGemmW8A8WideKernel<out_t, 128, 256><<<wide_grid, 256, 0, stream>>>(
            xq, x_scale, wq, w_scale, bias, bias_code, expert_ids, ids64, num_rows_ptr, nr64, y,
            M, N, K, E);
      }
    }
    return;
  }
  GroupedGemmW8A8NaiveKernel<out_t><<<NumBlocks(M * N), kThreadsPerBlock, 0, stream>>>(
      xq, x_scale, wq, w_scale, bias, bias_code, expert_ids, ids64, num_rows_ptr, nr64, y, M, N, K,
      E, block_m);
}

template <typename out_t>
void LaunchGroupedGemmW4A8Cuda(const int8_t* xq, const float* x_scale, int x_group,
                               const int32_t* qweight, const float* w_scales,
                               const int32_t* w_qzeros, const void* bias, int bias_code,
                               const void* expert_ids, bool ids64, const void* num_rows_ptr,
                               bool nr64, out_t* y, int64_t M, int64_t N, int64_t K, int64_t G,
                               int64_t J, int64_t groups, int64_t E, int64_t block_m,
                               cudaStream_t stream) {
  const int64_t num_blocks = CeilDiv(M, block_m);
  if (block_m == 1 && K % 16 == 0 && K <= 48 * 1024 && N > 0 && num_blocks <= 65535 &&
      IsAligned16(xq) && IsAligned16(qweight)) {
    const dim3 grid(static_cast<unsigned int>(CeilDiv(N, 64)),
                    static_cast<unsigned int>(num_blocks));
    GroupedGemmW4A8GemvKernel<out_t><<<grid, kGemvThreads, static_cast<size_t>(K), stream>>>(
        xq, x_scale, x_group, qweight, w_scales, w_qzeros, bias, bias_code, expert_ids, ids64,
        num_rows_ptr, nr64, y, M, N, K, G, J, groups, E);
    return;
  }
  const bool tiled = block_m == 16 || block_m == 32 || block_m == 64;
  if (tiled && G % kBK == 0 && num_blocks <= 65535) {
    const dim3 grid(static_cast<unsigned int>(CeilDiv(N, kBN)),
                    static_cast<unsigned int>(num_blocks));
    if (block_m == 16) {
      GroupedGemmW4A8Kernel<out_t, 16><<<grid, kThreads, 0, stream>>>(
          xq, x_scale, x_group, qweight, w_scales, w_qzeros, bias, bias_code, expert_ids, ids64,
          num_rows_ptr, nr64, y, M, N, K, G, J, groups, E);
    } else if (block_m == 32) {
      GroupedGemmW4A8Kernel<out_t, 32><<<grid, kThreads, 0, stream>>>(
          xq, x_scale, x_group, qweight, w_scales, w_qzeros, bias, bias_code, expert_ids, ids64,
          num_rows_ptr, nr64, y, M, N, K, G, J, groups, E);
    } else if (K > 0 && K % kBK == 0) {
      const int64_t tiles256 = CeilDiv(N, 256);
      if (num_blocks * tiles256 >= 64) {
        const dim3 wide_grid(static_cast<unsigned int>(tiles256),
                             static_cast<unsigned int>(num_blocks));
        GroupedGemmW4A8WideKernel<out_t, 256, 512><<<wide_grid, 512, 0, stream>>>(
            xq, x_scale, x_group, qweight, w_scales, w_qzeros, bias, bias_code, expert_ids, ids64,
            num_rows_ptr, nr64, y, M, N, K, G, J, groups, E);
      } else {
        const dim3 wide_grid(static_cast<unsigned int>(CeilDiv(N, 128)),
                             static_cast<unsigned int>(num_blocks));
        GroupedGemmW4A8WideKernel<out_t, 128, 256><<<wide_grid, 256, 0, stream>>>(
            xq, x_scale, x_group, qweight, w_scales, w_qzeros, bias, bias_code, expert_ids, ids64,
            num_rows_ptr, nr64, y, M, N, K, G, J, groups, E);
      }
    } else {
      GroupedGemmW4A8Kernel<out_t, 64><<<grid, kThreads, 0, stream>>>(
          xq, x_scale, x_group, qweight, w_scales, w_qzeros, bias, bias_code, expert_ids, ids64,
          num_rows_ptr, nr64, y, M, N, K, G, J, groups, E);
    }
    return;
  }
  GroupedGemmW4A8NaiveKernel<out_t><<<NumBlocks(M * N), kThreadsPerBlock, 0, stream>>>(
      xq, x_scale, x_group, qweight, w_scales, w_qzeros, bias, bias_code, expert_ids, ids64,
      num_rows_ptr, nr64, y, M, N, K, G, J, groups, E, block_m);
}

}  // namespace

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------
torch::Tensor GroupedGemmW8A8(const torch::Tensor& x_q, const torch::Tensor& x_scale,
                              const torch::Tensor& w_q, const torch::Tensor& w_scale,
                              const torch::Tensor& expert_ids, int64_t block_m,
                              const std::optional<torch::Tensor>& bias,
                              const std::optional<torch::Tensor>& num_rows,
                              const std::optional<at::ScalarType>& out_dtype) {
  TORCH_CHECK(x_q.is_cpu() || x_q.is_cuda(),
              "tinyops.grouped_gemm_w8a8: expected a CPU or CUDA tensor, got device ",
              x_q.device());
  TORCH_CHECK(x_q.scalar_type() == at::kChar, "tinyops.grouped_gemm_w8a8: x_q must be int8, got ",
              x_q.scalar_type());
  TORCH_CHECK(x_q.is_contiguous(), "tinyops.grouped_gemm_w8a8: x_q must be contiguous");
  TORCH_CHECK(x_q.dim() == 2, "tinyops.grouped_gemm_w8a8: x_q must be 2-D (M, K), got ",
              x_q.sizes());
  TORCH_CHECK(w_q.scalar_type() == at::kChar, "tinyops.grouped_gemm_w8a8: w_q must be int8, got ",
              w_q.scalar_type());
  TORCH_CHECK(w_q.is_contiguous(), "tinyops.grouped_gemm_w8a8: w_q must be contiguous");
  TORCH_CHECK(w_q.dim() == 3, "tinyops.grouped_gemm_w8a8: w_q must be 3-D (E, N, K), got ",
              w_q.sizes());
  TORCH_CHECK(w_q.device() == x_q.device() && x_scale.device() == x_q.device() &&
                  w_scale.device() == x_q.device(),
              "tinyops.grouped_gemm_w8a8: x_q, x_scale, w_q and w_scale must be on the same device");
  TORCH_CHECK(x_scale.scalar_type() == at::kFloat && w_scale.scalar_type() == at::kFloat,
              "tinyops.grouped_gemm_w8a8: x_scale and w_scale must be float32");
  TORCH_CHECK(x_scale.is_contiguous() && w_scale.is_contiguous(),
              "tinyops.grouped_gemm_w8a8: x_scale and w_scale must be contiguous");

  const int64_t M = x_q.size(0);
  const int64_t K = x_q.size(1);
  const int64_t E = w_q.size(0);
  const int64_t N = w_q.size(1);
  TORCH_CHECK(E >= 1, "tinyops.grouped_gemm_w8a8: w_q must have at least one expert");
  TORCH_CHECK(w_q.size(2) == K, "tinyops.grouped_gemm_w8a8: w_q K (", w_q.size(2),
              ") does not match x_q K (", K, ")");
  TORCH_CHECK(x_scale.dim() == 1 && x_scale.size(0) == M,
              "tinyops.grouped_gemm_w8a8: x_scale must have shape (", M, ",), got ",
              x_scale.sizes());
  TORCH_CHECK(w_scale.dim() == 2 && w_scale.size(0) == E && w_scale.size(1) == N,
              "tinyops.grouped_gemm_w8a8: w_scale must have shape (", E, ", ", N, "), got ",
              w_scale.sizes());
  TORCH_CHECK(block_m >= 1, "tinyops.grouped_gemm_w8a8: block_m must be >= 1, got ", block_m);
  const int64_t num_blocks = CeilDiv(M, block_m);
  TORCH_CHECK(expert_ids.is_contiguous(),
              "tinyops.grouped_gemm_w8a8: expert_ids must be contiguous");
  TORCH_CHECK(expert_ids.dim() == 1, "tinyops.grouped_gemm_w8a8: expert_ids must be 1-D");
  TORCH_CHECK(expert_ids.device() == x_q.device(),
              "tinyops.grouped_gemm_w8a8: expert_ids must be on the same device as x_q");
  TORCH_CHECK(expert_ids.scalar_type() == at::kInt || expert_ids.scalar_type() == at::kLong,
              "tinyops.grouped_gemm_w8a8: expert_ids must be int32 or int64, got ",
              expert_ids.scalar_type());
  TORCH_CHECK(expert_ids.numel() == num_blocks, "tinyops.grouped_gemm_w8a8: expert_ids length (",
              expert_ids.numel(), ") must equal ceil(M / block_m) = ", num_blocks);

  const at::ScalarType od = out_dtype.value_or(at::kFloat);
  TORCH_CHECK(od == at::kFloat || od == at::kHalf || od == at::kBFloat16,
              "tinyops.grouped_gemm_w8a8: unsupported out_dtype ", od,
              " (expected float32, float16 or bfloat16)");

  const void* bias_ptr = nullptr;
  int bias_code = 0;
  if (bias.has_value()) {
    const torch::Tensor& b = *bias;
    TORCH_CHECK(b.is_contiguous(), "tinyops.grouped_gemm_w8a8: bias must be contiguous");
    TORCH_CHECK(b.dim() == 2, "tinyops.grouped_gemm_w8a8: bias must be 2-D (E, N), got ",
                b.sizes());
    TORCH_CHECK(b.device() == x_q.device(),
                "tinyops.grouped_gemm_w8a8: bias must be on the same device as x_q");
    TORCH_CHECK(b.size(0) == E && b.size(1) == N, "tinyops.grouped_gemm_w8a8: bias shape ",
                b.sizes(), " does not match (E, N) = (", E, ", ", N, ")");
    TORCH_CHECK(b.scalar_type() == at::kFloat || b.scalar_type() == at::kHalf ||
                    b.scalar_type() == at::kBFloat16,
                "tinyops.grouped_gemm_w8a8: unsupported bias dtype ", b.scalar_type(),
                " (expected float32, float16 or bfloat16)");
    bias_ptr = b.data_ptr();
    bias_code = b.scalar_type() == at::kFloat ? 0 : (b.scalar_type() == at::kHalf ? 1 : 2);
  }

  int64_t cpu_num_rows = M;
  const void* nr_ptr = nullptr;
  bool nr64 = false;
  if (num_rows.has_value()) {
    const torch::Tensor& nr = *num_rows;
    TORCH_CHECK(nr.is_contiguous(), "tinyops.grouped_gemm_w8a8: num_rows must be contiguous");
    TORCH_CHECK(nr.numel() == 1,
                "tinyops.grouped_gemm_w8a8: num_rows must hold exactly one value");
    TORCH_CHECK(nr.device() == x_q.device(),
                "tinyops.grouped_gemm_w8a8: num_rows must be on the same device as x_q");
    TORCH_CHECK(nr.scalar_type() == at::kInt || nr.scalar_type() == at::kLong,
                "tinyops.grouped_gemm_w8a8: num_rows must be int32 or int64, got ",
                nr.scalar_type());
    if (!x_q.is_cuda()) {
      cpu_num_rows = nr.scalar_type() == at::kLong
                         ? *nr.data_ptr<int64_t>()
                         : static_cast<int64_t>(*nr.data_ptr<int32_t>());
    } else {
      nr_ptr = nr.data_ptr();
      nr64 = nr.scalar_type() == at::kLong;
    }
  }

  torch::Tensor y = torch::empty({M, N}, x_q.options().dtype(od));
  if (M == 0 || N == 0) {
    return y;
  }
  const bool ids64 = expert_ids.scalar_type() == at::kLong;

  if (x_q.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x_q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, od, "grouped_gemm_w8a8_cuda", [&] {
      if constexpr (!std::is_same_v<scalar_t, double>) {
        LaunchGroupedGemmW8A8Cuda<scalar_t>(
            x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(),
            w_scale.data_ptr<float>(), bias_ptr, bias_code, expert_ids.data_ptr(), ids64, nr_ptr,
            nr64, y.data_ptr<scalar_t>(), M, N, K, E, block_m, stream);
      }
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, od, "grouped_gemm_w8a8_cpu", [&] {
    if constexpr (!std::is_same_v<scalar_t, double>) {
      GroupedGemmW8A8Cpu<scalar_t>(
          x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(),
          w_scale.data_ptr<float>(), bias_ptr, bias_code, expert_ids.data_ptr(), ids64,
          cpu_num_rows, y.data_ptr<scalar_t>(), M, N, K, E, block_m);
    }
  });
  return y;
}

torch::Tensor GroupedGemmW4A8(const torch::Tensor& x_q, const torch::Tensor& x_scale,
                              const torch::Tensor& qweight, const torch::Tensor& w_scales,
                              const torch::Tensor& w_qzeros, const torch::Tensor& expert_ids,
                              int64_t block_m, const std::optional<torch::Tensor>& bias,
                              const std::optional<torch::Tensor>& num_rows,
                              const std::optional<at::ScalarType>& out_dtype) {
  TORCH_CHECK(x_q.is_cpu() || x_q.is_cuda(),
              "tinyops.grouped_gemm_w4a8: expected a CPU or CUDA tensor, got device ",
              x_q.device());
  TORCH_CHECK(x_q.scalar_type() == at::kChar, "tinyops.grouped_gemm_w4a8: x_q must be int8, got ",
              x_q.scalar_type());
  TORCH_CHECK(x_q.is_contiguous(), "tinyops.grouped_gemm_w4a8: x_q must be contiguous");
  TORCH_CHECK(x_q.dim() == 2, "tinyops.grouped_gemm_w4a8: x_q must be 2-D (M, K), got ",
              x_q.sizes());
  TORCH_CHECK(qweight.scalar_type() == at::kInt,
              "tinyops.grouped_gemm_w4a8: qweight must be int32, got ", qweight.scalar_type());
  TORCH_CHECK(qweight.is_contiguous(), "tinyops.grouped_gemm_w4a8: qweight must be contiguous");
  TORCH_CHECK(qweight.dim() == 3,
              "tinyops.grouped_gemm_w4a8: qweight must be 3-D (E, K, N/8), got ",
              qweight.sizes());
  TORCH_CHECK(w_qzeros.scalar_type() == at::kInt,
              "tinyops.grouped_gemm_w4a8: w_qzeros must be int32, got ", w_qzeros.scalar_type());
  TORCH_CHECK(w_qzeros.is_contiguous(), "tinyops.grouped_gemm_w4a8: w_qzeros must be contiguous");
  TORCH_CHECK(w_qzeros.dim() == 3,
              "tinyops.grouped_gemm_w4a8: w_qzeros must be 3-D (E, K/G, N/8), got ",
              w_qzeros.sizes());
  TORCH_CHECK(qweight.device() == x_q.device() && x_scale.device() == x_q.device() &&
                  w_scales.device() == x_q.device() && w_qzeros.device() == x_q.device(),
              "tinyops.grouped_gemm_w4a8: x_q, x_scale, qweight, w_scales and w_qzeros must be on "
              "the same device");
  TORCH_CHECK(x_scale.scalar_type() == at::kFloat && w_scales.scalar_type() == at::kFloat,
              "tinyops.grouped_gemm_w4a8: x_scale and w_scales must be float32");
  TORCH_CHECK(x_scale.is_contiguous() && w_scales.is_contiguous(),
              "tinyops.grouped_gemm_w4a8: x_scale and w_scales must be contiguous");
  TORCH_CHECK(w_scales.dim() == 3,
              "tinyops.grouped_gemm_w4a8: w_scales must be 3-D (E, K/G, N), got ",
              w_scales.sizes());

  const int64_t M = x_q.size(0);
  const int64_t E = qweight.size(0);
  const int64_t K = qweight.size(1);
  const int64_t J = qweight.size(2);
  const int64_t N = J * 8;
  TORCH_CHECK(E >= 1, "tinyops.grouped_gemm_w4a8: qweight must have at least one expert");
  TORCH_CHECK(K > 0, "tinyops.grouped_gemm_w4a8: K must be positive, got ", K);
  TORCH_CHECK(x_q.size(1) == K, "tinyops.grouped_gemm_w4a8: x_q K (", x_q.size(1),
              ") does not match qweight K (", K, ")");
  TORCH_CHECK(w_scales.size(0) == E && w_scales.size(2) == N,
              "tinyops.grouped_gemm_w4a8: w_scales must have shape (", E, ", K/G, ", N, "), got ",
              w_scales.sizes());
  const int64_t groups = w_scales.size(1);
  TORCH_CHECK(groups > 0 && K % groups == 0, "tinyops.grouped_gemm_w4a8: K (", K,
              ") must be divisible by the group count (", groups, ")");
  TORCH_CHECK(w_qzeros.size(0) == E && w_qzeros.size(1) == groups && w_qzeros.size(2) == J,
              "tinyops.grouped_gemm_w4a8: w_qzeros must have shape (", E, ", ", groups, ", ", J,
              "), got ", w_qzeros.sizes());
  const int64_t G = K / groups;

  int x_group = 0;
  if (x_scale.dim() == 1 && x_scale.size(0) == M) {
    x_group = 0;
  } else if (x_scale.dim() == 2 && x_scale.size(0) == M && x_scale.size(1) == groups) {
    x_group = 1;
  } else {
    TORCH_CHECK(false, "tinyops.grouped_gemm_w4a8: x_scale must have shape (", M, ") or (", M,
                ", ", groups, "), got ", x_scale.sizes());
  }

  TORCH_CHECK(block_m >= 1, "tinyops.grouped_gemm_w4a8: block_m must be >= 1, got ", block_m);
  const int64_t num_blocks = CeilDiv(M, block_m);
  TORCH_CHECK(expert_ids.is_contiguous(),
              "tinyops.grouped_gemm_w4a8: expert_ids must be contiguous");
  TORCH_CHECK(expert_ids.dim() == 1, "tinyops.grouped_gemm_w4a8: expert_ids must be 1-D");
  TORCH_CHECK(expert_ids.device() == x_q.device(),
              "tinyops.grouped_gemm_w4a8: expert_ids must be on the same device as x_q");
  TORCH_CHECK(expert_ids.scalar_type() == at::kInt || expert_ids.scalar_type() == at::kLong,
              "tinyops.grouped_gemm_w4a8: expert_ids must be int32 or int64, got ",
              expert_ids.scalar_type());
  TORCH_CHECK(expert_ids.numel() == num_blocks, "tinyops.grouped_gemm_w4a8: expert_ids length (",
              expert_ids.numel(), ") must equal ceil(M / block_m) = ", num_blocks);

  const at::ScalarType od = out_dtype.value_or(at::kFloat);
  TORCH_CHECK(od == at::kFloat || od == at::kHalf || od == at::kBFloat16,
              "tinyops.grouped_gemm_w4a8: unsupported out_dtype ", od,
              " (expected float32, float16 or bfloat16)");

  const void* bias_ptr = nullptr;
  int bias_code = 0;
  if (bias.has_value()) {
    const torch::Tensor& b = *bias;
    TORCH_CHECK(b.is_contiguous(), "tinyops.grouped_gemm_w4a8: bias must be contiguous");
    TORCH_CHECK(b.dim() == 2, "tinyops.grouped_gemm_w4a8: bias must be 2-D (E, N), got ",
                b.sizes());
    TORCH_CHECK(b.device() == x_q.device(),
                "tinyops.grouped_gemm_w4a8: bias must be on the same device as x_q");
    TORCH_CHECK(b.size(0) == E && b.size(1) == N, "tinyops.grouped_gemm_w4a8: bias shape ",
                b.sizes(), " does not match (E, N) = (", E, ", ", N, ")");
    TORCH_CHECK(b.scalar_type() == at::kFloat || b.scalar_type() == at::kHalf ||
                    b.scalar_type() == at::kBFloat16,
                "tinyops.grouped_gemm_w4a8: unsupported bias dtype ", b.scalar_type(),
                " (expected float32, float16 or bfloat16)");
    bias_ptr = b.data_ptr();
    bias_code = b.scalar_type() == at::kFloat ? 0 : (b.scalar_type() == at::kHalf ? 1 : 2);
  }

  int64_t cpu_num_rows = M;
  const void* nr_ptr = nullptr;
  bool nr64 = false;
  if (num_rows.has_value()) {
    const torch::Tensor& nr = *num_rows;
    TORCH_CHECK(nr.is_contiguous(), "tinyops.grouped_gemm_w4a8: num_rows must be contiguous");
    TORCH_CHECK(nr.numel() == 1,
                "tinyops.grouped_gemm_w4a8: num_rows must hold exactly one value");
    TORCH_CHECK(nr.device() == x_q.device(),
                "tinyops.grouped_gemm_w4a8: num_rows must be on the same device as x_q");
    TORCH_CHECK(nr.scalar_type() == at::kInt || nr.scalar_type() == at::kLong,
                "tinyops.grouped_gemm_w4a8: num_rows must be int32 or int64, got ",
                nr.scalar_type());
    if (!x_q.is_cuda()) {
      cpu_num_rows = nr.scalar_type() == at::kLong
                         ? *nr.data_ptr<int64_t>()
                         : static_cast<int64_t>(*nr.data_ptr<int32_t>());
    } else {
      nr_ptr = nr.data_ptr();
      nr64 = nr.scalar_type() == at::kLong;
    }
  }

  torch::Tensor y = torch::empty({M, N}, x_q.options().dtype(od));
  if (M == 0 || N == 0) {
    return y;
  }
  const bool ids64 = expert_ids.scalar_type() == at::kLong;

  if (x_q.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x_q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, od, "grouped_gemm_w4a8_cuda", [&] {
      if constexpr (!std::is_same_v<scalar_t, double>) {
        LaunchGroupedGemmW4A8Cuda<scalar_t>(
            x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), x_group,
            qweight.data_ptr<int32_t>(), w_scales.data_ptr<float>(),
            w_qzeros.data_ptr<int32_t>(), bias_ptr, bias_code, expert_ids.data_ptr(), ids64,
            nr_ptr, nr64, y.data_ptr<scalar_t>(), M, N, K, G, J, groups, E, block_m, stream);
      }
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, od, "grouped_gemm_w4a8_cpu", [&] {
    if constexpr (!std::is_same_v<scalar_t, double>) {
      GroupedGemmW4A8Cpu<scalar_t>(
          x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), x_group,
          qweight.data_ptr<int32_t>(), w_scales.data_ptr<float>(),
          w_qzeros.data_ptr<int32_t>(), bias_ptr, bias_code, expert_ids.data_ptr(), ids64,
          cpu_num_rows, y.data_ptr<scalar_t>(), M, N, K, G, J, groups, E, block_m);
    }
  });
  return y;
}

}  // namespace tinyops
