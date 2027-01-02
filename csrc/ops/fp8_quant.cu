/*!
 * \file tinyops/ops/fp8_quant.cu
 * \brief FP8 (E4M3FN) per-token-group quantization, scaled GEMM, and MXFP8
 * (E4M3 + E8M0 block-32 scale) quantization helpers.
 *
 * The scaled GEMM uses native FP8 Tensor Core mma.sync on SM89+/SM120 when
 * K % 128 == 0, and a software dequantizing fallback otherwise so it runs on
 * any CUDA architecture.
 */
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "tinyops/activation.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

constexpr float kFp8Max = 448.0f;

__host__ __device__ __forceinline__ float Fp8ToFloat(c10::Float8_e4m3fn v) {
  return static_cast<float>(v);
}

__host__ __device__ __forceinline__ c10::Float8_e4m3fn FloatToFp8(float v) {
  return c10::Float8_e4m3fn(v);
}

__host__ __device__ __forceinline__ float ClampF(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

__host__ __device__ __forceinline__ float CeilPow2(float v) {
  int e = 0;
  const float m = frexpf(v, &e);
  const int exp2 = (m == 0.5f) ? (e - 1) : e;
  return ldexpf(1.0f, exp2);
}

__host__ __device__ __forceinline__ int CeilLog2(float v) {
  int e = 0;
  const float m = frexpf(v, &e);
  return (m == 0.5f) ? (e - 1) : e;
}

template <typename T>
__host__ __device__ __forceinline__ float LoadT(const T* p, int64_t i) {
  return static_cast<float>(p[i]);
}

template <typename T>
__host__ __device__ __forceinline__ void StoreT(T* p, int64_t i, float v) {
  p[i] = static_cast<T>(v);
}

// ---------------------------------------------------------------------------
// per_token_group_quant_fp8
// ---------------------------------------------------------------------------
template <typename T>
__host__ __device__ __forceinline__ void QuantGroupFp8(const T* src, c10::Float8_e4m3fn* dst,
                                                       float* scale_out, int64_t group_size,
                                                       float eps, bool scale_ue8m0) {
  float amax = 0.0f;
  for (int64_t i = 0; i < group_size; ++i) {
    const float a = fabsf(LoadT(src, i));
    amax = a > amax ? a : amax;
  }
  float scale = (amax > eps ? amax : eps) / kFp8Max;
  if (scale_ue8m0) {
    scale = CeilPow2(scale);
  }
  const float inv = 1.0f / scale;
  for (int64_t i = 0; i < group_size; ++i) {
    const float q = ClampF(LoadT(src, i) * inv, -kFp8Max, kFp8Max);
    dst[i] = FloatToFp8(q);
  }
  *scale_out = scale;
}

constexpr int kQuantThreads = 256;
constexpr int kQuantWarps = kQuantThreads / 32;

// One warp per (row, group); lanes stride over the group and reduce amax with
// warp shuffles. Coalesced across lanes for both the source loads and the fp8
// stores, and handles any group_size.
template <typename T>
__global__ void PerTokenGroupQuantFp8Kernel(const T* __restrict__ x,
                                            c10::Float8_e4m3fn* __restrict__ q,
                                            float* __restrict__ scale, int64_t total_groups,
                                            int64_t dim, int64_t group_size, float eps,
                                            bool scale_ue8m0) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kQuantWarps + warp;
  if (idx >= total_groups) {
    return;
  }
  const int64_t ng = dim / group_size;
  const int64_t row = idx / ng;
  const int64_t g = idx - row * ng;
  const int64_t base = row * dim + g * group_size;
  const T* src = x + base;
  c10::Float8_e4m3fn* dst = q + base;
  float amax = 0.0f;
  for (int64_t d = lane; d < group_size; d += 32) {
    const float a = fabsf(LoadT(src, d));
    amax = a > amax ? a : amax;
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, amax, offset);
    amax = other > amax ? other : amax;
  }
  float sc = (amax > eps ? amax : eps) / kFp8Max;
  if (scale_ue8m0) {
    sc = CeilPow2(sc);
  }
  const float inv = 1.0f / sc;
  for (int64_t d = lane; d < group_size; d += 32) {
    dst[d] = FloatToFp8(ClampF(LoadT(src, d) * inv, -kFp8Max, kFp8Max));
  }
  if (lane == 0) {
    scale[idx] = sc;
  }
}

// Block-per-group variant for few large groups (e.g., per-token quantization
// with group_size == hidden_size during decode): all 256 threads cooperate on
// one group so the row is not serialized through a single warp.
template <typename T>
__global__ void PerTokenGroupQuantFp8BlockKernel(const T* __restrict__ x,
                                                 c10::Float8_e4m3fn* __restrict__ q,
                                                 float* __restrict__ scale,
                                                 int64_t total_groups, int64_t dim,
                                                 int64_t group_size, float eps,
                                                 bool scale_ue8m0) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t idx = static_cast<int64_t>(blockIdx.x);
  if (idx >= total_groups) {
    return;
  }
  const int64_t ng = dim / group_size;
  const int64_t row = idx / ng;
  const int64_t g = idx - row * ng;
  const int64_t base = row * dim + g * group_size;
  const T* src = x + base;
  c10::Float8_e4m3fn* dst = q + base;
  float amax = 0.0f;
  for (int64_t d = tid; d < group_size; d += kQuantThreads) {
    const float a = fabsf(LoadT(src, d));
    amax = a > amax ? a : amax;
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, amax, offset);
    amax = other > amax ? other : amax;
  }
  __shared__ float warp_max[kQuantWarps];
  if (lane == 0) {
    warp_max[warp] = amax;
  }
  __syncthreads();
  float group_max = 0.0f;
#pragma unroll
  for (int w = 0; w < kQuantWarps; ++w) {
    const float v = warp_max[w];
    group_max = v > group_max ? v : group_max;
  }
  float sc = (group_max > eps ? group_max : eps) / kFp8Max;
  if (scale_ue8m0) {
    sc = CeilPow2(sc);
  }
  const float inv = 1.0f / sc;
  for (int64_t d = tid; d < group_size; d += kQuantThreads) {
    dst[d] = FloatToFp8(ClampF(LoadT(src, d) * inv, -kFp8Max, kFp8Max));
  }
  if (tid == 0) {
    scale[idx] = sc;
  }
}

// ---------------------------------------------------------------------------
// mxfp8_group_quant / mxfp8_dequantize
// ---------------------------------------------------------------------------
template <typename T>
__host__ __device__ __forceinline__ void QuantMxfp8Block(const T* src, c10::Float8_e4m3fn* dst,
                                                         uint8_t* scale_out) {
  float amax = 0.0f;
  for (int i = 0; i < 32; ++i) {
    const float a = fabsf(LoadT(src, i));
    amax = a > amax ? a : amax;
  }
  const float floor_amax = 1.17549435e-38f;  // 2^-126
  amax = amax > floor_amax ? amax : floor_amax;
  const int e = CeilLog2(amax / kFp8Max);
  int biased = e + 127;
  if (biased < 0) biased = 0;
  if (biased > 254) biased = 254;
  const float scale = ldexpf(1.0f, biased - 127);
  const float inv = 1.0f / scale;
  for (int i = 0; i < 32; ++i) {
    const float q = ClampF(LoadT(src, i) * inv, -kFp8Max, kFp8Max);
    dst[i] = FloatToFp8(q);
  }
  *scale_out = static_cast<uint8_t>(biased);
}

// One warp per 32-element MXFP8 block (one element per lane).
template <typename T>
__global__ void Mxfp8GroupQuantKernel(const T* __restrict__ x,
                                      c10::Float8_e4m3fn* __restrict__ q,
                                      uint8_t* __restrict__ scale, int64_t total_blocks,
                                      int64_t dim) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kQuantWarps + warp;
  if (idx >= total_blocks) {
    return;
  }
  const int64_t nb = dim / 32;
  const int64_t row = idx / nb;
  const int64_t blk = idx - row * nb;
  const int64_t base = row * dim + blk * 32;
  const float v = LoadT(x, base + lane);
  float amax = fabsf(v);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, amax, offset);
    amax = other > amax ? other : amax;
  }
  const float floor_amax = 1.17549435e-38f;  // 2^-126
  amax = amax > floor_amax ? amax : floor_amax;
  const int e = CeilLog2(amax / kFp8Max);
  int biased = e + 127;
  if (biased < 0) biased = 0;
  if (biased > 254) biased = 254;
  const float sc = ldexpf(1.0f, biased - 127);
  const float inv = 1.0f / sc;
  q[base + lane] = FloatToFp8(ClampF(v * inv, -kFp8Max, kFp8Max));
  if (lane == 0) {
    scale[idx] = static_cast<uint8_t>(biased);
  }
}

template <typename TOut>
__host__ __device__ __forceinline__ void DequantMxfp8Element(const c10::Float8_e4m3fn* q,
                                                             uint8_t sbyte, TOut* out,
                                                             int64_t idx) {
  if (sbyte == 255) {
    StoreT(out, idx, std::numeric_limits<float>::quiet_NaN());
    return;
  }
  const float v = Fp8ToFloat(q[idx]) * ldexpf(1.0f, static_cast<int>(sbyte) - 127);
  StoreT(out, idx, v);
}

template <typename TOut>
__global__ void Mxfp8DequantizeKernel(const c10::Float8_e4m3fn* __restrict__ q,
                                      const uint8_t* __restrict__ scale,
                                      TOut* __restrict__ out, int64_t total_blocks, int64_t dim) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kQuantWarps + warp;
  if (idx >= total_blocks) {
    return;
  }
  const int64_t nb = dim / 32;
  const int64_t row = idx / nb;
  const int64_t blk = idx - row * nb;
  const int64_t base = row * dim + blk * 32;
  const uint8_t sb = scale[idx];
  const int64_t elem = base + lane;
  if (sb == 255) {
    StoreT(out, elem, std::numeric_limits<float>::quiet_NaN());
  } else {
    StoreT(out, elem, Fp8ToFloat(q[elem]) * ldexpf(1.0f, static_cast<int>(sb) - 127));
  }
}

// ---------------------------------------------------------------------------
// fp8_scaled_mm
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__ float LoadScale(const float* scale, int64_t numel,
                                                    int64_t idx) {
  return numel == 1 ? scale[0] : scale[idx];
}

__global__ void Fp8ScaledMmKernel(const c10::Float8_e4m3fn* __restrict__ x_q,
                                  const float* __restrict__ x_scale, int64_t x_scale_numel,
                                  const c10::Float8_e4m3fn* __restrict__ w_q,
                                  const float* __restrict__ w_scale, int64_t w_scale_numel,
                                  const void* __restrict__ bias, int bias_code, int out_code,
                                  void* __restrict__ out, int64_t m, int64_t n, int64_t k) {
  const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t row = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (row >= m || col >= n) {
    return;
  }
  const c10::Float8_e4m3fn* xrow = x_q + row * k;
  const c10::Float8_e4m3fn* wrow = w_q + col * k;
  float acc = 0.0f;
  for (int64_t i = 0; i < k; ++i) {
    acc += Fp8ToFloat(xrow[i]) * Fp8ToFloat(wrow[i]);
  }
  const float xs = LoadScale(x_scale, x_scale_numel, row);
  const float ws = LoadScale(w_scale, w_scale_numel, col);
  float bv = 0.0f;
  if (bias != nullptr) {
    if (bias_code == 0) {
      bv = static_cast<const float*>(bias)[col];
    } else if (bias_code == 1) {
      bv = __half2float(static_cast<const __half*>(bias)[col]);
    } else {
      bv = __bfloat162float(static_cast<const __nv_bfloat16*>(bias)[col]);
    }
  }
  const float val = acc * xs * ws + bv;
  const int64_t o = row * n + col;
  if (out_code == 0) {
    static_cast<float*>(out)[o] = val;
  } else if (out_code == 1) {
    static_cast<__half*>(out)[o] = __float2half(val);
  } else {
    static_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16(val);
  }
}

// ---------------------------------------------------------------------------
// fp8_scaled_mm native Tensor Core path (SM89+ / SM120)
//
// mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 with fp32 accumulation:
// A = x_q (M, K) row-major, B = w_q (N, K) row-major (= K x N col-major).
// Tiles are staged through shared memory with cp.async double buffering and
// per-row / per-column scales + bias are applied in the epilogue.
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#define TINYOPS_FP8_MMA_ARCH 1
#else
#define TINYOPS_FP8_MMA_ARCH 0
#endif

__device__ __forceinline__ void MmaM16N8K32F32E4M3(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2,
    uint32_t a3, uint32_t b0, uint32_t b1) {
#if TINYOPS_FP8_MMA_ARCH
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void CpAsync16(void* smem_dst, const void* gmem_src,
                                          int src_bytes) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr),
               "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void CpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int kPending>
__device__ __forceinline__ void CpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending));
}

__device__ __forceinline__ float LoadBiasElement(const void* bias, int bias_code,
                                                 int64_t col) {
  if (bias == nullptr) {
    return 0.0f;
  }
  if (bias_code == 0) {
    return static_cast<const float*>(bias)[col];
  }
  if (bias_code == 1) {
    return __half2float(static_cast<const __half*>(bias)[col]);
  }
  return __bfloat162float(static_cast<const __nv_bfloat16*>(bias)[col]);
}

template <typename TOut, int BM, int BN, int BK, int WARPS_M, int WARPS_N>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32)
Fp8ScaledMmaKernel(const c10::Float8_e4m3fn* __restrict__ x_q,
                   const float* __restrict__ x_scale, int64_t x_scale_numel,
                   const c10::Float8_e4m3fn* __restrict__ w_q,
                   const float* __restrict__ w_scale, int64_t w_scale_numel,
                   const void* __restrict__ bias, int bias_code, TOut* __restrict__ out,
                   int64_t m, int64_t n, int64_t k) {
#if TINYOPS_FP8_MMA_ARCH
  constexpr int kWM = BM / 16;
  constexpr int kWN = BN / 8;
  constexpr int kMT = kWM / WARPS_M;
  constexpr int kNT = kWN / WARPS_N;
  constexpr int kThreads = WARPS_M * WARPS_N * 32;
  constexpr int kSmemStride = BK + 16;  // +16 bytes avoids shared-memory bank conflicts
  constexpr int kChunksPerRow = BK / 16;

  __shared__ __align__(16) uint8_t smem_a[2][BM * kSmemStride];
  __shared__ __align__(16) uint8_t smem_b[2][BN * kSmemStride];

  const uint8_t* x_bytes = reinterpret_cast<const uint8_t*>(x_q);
  const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(w_q);
  const int64_t m_block = static_cast<int64_t>(blockIdx.y) * BM;
  const int64_t n_block = static_cast<int64_t>(blockIdx.x) * BN;

  auto load_tile = [&](int k_tile, int stage) {
    const int64_t k_base = static_cast<int64_t>(k_tile) * BK;
    for (int c = threadIdx.x; c < BM * kChunksPerRow; c += kThreads) {
      const int row = c / kChunksPerRow;
      const int col = (c % kChunksPerRow) * 16;
      const int64_t gm = m_block + row;
      const bool valid = gm < m;
      const uint8_t* src = x_bytes + (valid ? gm : 0) * k + k_base + col;
      CpAsync16(&smem_a[stage][row * kSmemStride + col], src, valid ? 16 : 0);
    }
    for (int c = threadIdx.x; c < BN * kChunksPerRow; c += kThreads) {
      const int row = c / kChunksPerRow;
      const int col = (c % kChunksPerRow) * 16;
      const int64_t gn = n_block + row;
      const bool valid = gn < n;
      const uint8_t* src = w_bytes + (valid ? gn : 0) * k + k_base + col;
      CpAsync16(&smem_b[stage][row * kSmemStride + col], src, valid ? 16 : 0);
    }
  };

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;

  float acc[kMT][kNT][4];
#pragma unroll
  for (int mi = 0; mi < kMT; ++mi) {
#pragma unroll
    for (int nj = 0; nj < kNT; ++nj) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        acc[mi][nj][q] = 0.0f;
      }
    }
  }

  const int num_k_tiles = static_cast<int>(k / BK);
  if (num_k_tiles > 0) {
    load_tile(0, 0);
    CpAsyncCommit();
  }
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int stage = kt & 1;
    if (kt + 1 < num_k_tiles) {
      load_tile(kt + 1, (kt + 1) & 1);
      CpAsyncCommit();
      CpAsyncWait<1>();
    } else {
      CpAsyncWait<0>();
    }
    __syncthreads();
    const uint8_t* sa = smem_a[stage];
    const uint8_t* sb = smem_b[stage];
#pragma unroll
    for (int ks = 0; ks < BK / 32; ++ks) {
      uint32_t a_frag[kMT][4];
#pragma unroll
      for (int mi = 0; mi < kMT; ++mi) {
        const int row = (warp_m * kMT + mi) * 16 + group;
        const int col = ks * 32 + tid * 4;
        a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(sa + row * kSmemStride + col);
        a_frag[mi][1] =
            *reinterpret_cast<const uint32_t*>(sa + (row + 8) * kSmemStride + col);
        a_frag[mi][2] =
            *reinterpret_cast<const uint32_t*>(sa + row * kSmemStride + col + 16);
        a_frag[mi][3] =
            *reinterpret_cast<const uint32_t*>(sa + (row + 8) * kSmemStride + col + 16);
      }
      uint32_t b_frag[kNT][2];
#pragma unroll
      for (int nj = 0; nj < kNT; ++nj) {
        const int nrow = (warp_n * kNT + nj) * 8 + group;
        const int col = ks * 32 + tid * 4;
        b_frag[nj][0] = *reinterpret_cast<const uint32_t*>(sb + nrow * kSmemStride + col);
        b_frag[nj][1] =
            *reinterpret_cast<const uint32_t*>(sb + nrow * kSmemStride + col + 16);
      }
#pragma unroll
      for (int mi = 0; mi < kMT; ++mi) {
#pragma unroll
        for (int nj = 0; nj < kNT; ++nj) {
          MmaM16N8K32F32E4M3(acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2],
                              acc[mi][nj][3], a_frag[mi][0], a_frag[mi][1], a_frag[mi][2],
                              a_frag[mi][3], b_frag[nj][0], b_frag[nj][1]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < kMT; ++mi) {
    const int row_base = (warp_m * kMT + mi) * 16 + group;
#pragma unroll
    for (int nj = 0; nj < kNT; ++nj) {
      const int col_base = (warp_n * kNT + nj) * 8 + tid * 2;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int row = row_base + ((q >> 1) * 8);
        const int col = col_base + (q & 1);
        const int64_t gm = m_block + row;
        const int64_t gn = n_block + col;
        if (gm < m && gn < n) {
          const float xs = (x_scale_numel == 1) ? x_scale[0] : x_scale[gm];
          const float ws = (w_scale_numel == 1) ? w_scale[0] : w_scale[gn];
          const float bv = LoadBiasElement(bias, bias_code, gn);
          out[gm * n + gn] = static_cast<TOut>(acc[mi][nj][q] * xs * ws + bv);
        }
      }
    }
  }
#endif
}

template <typename T>
void PerTokenGroupQuantCpu(const T* x, c10::Float8_e4m3fn* q, float* scale, int64_t rows,
                           int64_t dim, int64_t group_size, float eps, bool scale_ue8m0) {
  const int64_t ng = dim / group_size;
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t g = 0; g < ng; ++g) {
      const int64_t base = r * dim + g * group_size;
      QuantGroupFp8(x + base, q + base, scale + (r * ng + g), group_size, eps, scale_ue8m0);
    }
  }
}

template <typename T>
void Mxfp8GroupQuantCpu(const T* x, c10::Float8_e4m3fn* q, uint8_t* scale, int64_t rows,
                        int64_t dim) {
  const int64_t nb = dim / 32;
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t b = 0; b < nb; ++b) {
      const int64_t base = r * dim + b * 32;
      QuantMxfp8Block(x + base, q + base, scale + (r * nb + b));
    }
  }
}

template <typename TOut>
void Mxfp8DequantizeCpu(const c10::Float8_e4m3fn* q, const uint8_t* scale, TOut* out,
                        int64_t rows, int64_t dim) {
  const int64_t nb = dim / 32;
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t b = 0; b < nb; ++b) {
      const uint8_t sb = scale[r * nb + b];
      const int64_t base = r * dim + b * 32;
      for (int i = 0; i < 32; ++i) {
        DequantMxfp8Element(q + r * dim, sb, out + r * dim, base - r * dim + i);
      }
    }
  }
}

template <typename TOut>
void Fp8ScaledMmCpu(const c10::Float8_e4m3fn* x_q, const float* x_scale, int64_t x_scale_numel,
                    const c10::Float8_e4m3fn* w_q, const float* w_scale, int64_t w_scale_numel,
                    const void* bias, int bias_code, int64_t m, int64_t n, int64_t k,
                    TOut* out) {
  for (int64_t row = 0; row < m; ++row) {
    for (int64_t col = 0; col < n; ++col) {
      const c10::Float8_e4m3fn* xrow = x_q + row * k;
      const c10::Float8_e4m3fn* wrow = w_q + col * k;
      float acc = 0.0f;
      for (int64_t i = 0; i < k; ++i) {
        acc += Fp8ToFloat(xrow[i]) * Fp8ToFloat(wrow[i]);
      }
      float bv = 0.0f;
      if (bias != nullptr) {
        if (bias_code == 0) {
          bv = static_cast<const float*>(bias)[col];
        } else if (bias_code == 1) {
          bv = static_cast<float>(static_cast<const at::Half*>(bias)[col]);
        } else {
          bv = static_cast<float>(static_cast<const at::BFloat16*>(bias)[col]);
        }
      }
      const float val = acc * LoadScale(x_scale, x_scale_numel, row) *
                        LoadScale(w_scale, w_scale_numel, col) + bv;
      StoreT(out, row * n + col, val);
    }
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> PerTokenGroupQuantFp8(const torch::Tensor& x,
                                                               int64_t group_size, double eps,
                                                               bool scale_ue8m0) {
  const char* op = "per_token_group_quant_fp8";
  TORCH_CHECK(x.is_cpu() || x.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  TORCH_CHECK(x.dim() >= 1, "tinyops.", op, ": x must have at least 1 dim");
  TORCH_CHECK(x.is_contiguous(), "tinyops.", op, ": x must be contiguous");
  const int64_t dim = x.size(-1);
  TORCH_CHECK(group_size > 0 && dim % group_size == 0, "tinyops.", op,
              ": last dim must be divisible by group_size, got ", dim, " / ", group_size);
  TORCH_CHECK(eps >= 0.0, "tinyops.", op, ": eps must be non-negative");
  auto q = torch::empty(x.sizes().vec(), x.options().dtype(at::kFloat8_e4m3fn));
  std::vector<int64_t> scale_shape(x.sizes().begin(), x.sizes().end());
  scale_shape.back() = dim / group_size;
  auto scale = torch::empty(scale_shape, x.options().dtype(at::kFloat));
  const int64_t rows = x.numel() / dim;
  if (rows == 0) {
    return {q, scale};
  }
  const float eps_f = static_cast<float>(eps);
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t total = rows * (dim / group_size);
    const bool use_block = group_size >= 512;
    const int blocks =
        use_block ? static_cast<int>(total)
                  : static_cast<int>((total + kQuantWarps - 1) / kQuantWarps);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "per_token_group_quant_fp8", [&] {
      if (use_block) {
        PerTokenGroupQuantFp8BlockKernel<scalar_t><<<blocks, kQuantThreads, 0,
                                                     at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            reinterpret_cast<c10::Float8_e4m3fn*>(q.data_ptr()), scale.data_ptr<float>(), total,
            dim, group_size, eps_f, scale_ue8m0);
      } else {
        PerTokenGroupQuantFp8Kernel<scalar_t><<<blocks, kQuantThreads, 0,
                                                at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            reinterpret_cast<c10::Float8_e4m3fn*>(q.data_ptr()), scale.data_ptr<float>(), total,
            dim, group_size, eps_f, scale_ue8m0);
      }
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "per_token_group_quant_fp8", [&] {
      PerTokenGroupQuantCpu<scalar_t>(
          reinterpret_cast<const scalar_t*>(x.data_ptr()),
          reinterpret_cast<c10::Float8_e4m3fn*>(q.data_ptr()), scale.data_ptr<float>(), rows, dim,
          group_size, eps_f, scale_ue8m0);
    });
  }
  return {q, scale};
}

std::tuple<torch::Tensor, torch::Tensor> Mxfp8GroupQuant(const torch::Tensor& x) {
  const char* op = "mxfp8_group_quant";
  TORCH_CHECK(x.is_cpu() || x.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  TORCH_CHECK(x.dim() >= 1, "tinyops.", op, ": x must have at least 1 dim");
  TORCH_CHECK(x.is_contiguous(), "tinyops.", op, ": x must be contiguous");
  const int64_t dim = x.size(-1);
  TORCH_CHECK(dim > 0 && dim % 32 == 0, "tinyops.", op,
              ": last dim must be positive and divisible by 32, got ", dim);
  auto q = torch::empty(x.sizes().vec(), x.options().dtype(at::kFloat8_e4m3fn));
  std::vector<int64_t> scale_shape(x.sizes().begin(), x.sizes().end());
  scale_shape.back() = dim / 32;
  auto scale = torch::empty(scale_shape, x.options().dtype(at::kByte));
  const int64_t rows = x.numel() / dim;
  if (rows == 0) {
    return {q, scale};
  }
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t total = rows * (dim / 32);
    const int blocks = static_cast<int>((total + kQuantWarps - 1) / kQuantWarps);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "mxfp8_group_quant", [&] {
      Mxfp8GroupQuantKernel<scalar_t><<<blocks, kQuantThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const scalar_t*>(x.data_ptr()),
          reinterpret_cast<c10::Float8_e4m3fn*>(q.data_ptr()), scale.data_ptr<uint8_t>(), total,
          dim);
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "mxfp8_group_quant", [&] {
      Mxfp8GroupQuantCpu<scalar_t>(reinterpret_cast<const scalar_t*>(x.data_ptr()),
                                   reinterpret_cast<c10::Float8_e4m3fn*>(q.data_ptr()),
                                   scale.data_ptr<uint8_t>(), rows, dim);
    });
  }
  return {q, scale};
}

torch::Tensor Mxfp8Dequantize(const torch::Tensor& q, const torch::Tensor& scale,
                              const std::optional<at::ScalarType>& out_dtype_opt) {
  const char* op = "mxfp8_dequantize";
  TORCH_CHECK(q.is_cpu() || q.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  const auto device = q.device();
  TORCH_CHECK(scale.device() == device, "tinyops.", op, ": device mismatch");
  TORCH_CHECK(q.scalar_type() == at::kFloat8_e4m3fn, "tinyops.", op,
              ": q must be float8_e4m3fn, got ", q.scalar_type());
  TORCH_CHECK(scale.scalar_type() == at::kByte, "tinyops.", op, ": scale must be uint8");
  TORCH_CHECK(q.is_contiguous() && scale.is_contiguous(), "tinyops.", op,
              ": q and scale must be contiguous");
  TORCH_CHECK(q.dim() >= 1 && q.size(-1) > 0 && q.size(-1) % 32 == 0, "tinyops.", op,
              ": q last dim must be positive and divisible by 32");
  const int64_t dim = q.size(-1);
  TORCH_CHECK(scale.dim() == q.dim() && scale.size(-1) == dim / 32, "tinyops.", op,
              ": scale must have shape q.shape[:-1] + (dim / 32,)");
  for (int64_t i = 0; i + 1 < q.dim(); ++i) {
    TORCH_CHECK(scale.size(i) == q.size(i), "tinyops.", op, ": scale shape mismatch");
  }
  const at::ScalarType out_dtype = out_dtype_opt.value_or(at::kBFloat16);
  TORCH_CHECK(out_dtype == at::kFloat || out_dtype == at::kHalf || out_dtype == at::kBFloat16,
              "tinyops.", op, ": out_dtype must be float32/float16/bfloat16");
  auto out = torch::empty(q.sizes().vec(), q.options().dtype(out_dtype));
  const int64_t rows = q.numel() / dim;
  if (rows == 0) {
    return out;
  }
  if (q.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    const int64_t total = rows * (dim / 32);
    const int blocks = static_cast<int>((total + kQuantWarps - 1) / kQuantWarps);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_dtype, "mxfp8_dequantize", [&] {
      Mxfp8DequantizeKernel<scalar_t><<<blocks, kQuantThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const c10::Float8_e4m3fn*>(q.data_ptr()), scale.data_ptr<uint8_t>(),
          reinterpret_cast<scalar_t*>(out.data_ptr()), total, dim);
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_dtype, "mxfp8_dequantize", [&] {
      Mxfp8DequantizeCpu<scalar_t>(
          reinterpret_cast<const c10::Float8_e4m3fn*>(q.data_ptr()), scale.data_ptr<uint8_t>(),
          reinterpret_cast<scalar_t*>(out.data_ptr()), rows, dim);
    });
  }
  return out;
}

#define TINYOPS_FP8_MMA_LAUNCH(BM, BN, BK, WM, WN, THREADS)                          \
  do {                                                                              \
    const dim3 grid(static_cast<unsigned int>((n + (BN) - 1) / (BN)),               \
                    static_cast<unsigned int>((m + (BM) - 1) / (BM)));              \
    Fp8ScaledMmaKernel<scalar_t, BM, BN, BK, WM, WN><<<grid, THREADS, 0, stream>>>( \
        x_ptr, x_scale.data_ptr<float>(), x_scale.numel(), w_ptr,                   \
        w_scale.data_ptr<float>(), w_scale.numel(), bias_ptr, bias_code, out_ptr, m, n, k); \
  } while (0)

torch::Tensor Fp8ScaledMm(const torch::Tensor& x_q, const torch::Tensor& x_scale,
                          const torch::Tensor& w_q, const torch::Tensor& w_scale,
                          const std::optional<torch::Tensor>& bias_opt,
                          const std::optional<at::ScalarType>& out_dtype_opt) {
  const char* op = "fp8_scaled_mm";
  TORCH_CHECK(x_q.is_cpu() || x_q.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  const auto device = x_q.device();
  TORCH_CHECK(w_q.device() == device && x_scale.device() == device && w_scale.device() == device,
              "tinyops.", op, ": device mismatch");
  TORCH_CHECK(x_q.scalar_type() == at::kFloat8_e4m3fn && w_q.scalar_type() == at::kFloat8_e4m3fn,
              "tinyops.", op, ": x_q and w_q must be float8_e4m3fn");
  TORCH_CHECK(x_scale.scalar_type() == at::kFloat && w_scale.scalar_type() == at::kFloat,
              "tinyops.", op, ": x_scale and w_scale must be float32");
  TORCH_CHECK(x_q.dim() == 2 && w_q.dim() == 2, "tinyops.", op, ": x_q and w_q must be 2-D");
  TORCH_CHECK(x_q.is_contiguous() && w_q.is_contiguous() && x_scale.is_contiguous() &&
                  w_scale.is_contiguous(),
              "tinyops.", op, ": inputs must be contiguous");
  const int64_t m = x_q.size(0);
  const int64_t k = x_q.size(1);
  const int64_t n = w_q.size(0);
  TORCH_CHECK(w_q.size(1) == k, "tinyops.", op, ": K mismatch between x_q and w_q");
  TORCH_CHECK(x_scale.numel() == 1 || x_scale.numel() == m, "tinyops.", op,
              ": x_scale must be scalar or per-row (M,)");
  TORCH_CHECK(w_scale.numel() == 1 || w_scale.numel() == n, "tinyops.", op,
              ": w_scale must be scalar or per-column (N,)");
  int bias_code = 0;
  const void* bias_ptr = nullptr;
  if (bias_opt.has_value()) {
    const auto& bias = *bias_opt;
    TORCH_CHECK(bias.device() == device && bias.dim() == 1 && bias.size(0) == n &&
                    bias.is_contiguous(),
                "tinyops.", op, ": bias must be contiguous (N,) on the same device");
    if (bias.scalar_type() == at::kFloat) {
      bias_code = 0;
    } else if (bias.scalar_type() == at::kHalf) {
      bias_code = 1;
    } else if (bias.scalar_type() == at::kBFloat16) {
      bias_code = 2;
    } else {
      TORCH_CHECK(false, "tinyops.", op, ": bias must be float32/float16/bfloat16");
    }
    bias_ptr = bias.data_ptr();
  }
  const at::ScalarType out_dtype = out_dtype_opt.value_or(at::kBFloat16);
  int out_code = 0;
  if (out_dtype == at::kFloat) {
    out_code = 0;
  } else if (out_dtype == at::kHalf) {
    out_code = 1;
  } else if (out_dtype == at::kBFloat16) {
    out_code = 2;
  } else {
    TORCH_CHECK(false, "tinyops.", op, ": out_dtype must be float32/float16/bfloat16");
  }
  auto out = torch::empty({m, n}, x_q.options().dtype(out_dtype));
  if (m == 0 || n == 0) {
    return out;
  }
  if (x_q.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    int major = 0;
    int minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                           static_cast<int>(device.index()));
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                           static_cast<int>(device.index()));
    if ((major > 8 || (major == 8 && minor >= 9)) && k % 128 == 0) {
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_dtype, "fp8_scaled_mm",
                                      [&] {
        const auto* x_ptr =
            reinterpret_cast<const c10::Float8_e4m3fn*>(x_q.data_ptr());
        const auto* w_ptr =
            reinterpret_cast<const c10::Float8_e4m3fn*>(w_q.data_ptr());
        auto* out_ptr = reinterpret_cast<scalar_t*>(out.data_ptr());
        const auto stream = at::cuda::getCurrentCUDAStream();
        if (m <= 16) {
          // Decode / tiny batch: narrow BN=32 and BK=256 give more blocks and
          // fewer pipeline stages, which measured fastest on sm_120.
          if (k % 256 == 0) {
            TINYOPS_FP8_MMA_LAUNCH(16, 32, 256, 1, 4, 128);
          } else {
            TINYOPS_FP8_MMA_LAUNCH(16, 32, 128, 1, 4, 128);
          }
        } else {
          // Prefill: BM=64 keeps weight traffic down for long prompts.
          TINYOPS_FP8_MMA_LAUNCH(64, 32, 128, 2, 2, 128);
        }
      });
      TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
      return out;
    }
    const dim3 block(16, 16);
    const dim3 grid(static_cast<unsigned int>((n + 15) / 16), static_cast<unsigned int>((m + 15) / 16));
    Fp8ScaledMmKernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const c10::Float8_e4m3fn*>(x_q.data_ptr()), x_scale.data_ptr<float>(),
        x_scale.numel(), reinterpret_cast<const c10::Float8_e4m3fn*>(w_q.data_ptr()),
        w_scale.data_ptr<float>(), w_scale.numel(), bias_ptr, bias_code, out_code, out.data_ptr(),
        m, n, k);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_dtype, "fp8_scaled_mm", [&] {
      Fp8ScaledMmCpu<scalar_t>(
          reinterpret_cast<const c10::Float8_e4m3fn*>(x_q.data_ptr()), x_scale.data_ptr<float>(),
          x_scale.numel(), reinterpret_cast<const c10::Float8_e4m3fn*>(w_q.data_ptr()),
          w_scale.data_ptr<float>(), w_scale.numel(), bias_ptr, bias_code, m, n, k,
          reinterpret_cast<scalar_t*>(out.data_ptr()));
    });
  }
  return out;
}

#undef TINYOPS_FP8_MMA_LAUNCH

// ---------------------------------------------------------------------------
// fp8_scaled_mm_quant: fused per-token FP8 quantization + scaled GEMM
//
// Same decode tile layout as Fp8ScaledMmaKernel (BM=16, BN=32, BK=256, 4
// warps), but x is floating point: each block computes per-row amax/scale for
// its <= 16 rows, packs A fragments directly from global x, and streams only
// the weight tile through shared memory. This removes the separate
// per_token_group_quant_fp8 launch and its global round-trip per linear.
// ---------------------------------------------------------------------------
template <typename XT>
__device__ __forceinline__ uint32_t QuantPack4(const XT* src, float inv) {
  uint32_t packed = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const c10::Float8_e4m3fn f = FloatToFp8(ClampF(LoadT(src, i) * inv, -kFp8Max, kFp8Max));
    const uint8_t b = *reinterpret_cast<const uint8_t*>(&f);
    packed |= static_cast<uint32_t>(b) << (8 * i);
  }
  return packed;
}

template <typename TOut, typename XT, int kBN, int kBK, int kMaxRows, int kStages>
__global__ void __launch_bounds__((kBN / 8) * 32)
Fp8ScaledMmaQuantKernel(const XT* __restrict__ x, const c10::Float8_e4m3fn* __restrict__ w_q,
                        const float* __restrict__ w_scale, int64_t w_scale_numel,
                        const void* __restrict__ bias, int bias_code, TOut* __restrict__ out,
                        int64_t m, int64_t n, int64_t k, float eps) {
#if TINYOPS_FP8_MMA_ARCH
  constexpr int kWarps = kBN / 8;
  constexpr int kThreads = kWarps * 32;
  constexpr int kStride = kBK + 16;
  constexpr int kChunksPerRow = kBK / 16;

  __shared__ __align__(16) uint8_t smem_b[kStages][kBN * kStride];
  __shared__ __align__(16) uint8_t smem_a[kMaxRows * kStride];
  __shared__ float s_scale[kMaxRows];
  __shared__ float s_inv[kMaxRows];
  __shared__ float s_warp[kWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(w_q);
  const int64_t n_block = static_cast<int64_t>(blockIdx.x) * kBN;
  auto load_b = [&](int k_tile, int stage) {
    const int64_t k_base = static_cast<int64_t>(k_tile) * kBK;
    for (int c = tid; c < kBN * kChunksPerRow; c += kThreads) {
      const int row = c / kChunksPerRow;
      const int col = (c % kChunksPerRow) * 16;
      const int64_t gn = n_block + row;
      const bool valid = gn < n;
      const uint8_t* src = w_bytes + (valid ? gn : 0) * k + k_base + col;
      CpAsync16(&smem_b[stage][row * kStride + col], src, valid ? 16 : 0);
    }
  };
  const int num_k_tiles = static_cast<int>(k / kBK);
  const int preload = num_k_tiles < (kStages - 1) ? num_k_tiles : (kStages - 1);
  // Start streaming the first weight tiles before the amax reduction so the
  // weight fetch overlaps phase 1.
  for (int p = 0; p < preload; ++p) {
    load_b(p, p % kStages);
    CpAsyncCommit();
  }

  // Phase 1: per-row amax / scale over K (block-wide, 4 elements per thread
  // per iteration; only rows < m).
  const int64_t k_vec = k / 4;
  for (int r = 0; r < static_cast<int>(m); ++r) {
    const XT* xr = x + static_cast<int64_t>(r) * k;
    float amax = 0.0f;
    for (int64_t v = tid; v < k_vec; v += kThreads) {
      const XT* p = xr + v * 4;
      const float a0 = fabsf(LoadT(p, 0));
      const float a1 = fabsf(LoadT(p, 1));
      const float a2 = fabsf(LoadT(p, 2));
      const float a3 = fabsf(LoadT(p, 3));
      amax = fmaxf(amax, fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if (lane == 0) {
      s_warp[warp] = amax;
    }
    __syncthreads();
    if (tid == 0) {
      float row_max = s_warp[0];
#pragma unroll
      for (int w = 1; w < kWarps; ++w) {
        row_max = fmaxf(row_max, s_warp[w]);
      }
      const float sc = (row_max > eps ? row_max : eps) / kFp8Max;
      s_scale[r] = sc;
      s_inv[r] = 1.0f / sc;
    }
    __syncthreads();
  }
  // Zero the A rows >= m once (they stay zero for all K tiles).
  const int stride_words = kStride / 4;
  uint32_t* sa_words = reinterpret_cast<uint32_t*>(smem_a);
  const int zero_words = (kMaxRows - static_cast<int>(m)) * stride_words;
  for (int i = tid; i < zero_words; i += kThreads) {
    sa_words[static_cast<int>(m) * stride_words + i] = 0u;
  }

  const int group = lane >> 2;
  const int t0 = lane & 3;
  const int nrow = warp * 8 + group;
  const int groups_per_tile = static_cast<int>(m) * (kBK / 4);

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int stage = kt % kStages;
    const int64_t k_tile_base = static_cast<int64_t>(kt) * kBK;
    const int next = kt + kStages - 1;
    if (next < num_k_tiles) {
      load_b(next, next % kStages);
      CpAsyncCommit();
    }
    // Quantize the current A tile (m x BK) into shared memory once per block.
    for (int g = tid; g < groups_per_tile; g += kThreads) {
      const int row = g / (kBK / 4);
      const int col = (g % (kBK / 4)) * 4;
      const uint32_t packed =
          QuantPack4(x + static_cast<int64_t>(row) * k + k_tile_base + col, s_inv[row]);
      *reinterpret_cast<uint32_t*>(smem_a + row * kStride + col) = packed;
    }
    if constexpr (kStages == 2) {
      if (next < num_k_tiles) {
        CpAsyncWait<1>();
      } else {
        CpAsyncWait<0>();
      }
    } else if constexpr (kStages == 3) {
      if (next < num_k_tiles) {
        CpAsyncWait<2>();
      } else if (kt + 1 < num_k_tiles) {
        CpAsyncWait<1>();
      } else {
        CpAsyncWait<0>();
      }
    } else {
      if (next < num_k_tiles) {
        CpAsyncWait<3>();
      } else if (kt + 2 < num_k_tiles) {
        CpAsyncWait<2>();
      } else if (kt + 1 < num_k_tiles) {
        CpAsyncWait<1>();
      } else {
        CpAsyncWait<0>();
      }
    }
    __syncthreads();
    const uint8_t* sa = smem_a;
    const uint8_t* sb = smem_b[stage];
#pragma unroll
    for (int ks = 0; ks < kBK / 32; ++ks) {
      const int acol = ks * 32 + t0 * 4;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sa + group * kStride + acol);
      uint32_t a1 = 0u;
      uint32_t a3 = 0u;
      if constexpr (kMaxRows > 8) {
        a1 = *reinterpret_cast<const uint32_t*>(sa + (group + 8) * kStride + acol);
        a3 = *reinterpret_cast<const uint32_t*>(sa + (group + 8) * kStride + acol + 16);
      }
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sa + group * kStride + acol + 16);
      const int bcol = ks * 32 + t0 * 4;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sb + nrow * kStride + bcol);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sb + nrow * kStride + bcol + 16);
      MmaM16N8K32F32E4M3(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();
  }

  const int col_base = warp * 8 + t0 * 2;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int row = group + ((q >> 1) * 8);
    const int col = col_base + (q & 1);
    const int64_t gn = n_block + col;
    if (row < m && gn < n) {
      const float xs = s_scale[row];
      const float ws = (w_scale_numel == 1) ? w_scale[0] : w_scale[gn];
      const float bv = LoadBiasElement(bias, bias_code, gn);
      out[static_cast<int64_t>(row) * n + gn] = static_cast<TOut>(acc[q] * xs * ws + bv);
    }
  }
#endif
}

template <typename TOut, typename XT, int kBN, int kBK, int kStages = 2>
void LaunchFp8MmaQuantCfg(const void* x_ptr, const void* w_ptr, const float* w_scale,
                          int64_t w_scale_numel, const void* bias, int bias_code, void* out_ptr,
                          int64_t m, int64_t n, int64_t k, cudaStream_t stream) {
  constexpr int kThreads = (kBN / 8) * 32;
  const dim3 grid(static_cast<unsigned int>((n + kBN - 1) / kBN), 1);
  if (m <= 8) {
    Fp8ScaledMmaQuantKernel<TOut, XT, kBN, kBK, 8, kStages><<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const XT*>(x_ptr),
        reinterpret_cast<const c10::Float8_e4m3fn*>(w_ptr), w_scale, w_scale_numel, bias,
        bias_code, reinterpret_cast<TOut*>(out_ptr), m, n, k, 1e-10f);
  } else {
    Fp8ScaledMmaQuantKernel<TOut, XT, kBN, kBK, 16, kStages><<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const XT*>(x_ptr),
        reinterpret_cast<const c10::Float8_e4m3fn*>(w_ptr), w_scale, w_scale_numel, bias,
        bias_code, reinterpret_cast<TOut*>(out_ptr), m, n, k, 1e-10f);
  }
}

template <typename TOut, typename XT>
void LaunchFp8MmaQuant(const void* x_ptr, const void* w_ptr, const float* w_scale,
                       int64_t w_scale_numel, const void* bias, int bias_code, void* out_ptr,
                       int64_t m, int64_t n, int64_t k, cudaStream_t stream) {
  LaunchFp8MmaQuantCfg<TOut, XT, 32, 256, 3>(x_ptr, w_ptr, w_scale, w_scale_numel, bias, bias_code,
                                             out_ptr, m, n, k, stream);
}

torch::Tensor Fp8ScaledMmQuant(const torch::Tensor& x, const torch::Tensor& w_q,
                               const torch::Tensor& w_scale,
                               const std::optional<torch::Tensor>& bias_opt,
                               const std::optional<at::ScalarType>& out_dtype_opt) {
  const char* op = "fp8_scaled_mm_quant";
  TORCH_CHECK(x.is_cpu() || x.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  const auto device = x.device();
  TORCH_CHECK(w_q.device() == device && w_scale.device() == device, "tinyops.", op,
              ": device mismatch");
  const auto x_dtype = x.scalar_type();
  TORCH_CHECK(x_dtype == at::kFloat || x_dtype == at::kHalf || x_dtype == at::kBFloat16,
              "tinyops.", op, ": x must be float32/float16/bfloat16");
  TORCH_CHECK(w_q.scalar_type() == at::kFloat8_e4m3fn, "tinyops.", op,
              ": w_q must be float8_e4m3fn");
  TORCH_CHECK(w_scale.scalar_type() == at::kFloat, "tinyops.", op,
              ": w_scale must be float32");
  TORCH_CHECK(x.dim() == 2 && w_q.dim() == 2, "tinyops.", op, ": x and w_q must be 2-D");
  TORCH_CHECK(x.is_contiguous() && w_q.is_contiguous() && w_scale.is_contiguous(), "tinyops.", op,
              ": inputs must be contiguous");
  const int64_t m = x.size(0);
  const int64_t k = x.size(1);
  const int64_t n = w_q.size(0);
  TORCH_CHECK(w_q.size(1) == k, "tinyops.", op, ": K mismatch between x and w_q");
  TORCH_CHECK(w_scale.numel() == 1 || w_scale.numel() == n, "tinyops.", op,
              ": w_scale must be scalar or per-column (N,)");
  int bias_code = 0;
  const void* bias_ptr = nullptr;
  if (bias_opt.has_value()) {
    const auto& bias = *bias_opt;
    TORCH_CHECK(bias.device() == device && bias.dim() == 1 && bias.size(0) == n &&
                    bias.is_contiguous(),
                "tinyops.", op, ": bias must be contiguous (N,) on the same device");
    if (bias.scalar_type() == at::kFloat) {
      bias_code = 0;
    } else if (bias.scalar_type() == at::kHalf) {
      bias_code = 1;
    } else if (bias.scalar_type() == at::kBFloat16) {
      bias_code = 2;
    } else {
      TORCH_CHECK(false, "tinyops.", op, ": bias must be float32/float16/bfloat16");
    }
    bias_ptr = bias.data_ptr();
  }
  const at::ScalarType out_dtype = out_dtype_opt.value_or(at::kBFloat16);
  TORCH_CHECK(out_dtype == at::kFloat || out_dtype == at::kHalf || out_dtype == at::kBFloat16,
              "tinyops.", op, ": out_dtype must be float32/float16/bfloat16");
  auto out = torch::empty({m, n}, x.options().dtype(out_dtype));
  if (m == 0 || n == 0) {
    return out;
  }
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    int major = 0;
    int minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                           static_cast<int>(device.index()));
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                           static_cast<int>(device.index()));
    if ((major > 8 || (major == 8 && minor >= 9)) && m <= 16 && k % 256 == 0) {
#define TINYOPS_DISPATCH_QUANT_X(TOUT)                                                    \
  do {                                                                                    \
    switch (x_dtype) {                                                                    \
      case at::kFloat:                                                                    \
        LaunchFp8MmaQuant<TOUT, float>(x.data_ptr(), w_q.data_ptr(), w_scale.data_ptr<float>(), \
                                       w_scale.numel(), bias_ptr, bias_code, out.data_ptr(), \
                                       m, n, k, at::cuda::getCurrentCUDAStream());        \
        break;                                                                            \
      case at::kHalf:                                                                     \
        LaunchFp8MmaQuant<TOUT, at::Half>(x.data_ptr(), w_q.data_ptr(), w_scale.data_ptr<float>(), \
                                          w_scale.numel(), bias_ptr, bias_code, out.data_ptr(), \
                                          m, n, k, at::cuda::getCurrentCUDAStream());    \
        break;                                                                            \
      default:                                                                            \
        LaunchFp8MmaQuant<TOUT, at::BFloat16>(x.data_ptr(), w_q.data_ptr(),               \
                                              w_scale.data_ptr<float>(), w_scale.numel(), \
                                              bias_ptr, bias_code, out.data_ptr(), m, n, k, \
                                              at::cuda::getCurrentCUDAStream());          \
        break;                                                                            \
    }                                                                                     \
  } while (0)
      if (out_dtype == at::kFloat) {
        TINYOPS_DISPATCH_QUANT_X(float);
      } else if (out_dtype == at::kHalf) {
        TINYOPS_DISPATCH_QUANT_X(at::Half);
      } else {
        TINYOPS_DISPATCH_QUANT_X(at::BFloat16);
      }
#undef TINYOPS_DISPATCH_QUANT_X
      TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
      return out;
    }
  }
  // Fallback (sm_86, M > 16, K % 256 != 0, CPU): separate quant + scaled GEMM.
  auto [x_q, x_scale] = PerTokenGroupQuantFp8(x, k, 1e-10, false);
  return Fp8ScaledMm(x_q, x_scale.reshape({m}), w_q, w_scale, bias_opt, out_dtype_opt);
}

// ---------------------------------------------------------------------------
// fp8_scaled_mm_quant_silu_mul: fused quantized gate_up GEMM + SwiGLU epilogue
//
// w_q holds the merged gate|up weight (2N, K): rows [0, N) are gate, rows
// [N, 2N) are up. The kernel runs the same decode tile as
// Fp8ScaledMmaQuantKernel twice per block (gate pass, then up pass) and writes
// y[:, j] = silu(round(gate_j)) * round(up_j) with the same rounding boundaries
// as Fp8ScaledMmQuant + gated_activation("silu"), avoiding the intermediate
// (M, 2N) tensor and the separate activation kernel.
// ---------------------------------------------------------------------------
template <typename TOut, typename XT, int kBN, int kBK, int kMaxRows, int kStages>
__global__ void __launch_bounds__((kBN / 8) * 32)
Fp8ScaledMmaQuantSiluMulKernel(const XT* __restrict__ x,
                               const c10::Float8_e4m3fn* __restrict__ w_q,
                               const float* __restrict__ w_scale, int64_t w_scale_numel,
                               const void* __restrict__ bias, int bias_code,
                               TOut* __restrict__ out, int64_t m, int64_t n, int64_t k,
                               float eps) {
#if TINYOPS_FP8_MMA_ARCH
  constexpr int kWarps = kBN / 8;
  constexpr int kThreads = kWarps * 32;
  constexpr int kStride = kBK + 16;
  constexpr int kChunksPerRow = kBK / 16;

  __shared__ __align__(16) uint8_t smem_b[kStages][kBN * kStride];
  __shared__ __align__(16) uint8_t smem_a[kMaxRows * kStride];
  __shared__ float s_scale[kMaxRows];
  __shared__ float s_inv[kMaxRows];
  __shared__ float s_warp[kWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(w_q);
  const int64_t n_block = static_cast<int64_t>(blockIdx.x) * kBN;
  auto load_b = [&](int half, int k_tile, int stage) {
    const int64_t k_base = static_cast<int64_t>(k_tile) * kBK;
    const int64_t row_base = (half == 0 ? 0 : n) + n_block;
    for (int c = tid; c < kBN * kChunksPerRow; c += kThreads) {
      const int row = c / kChunksPerRow;
      const int col = (c % kChunksPerRow) * 16;
      const bool valid = n_block + row < n;
      const int64_t gn = row_base + row;
      const uint8_t* src = w_bytes + (valid ? gn : 0) * k + k_base + col;
      CpAsync16(&smem_b[stage][row * kStride + col], src, valid ? 16 : 0);
    }
  };
  const int num_k_tiles = static_cast<int>(k / kBK);
  const int preload = num_k_tiles < (kStages - 1) ? num_k_tiles : (kStages - 1);
  for (int p = 0; p < preload; ++p) {
    load_b(0, p, p % kStages);
    CpAsyncCommit();
  }

  const int64_t k_vec = k / 4;
  for (int r = 0; r < static_cast<int>(m); ++r) {
    const XT* xr = x + static_cast<int64_t>(r) * k;
    float amax = 0.0f;
    for (int64_t v = tid; v < k_vec; v += kThreads) {
      const XT* p = xr + v * 4;
      const float a0 = fabsf(LoadT(p, 0));
      const float a1 = fabsf(LoadT(p, 1));
      const float a2 = fabsf(LoadT(p, 2));
      const float a3 = fabsf(LoadT(p, 3));
      amax = fmaxf(amax, fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if (lane == 0) {
      s_warp[warp] = amax;
    }
    __syncthreads();
    if (tid == 0) {
      float row_max = s_warp[0];
#pragma unroll
      for (int w = 1; w < kWarps; ++w) {
        row_max = fmaxf(row_max, s_warp[w]);
      }
      const float sc = (row_max > eps ? row_max : eps) / kFp8Max;
      s_scale[r] = sc;
      s_inv[r] = 1.0f / sc;
    }
    __syncthreads();
  }

  const int stride_words = kStride / 4;
  uint32_t* sa_words = reinterpret_cast<uint32_t*>(smem_a);
  const int zero_words = (kMaxRows - static_cast<int>(m)) * stride_words;
  for (int i = tid; i < zero_words; i += kThreads) {
    sa_words[static_cast<int>(m) * stride_words + i] = 0u;
  }

  const int group = lane >> 2;
  const int t0 = lane & 3;
  const int nrow = warp * 8 + group;
  const int groups_per_tile = static_cast<int>(m) * (kBK / 4);

  float gate_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int half = 0; half < 2; ++half) {
    if (half == 1) {
      for (int p = 0; p < preload; ++p) {
        load_b(1, p, p % kStages);
        CpAsyncCommit();
      }
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int kt = 0; kt < num_k_tiles; ++kt) {
      const int stage = kt % kStages;
      const int64_t k_tile_base = static_cast<int64_t>(kt) * kBK;
      const int next = kt + kStages - 1;
      if (next < num_k_tiles) {
        load_b(half, next, next % kStages);
        CpAsyncCommit();
      }
      for (int g = tid; g < groups_per_tile; g += kThreads) {
        const int row = g / (kBK / 4);
        const int col = (g % (kBK / 4)) * 4;
        const uint32_t packed =
            QuantPack4(x + static_cast<int64_t>(row) * k + k_tile_base + col, s_inv[row]);
        *reinterpret_cast<uint32_t*>(smem_a + row * kStride + col) = packed;
      }
      if constexpr (kStages == 2) {
        if (next < num_k_tiles) {
          CpAsyncWait<1>();
        } else {
          CpAsyncWait<0>();
        }
      } else if constexpr (kStages == 3) {
        if (next < num_k_tiles) {
          CpAsyncWait<2>();
        } else if (kt + 1 < num_k_tiles) {
          CpAsyncWait<1>();
        } else {
          CpAsyncWait<0>();
        }
      } else {
        if (next < num_k_tiles) {
          CpAsyncWait<3>();
        } else if (kt + 2 < num_k_tiles) {
          CpAsyncWait<2>();
        } else if (kt + 1 < num_k_tiles) {
          CpAsyncWait<1>();
        } else {
          CpAsyncWait<0>();
        }
      }
      __syncthreads();
      const uint8_t* sa = smem_a;
      const uint8_t* sb = smem_b[stage];
#pragma unroll
      for (int ks = 0; ks < kBK / 32; ++ks) {
        const int acol = ks * 32 + t0 * 4;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sa + group * kStride + acol);
        uint32_t a1 = 0u;
        uint32_t a3 = 0u;
        if constexpr (kMaxRows > 8) {
          a1 = *reinterpret_cast<const uint32_t*>(sa + (group + 8) * kStride + acol);
          a3 = *reinterpret_cast<const uint32_t*>(sa + (group + 8) * kStride + acol + 16);
        }
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sa + group * kStride + acol + 16);
        const int bcol = ks * 32 + t0 * 4;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sb + nrow * kStride + bcol);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sb + nrow * kStride + bcol + 16);
        MmaM16N8K32F32E4M3(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
      }
      __syncthreads();
    }
    if (half == 0) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        gate_acc[q] = acc[q];
      }
      continue;
    }
    const int col_base = warp * 8 + t0 * 2;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int row = group + ((q >> 1) * 8);
      const int local = col_base + (q & 1);
      const int64_t col_g = n_block + local;
      if (row < m && col_g < n) {
        const int64_t col_u = n + col_g;
        const float xs = s_scale[row];
        const float ws_g = (w_scale_numel == 1) ? w_scale[0] : w_scale[col_g];
        const float ws_u = (w_scale_numel == 1) ? w_scale[0] : w_scale[col_u];
        const float gv = gate_acc[q] * xs * ws_g + LoadBiasElement(bias, bias_code, col_g);
        const float uv = acc[q] * xs * ws_u + LoadBiasElement(bias, bias_code, col_u);
        const TOut gr = static_cast<TOut>(gv);
        const TOut ur = static_cast<TOut>(uv);
        const float act = static_cast<float>(static_cast<TOut>(SiluFloat(static_cast<float>(gr))));
        out[static_cast<int64_t>(row) * n + col_g] =
            static_cast<TOut>(act * static_cast<float>(ur));
      }
    }
  }
#endif
}

template <typename TOut, typename XT, int kBN, int kBK, int kStages = 2>
void LaunchFp8MmaQuantSiluMulCfg(const void* x_ptr, const void* w_ptr, const float* w_scale,
                                 int64_t w_scale_numel, const void* bias, int bias_code,
                                 void* out_ptr, int64_t m, int64_t n, int64_t k,
                                 cudaStream_t stream) {
  constexpr int kThreads = (kBN / 8) * 32;
  const dim3 grid(static_cast<unsigned int>((n + kBN - 1) / kBN), 1);
  if (m <= 8) {
    Fp8ScaledMmaQuantSiluMulKernel<TOut, XT, kBN, kBK, 8, kStages><<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const XT*>(x_ptr),
        reinterpret_cast<const c10::Float8_e4m3fn*>(w_ptr), w_scale, w_scale_numel, bias,
        bias_code, reinterpret_cast<TOut*>(out_ptr), m, n, k, 1e-10f);
  } else {
    Fp8ScaledMmaQuantSiluMulKernel<TOut, XT, kBN, kBK, 16, kStages><<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const XT*>(x_ptr),
        reinterpret_cast<const c10::Float8_e4m3fn*>(w_ptr), w_scale, w_scale_numel, bias,
        bias_code, reinterpret_cast<TOut*>(out_ptr), m, n, k, 1e-10f);
  }
}

template <typename TOut, typename XT>
void LaunchFp8MmaQuantSiluMul(const void* x_ptr, const void* w_ptr, const float* w_scale,
                              int64_t w_scale_numel, const void* bias, int bias_code,
                              void* out_ptr, int64_t m, int64_t n, int64_t k,
                              cudaStream_t stream) {
  LaunchFp8MmaQuantSiluMulCfg<TOut, XT, 32, 256, 3>(x_ptr, w_ptr, w_scale, w_scale_numel, bias,
                                                    bias_code, out_ptr, m, n, k, stream);
}

torch::Tensor Fp8ScaledMmQuantSiluMul(const torch::Tensor& x, const torch::Tensor& w_q,
                                      const torch::Tensor& w_scale,
                                      const std::optional<torch::Tensor>& bias_opt,
                                      const std::optional<at::ScalarType>& out_dtype_opt) {
  const char* op = "fp8_scaled_mm_quant_silu_mul";
  TORCH_CHECK(x.is_cpu() || x.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  const auto device = x.device();
  TORCH_CHECK(w_q.device() == device && w_scale.device() == device, "tinyops.", op,
              ": device mismatch");
  const auto x_dtype = x.scalar_type();
  TORCH_CHECK(x_dtype == at::kFloat || x_dtype == at::kHalf || x_dtype == at::kBFloat16,
              "tinyops.", op, ": x must be float32/float16/bfloat16");
  TORCH_CHECK(w_q.scalar_type() == at::kFloat8_e4m3fn, "tinyops.", op,
              ": w_q must be float8_e4m3fn");
  TORCH_CHECK(w_scale.scalar_type() == at::kFloat, "tinyops.", op,
              ": w_scale must be float32");
  TORCH_CHECK(x.dim() == 2 && w_q.dim() == 2, "tinyops.", op, ": x and w_q must be 2-D");
  TORCH_CHECK(x.is_contiguous() && w_q.is_contiguous() && w_scale.is_contiguous(), "tinyops.", op,
              ": inputs must be contiguous");
  const int64_t m = x.size(0);
  const int64_t k = x.size(1);
  TORCH_CHECK(w_q.size(1) == k, "tinyops.", op, ": K mismatch between x and w_q");
  TORCH_CHECK(w_q.size(0) % 2 == 0, "tinyops.", op,
              ": w_q rows must be 2*N (merged gate|up), got ", w_q.size(0));
  const int64_t n = w_q.size(0) / 2;
  TORCH_CHECK(w_scale.numel() == 1 || w_scale.numel() == 2 * n, "tinyops.", op,
              ": w_scale must be scalar or per-column (2N,)");
  int bias_code = 0;
  const void* bias_ptr = nullptr;
  if (bias_opt.has_value()) {
    const auto& bias = *bias_opt;
    TORCH_CHECK(bias.device() == device && bias.dim() == 1 && bias.size(0) == 2 * n &&
                    bias.is_contiguous(),
                "tinyops.", op, ": bias must be contiguous (2N,) on the same device");
    if (bias.scalar_type() == at::kFloat) {
      bias_code = 0;
    } else if (bias.scalar_type() == at::kHalf) {
      bias_code = 1;
    } else if (bias.scalar_type() == at::kBFloat16) {
      bias_code = 2;
    } else {
      TORCH_CHECK(false, "tinyops.", op, ": bias must be float32/float16/bfloat16");
    }
    bias_ptr = bias.data_ptr();
  }
  const at::ScalarType out_dtype = out_dtype_opt.value_or(at::kBFloat16);
  TORCH_CHECK(out_dtype == at::kFloat || out_dtype == at::kHalf || out_dtype == at::kBFloat16,
              "tinyops.", op, ": out_dtype must be float32/float16/bfloat16");
  auto out = torch::empty({m, n}, x.options().dtype(out_dtype));
  if (m == 0 || n == 0) {
    return out;
  }
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    int major = 0;
    int minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                           static_cast<int>(device.index()));
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                           static_cast<int>(device.index()));
    if ((major > 8 || (major == 8 && minor >= 9)) && m <= 16 && k % 256 == 0) {
#define TINYOPS_DISPATCH_SILU_X(TOUT)                                                          \
  do {                                                                                         \
    switch (x_dtype) {                                                                         \
      case at::kFloat:                                                                         \
        LaunchFp8MmaQuantSiluMul<TOUT, float>(                                                 \
            x.data_ptr(), w_q.data_ptr(), w_scale.data_ptr<float>(), w_scale.numel(),          \
            bias_ptr, bias_code, out.data_ptr(), m, n, k, at::cuda::getCurrentCUDAStream());   \
        break;                                                                                 \
      case at::kHalf:                                                                          \
        LaunchFp8MmaQuantSiluMul<TOUT, at::Half>(                                              \
            x.data_ptr(), w_q.data_ptr(), w_scale.data_ptr<float>(), w_scale.numel(),          \
            bias_ptr, bias_code, out.data_ptr(), m, n, k, at::cuda::getCurrentCUDAStream());   \
        break;                                                                                 \
      default:                                                                                 \
        LaunchFp8MmaQuantSiluMul<TOUT, at::BFloat16>(                                          \
            x.data_ptr(), w_q.data_ptr(), w_scale.data_ptr<float>(), w_scale.numel(),          \
            bias_ptr, bias_code, out.data_ptr(), m, n, k, at::cuda::getCurrentCUDAStream());   \
        break;                                                                                 \
    }                                                                                          \
  } while (0)
      if (out_dtype == at::kFloat) {
        TINYOPS_DISPATCH_SILU_X(float);
      } else if (out_dtype == at::kHalf) {
        TINYOPS_DISPATCH_SILU_X(at::Half);
      } else {
        TINYOPS_DISPATCH_SILU_X(at::BFloat16);
      }
#undef TINYOPS_DISPATCH_SILU_X
      TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
      return out;
    }
  }
  // Fallback (sm_86, M > 16, K % 256 != 0, CPU): gate_up quant GEMM + SwiGLU.
  auto gate_up = Fp8ScaledMmQuant(x, w_q, w_scale, bias_opt, out_dtype_opt);
  return GatedActivation(gate_up, "silu");
}

}  // namespace tinyops
