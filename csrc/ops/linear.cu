/*!
 * \file tinyops/ops/linear.cu
 * \brief Linear layer: y = x @ weight^T + bias.
 *
 * x is (..., K), weight is (N, K) and the optional bias is (N,); the leading
 * dimensions of x are flattened to M = prod(x.shape[:-1]). On CUDA the GEMM
 * runs through CUTLASS 2.x device::Gemm (fp16 / bf16 Tensor Cores with fp32
 * accumulation, fp32 SIMT for float32) when 3rdparty/cutlass is available and
 * the tensor alignment allows vectorized loads; otherwise (odd shapes / missing
 * CUTLASS) a simple fp32-accumulating CUDA kernel handles the case. When bias
 * is present the CUTLASS epilogue adds it in fp32, either by reading the bias
 * row as the C operand with leading dimension 0 (regular GEMM) or by
 * pre-filling the output with the broadcast bias before a split-K GEMM
 * (beta = 1), so the result is rounded only once.
 */
#include <algorithm>
#include <climits>
#include <cstdint>
#include <optional>
#include <type_traits>

#include <ATen/Dispatch.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>

#include "tinyops/awq.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

#if defined(__has_include)
#if __has_include(<cutlass/cutlass.h>)
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/conversion_op.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/device/gemm_splitk_parallel.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/numeric_types.h>
#include <cutlass/reduction/thread/reduction_operators.h>
#define TINYOPS_HAS_CUTLASS 1
#endif
#endif
#ifndef TINYOPS_HAS_CUTLASS
#define TINYOPS_HAS_CUTLASS 0
#endif

namespace tinyops {
namespace {

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t>
void LinearCpu(const scalar_t* x, const scalar_t* w, const scalar_t* bias, scalar_t* y,
               int64_t M, int64_t N, int64_t K) {
  for (int64_t m = 0; m < M; ++m) {
    const scalar_t* xr = x + m * K;
    scalar_t* yr = y + m * N;
    for (int64_t n = 0; n < N; ++n) {
      const scalar_t* wr = w + n * K;
      float acc = 0.0f;
      for (int64_t k = 0; k < K; ++k) {
        acc += static_cast<float>(xr[k]) * static_cast<float>(wr[k]);
      }
      if (bias != nullptr) {
        acc += static_cast<float>(bias[n]);
      }
      yr[n] = static_cast<scalar_t>(acc);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA fallback (odd shapes / unaligned tensors / no CUTLASS)
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void LinearNaiveKernel(const scalar_t* __restrict__ x, const scalar_t* __restrict__ w,
                                  const scalar_t* __restrict__ bias, scalar_t* __restrict__ y,
                                  int64_t M, int64_t N, int64_t K) {
  const int64_t total = M * N;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t m = idx / N;
    const int64_t n = idx % N;
    const scalar_t* xr = x + m * K;
    const scalar_t* wr = w + n * K;
    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
      acc += static_cast<float>(xr[k]) * static_cast<float>(wr[k]);
    }
    if (bias != nullptr) {
      acc += static_cast<float>(bias[n]);
    }
    y[idx] = static_cast<scalar_t>(acc);
  }
}

template <typename scalar_t>
__global__ void FillBiasScalarKernel(scalar_t* __restrict__ y, const scalar_t* __restrict__ bias,
                                     int64_t total, int64_t N) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    y[idx] = bias[idx % N];
  }
}

template <typename scalar_t>
__global__ void FillBiasVecKernel(scalar_t* __restrict__ y, const scalar_t* __restrict__ bias,
                                  int64_t total_vec, int64_t N) {
  using Traits = RowVecTraits<scalar_t>;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(y);
  for (int64_t vi = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vi < total_vec; vi += stride) {
    const int64_t col = (vi * Traits::kElems) % N;
    yv[vi] = *reinterpret_cast<const typename Traits::Raw*>(bias + col);
  }
}

// Pre-fill the output with the broadcast bias so a split-K CUTLASS GEMM (which
// does not read C) can use beta = 1 and add it in fp32 before rounding.
template <typename scalar_t>
void LaunchFillBiasCuda(scalar_t* y, const scalar_t* bias, int64_t total, int64_t N,
                        cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    const bool vectorized = N % kElems == 0 && IsAligned16(y) && IsAligned16(bias);
    if (vectorized) {
      const int64_t total_vec = total / kElems;
      const unsigned int blocks = NumBlocks(total_vec, kThreadsPerBlock);
      FillBiasVecKernel<scalar_t><<<blocks, kThreadsPerBlock, 0, stream>>>(y, bias, total_vec, N);
    } else {
      const unsigned int blocks = NumBlocks(total, kThreadsPerBlock);
      FillBiasScalarKernel<scalar_t><<<blocks, kThreadsPerBlock, 0, stream>>>(y, bias, total, N);
    }
  }
}

// ---------------------------------------------------------------------------
// Tiny-M (decode) kernel
//
// Each warp computes one output row n = blockIdx.x * 8 + warp for up to kM
// rows (compile-time bucket). The weight row is streamed once with 128-bit
// vector loads and x rows are read directly from global memory (they are tiny
// and hit L1/L2 across warps), so there are no barriers and no shared-memory
// traffic. Bias is added in fp32 before the single output rounding.
// Requires: K % kVec == 0 and 16-byte aligned x / weight pointers.
// ---------------------------------------------------------------------------
template <typename scalar_t, int kM>
__global__ void LinearTinyMKernel(const scalar_t* __restrict__ x, const scalar_t* __restrict__ w,
                                  const scalar_t* __restrict__ bias, scalar_t* __restrict__ y,
                                  int M, int64_t N, int64_t K) {
  using Traits = RowVecTraits<scalar_t>;
  using Raw = typename Traits::Raw;
  constexpr int kVec = Traits::kElems;
  constexpr int kWarps = 8;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t n = static_cast<int64_t>(blockIdx.x) * kWarps + warp;
  if (n >= N) {
    return;
  }
  const scalar_t* wrow = w + n * K;

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] = 0.0f;
  }

  for (int64_t k = static_cast<int64_t>(lane) * kVec; k < K; k += 32 * kVec) {
    float wf[kVec];
    Traits::Unpack(*reinterpret_cast<const Raw*>(wrow + k), wf);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      if (m < M) {
        float xf[kVec];
        Traits::Unpack(*reinterpret_cast<const Raw*>(x + static_cast<int64_t>(m) * K + k), xf);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          sum += wf[i] * xf[i];
        }
        acc[m] += sum;
      }
    }
  }

  const float bval = (bias != nullptr) ? static_cast<float>(bias[n]) : 0.0f;
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
      }
      if (lane == 0) {
        y[static_cast<int64_t>(m) * N + n] = static_cast<scalar_t>(v + bval);
      }
    }
  }
}

// Very small N path: one 128-thread block per output row reduces over K for all
// M <= 8 rows, so tiny projections (e.g. GDN gate projections with N=32) still
// expose enough blocks/warps to hide memory latency.
template <typename scalar_t, int kM>
__global__ void LinearTinyNKernel(const scalar_t* __restrict__ x, const scalar_t* __restrict__ w,
                                  const scalar_t* __restrict__ bias, scalar_t* __restrict__ y,
                                  int M, int64_t N, int64_t K) {
  using Traits = RowVecTraits<scalar_t>;
  using Raw = typename Traits::Raw;
  constexpr int kVec = Traits::kElems;
  constexpr int kThreads = 128;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t n = blockIdx.x;
  if (n >= N) {
    return;
  }
  const scalar_t* wrow = w + n * K;
  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] = 0.0f;
  }
  for (int64_t k = static_cast<int64_t>(tid) * kVec; k < K; k += kThreads * kVec) {
    float wf[kVec];
    Traits::Unpack(*reinterpret_cast<const Raw*>(wrow + k), wf);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      if (m < M) {
        float xf[kVec];
        Traits::Unpack(*reinterpret_cast<const Raw*>(x + static_cast<int64_t>(m) * K + k), xf);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          sum += wf[i] * xf[i];
        }
        acc[m] += sum;
      }
    }
  }
  __shared__ float shared[kM][kThreads / 32];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
      }
      if (lane == 0) {
        shared[m][warp] = v;
      }
    }
  }
  __syncthreads();
  if (tid < M) {
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) {
      v += shared[tid][w];
    }
    const float bval = (bias != nullptr) ? static_cast<float>(bias[n]) : 0.0f;
    y[static_cast<int64_t>(tid) * N + n] = static_cast<scalar_t>(v + bval);
  }
}

template <typename scalar_t>
bool TryLaunchTinyM(const scalar_t* x, const scalar_t* w, const scalar_t* bias, scalar_t* y,
                    int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kVec = RowVecTraits<scalar_t>::kElems;
    constexpr int kThreads = 256;
    if (K % kVec != 0 || !IsAligned16(x) || !IsAligned16(w) || M > 8) {
      return false;
    }
    const int m = static_cast<int>(M);
    if (N <= 64 && K >= 512) {
      const unsigned int blocks = static_cast<unsigned int>(N);
      if (m <= 1) {
        LinearTinyNKernel<scalar_t, 1><<<blocks, 128, 0, stream>>>(x, w, bias, y, m, N, K);
      } else if (m <= 2) {
        LinearTinyNKernel<scalar_t, 2><<<blocks, 128, 0, stream>>>(x, w, bias, y, m, N, K);
      } else if (m <= 4) {
        LinearTinyNKernel<scalar_t, 4><<<blocks, 128, 0, stream>>>(x, w, bias, y, m, N, K);
      } else {
        LinearTinyNKernel<scalar_t, 8><<<blocks, 128, 0, stream>>>(x, w, bias, y, m, N, K);
      }
      return true;
    }
    const unsigned int blocks = static_cast<unsigned int>((N + 7) / 8);
    if (m <= 1) {
      LinearTinyMKernel<scalar_t, 1><<<blocks, kThreads, 0, stream>>>(x, w, bias, y, m, N, K);
    } else if (m <= 2) {
      LinearTinyMKernel<scalar_t, 2><<<blocks, kThreads, 0, stream>>>(x, w, bias, y, m, N, K);
    } else if (m <= 4) {
      LinearTinyMKernel<scalar_t, 4><<<blocks, kThreads, 0, stream>>>(x, w, bias, y, m, N, K);
    } else {
      LinearTinyMKernel<scalar_t, 8><<<blocks, kThreads, 0, stream>>>(x, w, bias, y, m, N, K);
    }
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// cp.async helpers (sm_80+): 16-byte global -> shared copies with a predicate
// that zero-fills the destination instead of reading memory.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void CpAsync16(void* smem, const void* gmem, bool pred) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int src_size = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr), "l"(gmem),
               "r"(src_size));
}

__device__ __forceinline__ void CpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void CpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// ---------------------------------------------------------------------------
// Small-M fp32 SIMT tile kernel (decode / small prefill)
//
// A block computes a BM x BN output tile from padded shared memory (row stride
// 36 floats keeps the float4 bank groups conflict free) with per-thread
// register tiling (kTM rows x kTN cols: 2x2 / 4x4 / 4x8 for BM = 16 / 32 / 64).
// K tiles stream through a 4-stage cp.async ring (3 tiles in flight per block)
// so global loads never block on registers and one barrier per K tile is
// enough. Bias is added in fp32 in the epilogue (single rounding).
// Requires: K % 4 == 0 and 16-byte aligned x / weight pointers.
// ---------------------------------------------------------------------------
template <int BM, int BN, int kStages, int kThreads>
__global__ void LinearSmallMF32Kernel(const float* __restrict__ x,
                                      const float* __restrict__ w,
                                      const float* __restrict__ bias, float* __restrict__ y,
                                      int64_t M, int64_t N, int64_t K) {
  constexpr int kBN = BN;
  constexpr int kBK = 32;
  constexpr int kStride = kBK + 4;  // 36 floats per row (16B aligned)
  constexpr int kTM = (BM == 16) ? 2 : 4;
  constexpr int kMG = BM / kTM;         // 8 / 8 / 16 row groups
  constexpr int kNG = kThreads / kMG;   // column groups
  constexpr int kTN = kBN / kNG;        // 2 / 4 / 8 columns per thread
  constexpr int kAChunks = BM * (kBK / 4);
  constexpr int kBChunks = kBN * (kBK / 4);
  constexpr int kAIters = kAChunks / kThreads;
  constexpr int kBIters = kBChunks / kThreads;

  // Dynamic shared memory: kStages * (BM + BN) * kStride floats.
  extern __shared__ __align__(16) uint32_t smem_raw[];
  float* smem = reinterpret_cast<float*>(smem_raw);
  float* sA = smem;                           // [kStages][BM][kStride]
  float* sB = smem + kStages * BM * kStride;  // [kStages][kBN][kStride]

  const int tid = threadIdx.x;
  const int m_g = tid / kNG;
  const int n_g = tid % kNG;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBN;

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
    float* sb = &sB[stage * kBN * kStride];
#pragma unroll
    for (int it = 0; it < kAIters; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 3;
      const int c4 = idx & 7;
      const int64_t gm = m0 + r;
      const int64_t gk = k0 + c4 * 4;
      CpAsync16(&sa[r * kStride + c4 * 4], x + gm * K + gk, gm < M && gk < K);
    }
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 3;
      const int c4 = idx & 7;
      const int64_t gn = n0 + r;
      const int64_t gk = k0 + c4 * 4;
      CpAsync16(&sb[r * kStride + c4 * 4], w + gn * K + gk, gn < N && gk < K);
    }
  };

  auto compute_tile = [&](int stage) {
    const float* sa = &sA[stage * BM * kStride];
    const float* sb = &sB[stage * kBN * kStride];
#pragma unroll
    for (int ks = 0; ks < kBK; ks += 4) {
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

  const int64_t k_tiles = (K + kBK - 1) / kBK;
  for (int s = 0; s < kStages - 1 && s < k_tiles; ++s) {
    issue_tile(static_cast<int64_t>(s) * kBK, s);
    CpAsyncCommit();
  }
  for (int64_t t = 0; t < k_tiles; ++t) {
    const int stage = static_cast<int>(t % kStages);
    const int64_t remaining = k_tiles - 1 - t;
    if (remaining >= kStages - 2) {
      CpAsyncWait<kStages - 2>();
    } else if (remaining == 1) {
      CpAsyncWait<1>();
    } else {
      CpAsyncWait<0>();
    }
    __syncthreads();
    compute_tile(stage);
    if (t + kStages - 1 < k_tiles) {
      issue_tile((t + kStages - 1) * kBK, static_cast<int>((t + kStages - 1) % kStages));
      CpAsyncCommit();
    }
  }
#pragma unroll
  for (int i = 0; i < kTM; ++i) {
    const int64_t r = m0 + m_g + i * kMG;
    if (r >= M) {
      continue;
    }
    float* yrow = y + r * N;
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      const int64_t c = n0 + n_g + j * kNG;
      if (c < N) {
        float v = acc[i][j];
        if (bias != nullptr) {
          v += bias[c];
        }
        yrow[c] = v;
      }
    }
  }
}

template <int BM, int BN, int kStages = 4, int kThreads = 128>
void LaunchSmallMF32(const float* x, const float* w, const float* bias, float* y, int64_t M,
                     int64_t N, int64_t K, cudaStream_t stream) {
  constexpr int kSmemBytes = kStages * (BM + BN) * 36 * 4;
  if constexpr (kSmemBytes > 48 * 1024) {
    cudaFuncSetAttribute(LinearSmallMF32Kernel<BM, BN, kStages, kThreads>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
  }
  const dim3 grid(static_cast<unsigned int>(CeilDiv(N, BN)),
                  static_cast<unsigned int>(CeilDiv(M, BM)));
  LinearSmallMF32Kernel<BM, BN, kStages, kThreads>
      <<<grid, kThreads, kSmemBytes, stream>>>(x, w, bias, y, M, N, K);
}

bool TryLaunchSmallMF32(const float* x, const float* w, const float* bias, float* y, int64_t M,
                        int64_t N, int64_t K, cudaStream_t stream) {
  if (K <= 0 || K % 4 != 0 || !IsAligned16(x) || !IsAligned16(w)) {
    return false;
  }
  if (M <= 16) {
    // BN = 32 doubles the block count so every SM streams weights from HBM.
    LaunchSmallMF32<16, 32>(x, w, bias, y, M, N, K, stream);
  } else if (M <= 32) {
    LaunchSmallMF32<32, 64>(x, w, bias, y, M, N, K, stream);
  } else {
    LaunchSmallMF32<64, 64>(x, w, bias, y, M, N, K, stream);
  }
  return true;
}

// ---------------------------------------------------------------------------
// Small-M float16 / bfloat16 Tensor Core tile kernel (decode / small prefill)
//
// A block computes a BM x BN output tile (BM = 16/32/64, BN = 32 / 64) with
// 4 warps (BM = 64: 8 warps); every warp owns 16 rows and kNTiles 8-column
// fragments, running mma.sync.m16n8k16 (fp32 accumulate) fed by ldmatrix from
// padded shared memory (row stride 36 words). K tiles stream through a 4-stage
// cp.async ring (3 K tiles in flight per block). Bias is added in fp32 in the
// epilogue (single rounding).
// Requires: K % 8 == 0, N % 2 == 0 and 16-byte aligned x / weight / y pointers.
// ---------------------------------------------------------------------------
template <typename T, int BM, int BN>
__global__ void LinearSmallMTCKernel(const T* __restrict__ x, const T* __restrict__ w,
                                     const T* __restrict__ bias, int bias_code,
                                     T* __restrict__ y, int64_t M, int64_t N, int64_t K) {
  constexpr int kBN = BN;
  constexpr int kBK = 64;  // 32 words = 4 k16 MMA steps
  constexpr int kThreads = (BM == 64) ? 256 : 128;
  constexpr int kWarps = kThreads / 32;
  constexpr int kWarpsM = BM / 16;            // 1 / 2 / 4
  constexpr int kWarpsN = kWarps / kWarpsM;   // 4 / 2 / 2
  constexpr int kNTiles = kBN / kWarpsN / 8;  // BN=32: 1 / 2 / 2; BN=64: 2 / 4 / 4
  constexpr int kStride = kBK / 2 + 4;        // 36 four-byte words per row
  constexpr int kKSteps = kBK / 16;           // 4
  constexpr int kChunks = kBK / 8;            // 8 uint4 chunks per row
  constexpr int kStages = 4;
  constexpr int kAChunks = BM * kChunks;
  constexpr int kBChunks = kBN * kChunks;
  constexpr int kAIters = kAChunks / kThreads;
  constexpr int kBIters = kBChunks / kThreads;

  // Dynamic shared memory: kStages * (BM + BN) * kStride words.
  extern __shared__ __align__(16) uint32_t smem_raw[];
  uint32_t* sA = smem_raw;                          // [kStages][BM][kStride]
  uint32_t* sB = smem_raw + kStages * BM * kStride; // [kStages][kBN][kStride]

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBN;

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

  auto issue_tile = [&](int64_t k0, int stage) {
    uint32_t* sa = &sA[stage * BM * kStride];
    uint32_t* sb = &sB[stage * kBN * kStride];
#pragma unroll
    for (int it = 0; it < kAIters; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 3;
      const int c8 = idx & 7;
      const int64_t gm = m0 + r;
      const int64_t gk = k0 + c8 * 8;
      CpAsync16(&sa[r * kStride + c8 * 4], x + gm * K + gk, gm < M && gk < K);
    }
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 3;
      const int c8 = idx & 7;
      const int64_t gn = n0 + r;
      const int64_t gk = k0 + c8 * 8;
      CpAsync16(&sb[r * kStride + c8 * 4], w + gn * K + gk, gn < N && gk < K);
    }
  };
  auto mma_tile = [&](int stage) {
    uint32_t* sa = &sA[stage * BM * kStride];
    uint32_t* sb = &sB[stage * kBN * kStride];
#pragma unroll
    for (int ks = 0; ks < kKSteps; ++ks) {
      uint32_t a[4];
      LdMatrixX4(a, &sa[row_a * kStride + ks * 8 + col_a]);
      // B fragments are prefetched one n-tile ahead: ldmatrix/mma are volatile
      // asm, so without this the compiler cannot hide the ldmatrix latency.
      uint32_t b[2][2];
      LdMatrixX2(b[0], &sb[row_b * kStride + ks * 8 + col_b]);
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        if (nt + 1 < kNTiles) {
          LdMatrixX2(b[(nt + 1) & 1],
                     &sb[(row_b + (nt + 1) * 8) * kStride + ks * 8 + col_b]);
        }
        MmaF16<T>::Run(acc[nt], a, b[nt & 1]);
      }
    }
  };

  const int64_t k_tiles = (K + kBK - 1) / kBK;
  for (int s = 0; s < kStages - 1 && s < k_tiles; ++s) {
    issue_tile(static_cast<int64_t>(s) * kBK, s);
    CpAsyncCommit();
  }
  for (int64_t t = 0; t < k_tiles; ++t) {
    const int stage = static_cast<int>(t % kStages);
    const int64_t remaining = k_tiles - 1 - t;
    if (remaining >= kStages - 2) {
      CpAsyncWait<kStages - 2>();
    } else if (remaining == 1) {
      CpAsyncWait<1>();
    } else {
      CpAsyncWait<0>();
    }
    __syncthreads();
    mma_tile(stage);
    if (t + kStages - 1 < k_tiles) {
      issue_tile((t + kStages - 1) * kBK, static_cast<int>((t + kStages - 1) % kStages));
      CpAsyncCommit();
    }
  }

  const int64_t row_base = m0 + warp_m * 16;
  const int64_t col_base = n0 + warp_n * kNTiles * 8;
  const int64_t r0 = row_base + group_id;
  const int64_t r1 = r0 + 8;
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
      StoreOut2<T>(y + r0 * N + col, acc[nt][0] + b0, acc[nt][1] + b1);
    }
    if (r1 < M) {
      StoreOut2<T>(y + r1 * N + col, acc[nt][2] + b0, acc[nt][3] + b1);
    }
  }
}

template <typename T, int BM, int BN>
void LaunchSmallMTC(const T* x, const T* w, const T* bias, T* y, int64_t M, int64_t N,
                    int64_t K, cudaStream_t stream) {
  constexpr int kSmemBytes = 4 * (BM + BN) * 36 * 4;
  constexpr int kThreads = (BM == 64) ? 256 : 128;
  if constexpr (kSmemBytes > 48 * 1024) {
    cudaFuncSetAttribute(LinearSmallMTCKernel<T, BM, BN>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
  }
  const int bias_code = (bias == nullptr) ? 0 : (std::is_same_v<T, at::Half> ? 1 : 2);
  const dim3 grid(static_cast<unsigned int>(CeilDiv(N, BN)),
                  static_cast<unsigned int>(CeilDiv(M, BM)));
  LinearSmallMTCKernel<T, BM, BN><<<grid, kThreads, kSmemBytes, stream>>>(x, w, bias, bias_code,
                                                                          y, M, N, K);
}

template <typename T>
bool TryLaunchSmallMTC(const T* x, const T* w, const T* bias, T* y, int64_t M, int64_t N,
                       int64_t K, cudaStream_t stream) {
  if (K <= 0 || K % 8 != 0 || (N & 1) != 0 || !IsAligned16(x) || !IsAligned16(w) ||
      !IsAligned16(y) || (bias != nullptr && !IsAligned16(bias))) {
    return false;
  }
  if (M <= 16) {
    // BN = 32 keeps 128 blocks in flight to use every SM for HBM streaming.
    LaunchSmallMTC<T, 16, 32>(x, w, bias, y, M, N, K, stream);
  } else if (M <= 32) {
    LaunchSmallMTC<T, 32, 64>(x, w, bias, y, M, N, K, stream);
  } else {
    LaunchSmallMTC<T, 64, 64>(x, w, bias, y, M, N, K, stream);
  }
  return true;
}

// ---------------------------------------------------------------------------
// CUTLASS 2.x device::Gemm path
// ---------------------------------------------------------------------------
#if TINYOPS_HAS_CUTLASS
namespace cutlass_impl {

// Tensor-core configs for float16 / bfloat16: A (M, K) row-major, B = weight^T
// (K, N) column-major, C/D (M, N) row-major. 128-bit alignment (8 elements)
// requires K % 8 == 0, N % 8 == 0 and 16-byte aligned pointers.
template <typename Element>
struct TensorOpGemm {
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using Epilogue = cutlass::epilogue::thread::LinearCombination<Element, 8, float, float>;
  using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;

  using Mid = cutlass::gemm::device::Gemm<
      Element, LayoutA, Element, LayoutB, Element, LayoutC, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      cutlass::gemm::GemmShape<32, 128, 32>, cutlass::gemm::GemmShape<32, 64, 32>,
      cutlass::gemm::GemmShape<16, 8, 16>, Epilogue, Swizzle, 3>;
  using Large = cutlass::gemm::device::Gemm<
      Element, LayoutA, Element, LayoutB, Element, LayoutC, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>,
      cutlass::gemm::GemmShape<16, 8, 16>, Epilogue, Swizzle, 3>;
  // 4-warp 64x64 tile (warp 32x32, 4 stages): more warps per SM than Mid
  // (2 warps) while exposing ~4x more CTAs than Large for small-grid shapes
  // (e.g. patch_embed M=256, N=1152 -> 72 CTAs).
  using Small64 = cutlass::gemm::device::Gemm<
      Element, LayoutA, Element, LayoutB, Element, LayoutC, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<32, 32, 32>,
      cutlass::gemm::GemmShape<16, 8, 16>, Epilogue, Swizzle, 4>;
  // Split-K variant of the 64x64 tile: fallback for narrow small-M shapes
  // where SmallMTC has no K-split and launches too few CTAs.
  using SplitKSmall = cutlass::gemm::device::GemmSplitKParallel<
      Element, LayoutA, Element, LayoutB, Element, LayoutC, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<32, 32, 32>,
      cutlass::gemm::GemmShape<16, 8, 16>, Epilogue,
      cutlass::epilogue::thread::Convert<float, 8, float, cutlass::FloatRoundStyle::round_to_nearest>,
      cutlass::reduction::thread::ReduceAdd<float, float, 8>,
      cutlass::gemm::threadblock::GemmSplitKHorizontalThreadblockSwizzle, 3>;
};

// fp32 SIMT configs (scalar loads / epilogue; the SIMT path requires
// kEpilogueElementsPerAccess == 1).
using GemmF32Large = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor, float, cutlass::layout::ColumnMajor, float,
    cutlass::layout::RowMajor, float, cutlass::arch::OpClassSimt, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 8>, cutlass::gemm::GemmShape<32, 64, 8>,
    cutlass::gemm::GemmShape<1, 1, 1>,
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3>;
using GemmF32Small = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor, float, cutlass::layout::ColumnMajor, float,
    cutlass::layout::RowMajor, float, cutlass::arch::OpClassSimt, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 64, 8>, cutlass::gemm::GemmShape<32, 32, 8>,
    cutlass::gemm::GemmShape<1, 1, 1>,
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2>;
// 8-warp 64x64 SIMT tile (warp 16x32): doubles warps per SM over GemmF32Small
// while keeping the 64x64 block tile, for small-grid fp32 shapes where CTA
// count is fixed (e.g. patch_embed M=256, N=1152 -> 72 CTAs).
using GemmF32Small8W = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor, float, cutlass::layout::ColumnMajor, float,
    cutlass::layout::RowMajor, float, cutlass::arch::OpClassSimt, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 64, 8>, cutlass::gemm::GemmShape<16, 32, 8>,
    cutlass::gemm::GemmShape<1, 1, 1>,
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3>;

// Split-K variant of the 128x128 Large SIMT tile: for M = 65..128 the plain
// 128x128 grid has only N/128 CTAs (32 for N=4096), so splitting K raises CTA
// count to ~2 full waves while keeping the higher per-SM efficiency of Large.
using SplitKF32Large = cutlass::gemm::device::GemmSplitKParallel<
    float, cutlass::layout::RowMajor, float, cutlass::layout::ColumnMajor, float,
    cutlass::layout::RowMajor, float, cutlass::arch::OpClassSimt, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 8>, cutlass::gemm::GemmShape<32, 64, 8>,
    cutlass::gemm::GemmShape<1, 1, 1>,
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::epilogue::thread::Convert<float, 1, float, cutlass::FloatRoundStyle::round_to_nearest>,
    cutlass::reduction::thread::ReduceAdd<float, float, 1>,
    cutlass::gemm::threadblock::GemmSplitKHorizontalThreadblockSwizzle, 2>;
// Split-K variant of a 64x128 SIMT tile (warp 32x64, same 64-accumulator
// register tiling as Large): for M <= 64 the 64-row m-tile matches M exactly
// (no wasted compute) while N/128 = 32 base blocks x split_k raise the CTA
// count to ~2 full waves.
using SplitKF32Mid = cutlass::gemm::device::GemmSplitKParallel<
    float, cutlass::layout::RowMajor, float, cutlass::layout::ColumnMajor, float,
    cutlass::layout::RowMajor, float, cutlass::arch::OpClassSimt, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 128, 8>, cutlass::gemm::GemmShape<32, 64, 8>,
    cutlass::gemm::GemmShape<1, 1, 1>,
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::epilogue::thread::Convert<float, 1, float, cutlass::FloatRoundStyle::round_to_nearest>,
    cutlass::reduction::thread::ReduceAdd<float, float, 1>,
    cutlass::gemm::threadblock::GemmSplitKHorizontalThreadblockSwizzle, 2>;
template <typename Gemm>
bool RunSplitKGemm(const typename Gemm::ElementA* a, const typename Gemm::ElementB* b,
                   typename Gemm::ElementC* d, int64_t M, int64_t N, int64_t K, float beta,
                   int split_k, cudaStream_t stream) {
  using ElementA = typename Gemm::ElementA;
  using ElementB = typename Gemm::ElementB;
  using ElementC = typename Gemm::ElementC;
  using LayoutA = typename Gemm::LayoutA;
  using LayoutB = typename Gemm::LayoutB;
  using LayoutC = typename Gemm::LayoutC;
  typename Gemm::Arguments args(
      cutlass::gemm::GemmCoord(static_cast<int>(M), static_cast<int>(N), static_cast<int>(K)),
      cutlass::TensorRef<ElementA const, LayoutA>(a, LayoutA(static_cast<int>(K))),
      cutlass::TensorRef<ElementB const, LayoutB>(b, LayoutB(static_cast<int>(K))),
      cutlass::TensorRef<ElementC const, LayoutC>(d, LayoutC(static_cast<int>(N))),
      cutlass::TensorRef<ElementC, LayoutC>(d, LayoutC(static_cast<int>(N))),
      typename Gemm::EpilogueOutputOp::Params(1.0f, beta), split_k);
  const size_t workspace_bytes = Gemm::get_workspace_size(args);
  c10::DataPtr workspace =
      c10::cuda::CUDACachingAllocator::get()->allocate(workspace_bytes);
  Gemm gemm_op;
  cutlass::Status status = gemm_op.initialize(args, workspace.get());
  if (status != cutlass::Status::kSuccess) {
    return false;
  }
  status = gemm_op.run(stream);
  return status == cutlass::Status::kSuccess;
}

template <typename Gemm>
bool RunGemm(const typename Gemm::ElementA* a, const typename Gemm::ElementB* b,
             const typename Gemm::ElementC* c, int64_t ldc, typename Gemm::ElementC* d,
             int64_t M, int64_t N, int64_t K, float beta, cudaStream_t stream) {
  using ElementA = typename Gemm::ElementA;
  using ElementB = typename Gemm::ElementB;
  using ElementC = typename Gemm::ElementC;
  using LayoutA = typename Gemm::LayoutA;
  using LayoutB = typename Gemm::LayoutB;
  using LayoutC = typename Gemm::LayoutC;
  typename Gemm::Arguments args(
      cutlass::gemm::GemmCoord(static_cast<int>(M), static_cast<int>(N), static_cast<int>(K)),
      cutlass::TensorRef<ElementA const, LayoutA>(a, LayoutA(static_cast<int>(K))),
      cutlass::TensorRef<ElementB const, LayoutB>(b, LayoutB(static_cast<int>(K))),
      cutlass::TensorRef<ElementC const, LayoutC>(c, LayoutC(static_cast<int>(ldc))),
      cutlass::TensorRef<ElementC, LayoutC>(d, LayoutC(static_cast<int>(N))),
      typename Gemm::EpilogueOutputOp::Params(1.0f, beta));
  Gemm gemm_op;
  cutlass::Status status = gemm_op.initialize(args, nullptr, stream);
  if (status != cutlass::Status::kSuccess) {
    return false;
  }
  status = gemm_op.run(stream);
  return status == cutlass::Status::kSuccess;
}

}  // namespace cutlass_impl
#endif  // TINYOPS_HAS_CUTLASS

template <typename scalar_t>
void LaunchLinearCuda(const scalar_t* x, const scalar_t* w, const scalar_t* bias, scalar_t* y,
                      int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    // Cached SM count for tile selection (Large 128x128 vs Mid 32x128).
    static int sm_count = 0;
    if (sm_count == 0) {
      int dev = 0;
      if (cudaGetDevice(&dev) == cudaSuccess) {
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
      }
      if (sm_count <= 0) {
        sm_count = 1;
      }
    }
    // Tiny-M decode path: dedicated vectorized GEMV-style kernel. float uses it
    // for M <= 4 (M = 5..8 is faster on the fp32 SIMT tile); float16 / bfloat16
    // use it only for M <= 2 (the TC tile wins from M = 3 upwards).
    constexpr int kTinyM = std::is_same_v<scalar_t, float> ? 4 : 2;
    bool done = false;
    bool small_m_splitk = false;
    if (K > 0 && M <= kTinyM) {
      done = TryLaunchTinyM<scalar_t>(x, w, bias, y, M, N, K, stream);
    }
    // Small-M tiled kernels (cp.async shared-memory pipeline + fused bias).
    if (!done && K > 0) {
      if constexpr (std::is_same_v<scalar_t, float>) {
        const int64_t large_blocks = ((M + 127) / 128) * ((N + 127) / 128);
        if (M <= 32 ||
            (M > 128 && M <= 256 && large_blocks * 2 < static_cast<int64_t>(sm_count))) {
          done = TryLaunchSmallMF32(x, w, bias, y, M, N, K, stream);
        }
      } else {
        if (M <= 64) {
          // SmallMTC has no split-K: with narrow N and a long K reduction the
          // grid is only N/64 CTAs (e.g. M=50, N=1024, K=4096 -> 16 CTAs on
          // 70-80 SMs). Defer those shapes to CUTLASS SplitKSmall below.
          small_m_splitk = M > 16 && N <= 2048 && K >= 2048 &&
                           (bias == nullptr || K >= 4096);
          if (!small_m_splitk) {
            done = TryLaunchSmallMTC<scalar_t>(x, w, bias, y, M, N, K, stream);
          }
        }
      }
    }

    bool used_cutlass = false;
#if TINYOPS_HAS_CUTLASS
    const bool dims_fit_int = M <= INT_MAX && N <= INT_MAX && K <= INT_MAX;
    if (!done && K > 0 && dims_fit_int) {
      const float beta = bias != nullptr ? 1.0f : 0.0f;
      if constexpr (std::is_same_v<scalar_t, float>) {
        // The bias row is passed as the C matrix operand with leading dimension
        // 0 (every output row reads the same bias vector), so the epilogue adds
        // it in fp32 without a separate pre-fill kernel. Split-K (which does
        // not read C) still pre-fills the output.
        const bool bias_fused = bias != nullptr;
        const scalar_t* c_ptr = bias_fused ? bias : y;
        const int64_t ldc = bias_fused ? 0 : N;
        auto fill_bias = [&] {
          if (bias != nullptr) {
            LaunchFillBiasCuda<scalar_t>(y, bias, M * N, N, stream);
          }
        };
        if (M <= 128) {
          if (M > 64) {
            // M = 65..128: split-K on the 128x128 Large tile (higher per-SM
            // efficiency than the 64x128 SIMT tile, split raises the CTA count
            // to ~2 full waves).
            const int64_t base_blocks = ((N + 127) / 128);
            int split_k = static_cast<int>((160 + base_blocks - 1) / base_blocks);
            split_k = std::min(split_k, 8);
            split_k = std::min<int64_t>(split_k, std::max<int64_t>(1, (K / 8) / 4));
            if (split_k >= 2) {
              fill_bias();
              used_cutlass = cutlass_impl::RunSplitKGemm<cutlass_impl::SplitKF32Large>(
                  x, w, y, M, N, K, beta, split_k, stream);
            } else {
              used_cutlass = cutlass_impl::RunGemm<cutlass_impl::GemmF32Large>(
                  x, w, c_ptr, ldc, y, M, N, K, beta, stream);
            }
          } else {
            const int64_t m_tiles = (M + 63) / 64;
            const int64_t base_blocks = m_tiles * ((N + 127) / 128);
            int split_k = static_cast<int>((160 + base_blocks - 1) / base_blocks);
            split_k = std::min(split_k, 8);
            split_k = std::min<int64_t>(split_k, std::max<int64_t>(1, (K / 8) / 4));
            if (split_k >= 2) {
              fill_bias();
              used_cutlass = cutlass_impl::RunSplitKGemm<cutlass_impl::SplitKF32Mid>(
                  x, w, y, M, N, K, beta, split_k, stream);
            } else {
              used_cutlass = cutlass_impl::RunGemm<cutlass_impl::GemmF32Small>(
                  x, w, c_ptr, ldc, y, M, N, K, beta, stream);
            }
          }
        } else {
          // Large 128x128 tiles need enough CTAs to fill the GPU; for small
          // grids (e.g. patch_embed M=256, N=1152 -> 18 CTAs) fall back to the
          // 64x64 tile which exposes ~4x more parallelism.
          const int64_t large_blocks = ((M + 127) / 128) * ((N + 127) / 128);
          if (large_blocks * 2 < sm_count) {
            const int64_t small_blocks = ((M + 63) / 64) * ((N + 63) / 64);
            if (small_blocks * 8 < static_cast<int64_t>(sm_count) * 16) {
              used_cutlass = cutlass_impl::RunGemm<cutlass_impl::GemmF32Small8W>(
                  x, w, c_ptr, ldc, y, M, N, K, beta, stream);
            } else {
              used_cutlass = cutlass_impl::RunGemm<cutlass_impl::GemmF32Small>(
                  x, w, c_ptr, ldc, y, M, N, K, beta, stream);
            }
          } else {
            used_cutlass = cutlass_impl::RunGemm<cutlass_impl::GemmF32Large>(
                x, w, c_ptr, ldc, y, M, N, K, beta, stream);
          }
        }
      } else {
        constexpr int kAlign = 8;
        if (K % kAlign == 0 && N % kAlign == 0 && IsAligned16(x) && IsAligned16(w) &&
            IsAligned16(y)) {
          using Element = std::conditional_t<std::is_same_v<scalar_t, at::Half>,
                                             cutlass::half_t, cutlass::bfloat16_t>;
          static_assert(sizeof(Element) == sizeof(scalar_t), "cutlass element size mismatch");
          const Element* a = reinterpret_cast<const Element*>(x);
          const Element* b = reinterpret_cast<const Element*>(w);
          Element* d = reinterpret_cast<Element*>(y);
          // Fuse the bias through the C operand (ld = 0) when it is 16-byte
          // aligned for the 8-element epilogue access; otherwise pre-fill.
          const bool bias_fused = bias != nullptr && IsAligned16(bias);
          if (bias != nullptr && !bias_fused) {
            LaunchFillBiasCuda<scalar_t>(y, bias, M * N, N, stream);
          }
          const Element* c_ptr = bias_fused ? reinterpret_cast<const Element*>(bias) : d;
          const int64_t ldc = bias_fused ? 0 : N;
          if (M <= 64) {
            if (small_m_splitk) {
              const int64_t base_blocks = (N + 63) / 64;
              int split_k = static_cast<int>((256 + base_blocks - 1) / base_blocks);
              split_k = std::min(split_k, 8);
              split_k = std::min<int64_t>(split_k, std::max<int64_t>(1, K / 32));
              if (split_k >= 2) {
                if (bias != nullptr && bias_fused) {
                  LaunchFillBiasCuda<scalar_t>(y, bias, M * N, N, stream);
                }
                used_cutlass = cutlass_impl::RunSplitKGemm<
                    typename cutlass_impl::TensorOpGemm<Element>::SplitKSmall>(
                    a, b, d, M, N, K, beta, split_k, stream);
              }
            }
            if (!used_cutlass) {
              // Shapes SmallMTC rejects (misaligned pointers / odd N) or
              // narrow shapes without enough K to split land on the 32x128 tile.
              used_cutlass = cutlass_impl::RunGemm<
                  typename cutlass_impl::TensorOpGemm<Element>::Mid>(a, b, c_ptr, ldc, d, M, N,
                                                                    K, beta, stream);
            }
          } else if (M <= 128) {
            used_cutlass = cutlass_impl::RunGemm<
                typename cutlass_impl::TensorOpGemm<Element>::Mid>(a, b, c_ptr, ldc, d, M, N,
                                                                  K, beta, stream);
          } else {
            // Small grids (e.g. patch_embed M=256, N=1152 -> 72 CTAs) use the
            // 64x64 tile, which beats the 32x128 tile there; large grids use
            // the 128x128 tile.
            const int64_t large_blocks = ((M + 127) / 128) * ((N + 127) / 128);
            if (large_blocks * 2 < sm_count) {
              const int64_t small_blocks = ((M + 63) / 64) * ((N + 63) / 64);
              if (small_blocks * 4 >= sm_count) {
                used_cutlass = cutlass_impl::RunGemm<
                    typename cutlass_impl::TensorOpGemm<Element>::Small64>(a, b, c_ptr, ldc, d,
                                                                           M, N, K, beta, stream);
              } else {
                used_cutlass = cutlass_impl::RunGemm<
                    typename cutlass_impl::TensorOpGemm<Element>::Mid>(a, b, c_ptr, ldc, d, M,
                                                                       N, K, beta, stream);
              }
            } else {
              used_cutlass = cutlass_impl::RunGemm<
                  typename cutlass_impl::TensorOpGemm<Element>::Large>(a, b, c_ptr, ldc, d, M,
                                                                       N, K, beta, stream);
            }
          }
        }
      }
    }
#endif
    if (!done && !used_cutlass) {
      const unsigned int blocks = NumBlocks(M * N, kThreadsPerBlock);
      LinearNaiveKernel<scalar_t>
          <<<blocks, kThreadsPerBlock, 0, stream>>>(x, w, bias, y, M, N, K);
    }
  }
}

}  // namespace

torch::Tensor Linear(const torch::Tensor& x, const torch::Tensor& weight,
                     const std::optional<torch::Tensor>& bias_opt) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.linear: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.dim() >= 1, "tinyops.linear: x must have at least 1 dimension, got ", x.sizes());
  TORCH_CHECK(weight.dim() == 2, "tinyops.linear: weight must be 2-D (N, K), got ",
              weight.sizes());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.linear: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(weight.scalar_type() == x.scalar_type(),
              "tinyops.linear: weight dtype ", weight.scalar_type(), " must match x dtype ",
              x.scalar_type());
  TORCH_CHECK(weight.device() == x.device(),
              "tinyops.linear: weight must be on the same device as x");
  TORCH_CHECK(x.is_contiguous(), "tinyops.linear: x must be contiguous");
  TORCH_CHECK(weight.is_contiguous(), "tinyops.linear: weight must be contiguous");

  const int64_t K = x.size(-1);
  const int64_t N = weight.size(0);
  TORCH_CHECK(weight.size(1) == K, "tinyops.linear: weight K dim ", weight.size(1),
              " must match x last dim ", K);
  TORCH_CHECK(N >= 0 && K >= 0, "tinyops.linear: weight dimensions must be non-negative");

  const torch::Tensor* bias = nullptr;
  if (bias_opt.has_value()) {
    bias = &(*bias_opt);
    TORCH_CHECK(bias->dim() == 1, "tinyops.linear: bias must be 1-D (N,), got ", bias->sizes());
    TORCH_CHECK(bias->size(0) == N, "tinyops.linear: bias length ", bias->size(0),
                " must match weight out features ", N);
    TORCH_CHECK(bias->scalar_type() == x.scalar_type(),
                "tinyops.linear: bias dtype ", bias->scalar_type(), " must match x dtype ",
                x.scalar_type());
    TORCH_CHECK(bias->device() == x.device(),
                "tinyops.linear: bias must be on the same device as x");
    TORCH_CHECK(bias->is_contiguous(), "tinyops.linear: bias must be contiguous");
  }

  int64_t M = 1;
  for (int64_t i = 0; i + 1 < x.dim(); ++i) {
    M *= x.size(i);
  }
  std::vector<int64_t> out_shape(x.sizes().begin(), x.sizes().end() - 1);
  out_shape.push_back(N);
  torch::Tensor y = torch::empty(out_shape, x.options());
  if (M == 0 || N == 0) {
    return y;
  }

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "linear_cuda",
                                    [&] {
                                      const scalar_t* bias_ptr =
                                          bias != nullptr ? bias->data_ptr<scalar_t>() : nullptr;
                                      LaunchLinearCuda<scalar_t>(
                                          x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                          bias_ptr, y.data_ptr<scalar_t>(), M, N, K, stream);
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "linear_cpu", [&] {
    const scalar_t* bias_ptr = bias != nullptr ? bias->data_ptr<scalar_t>() : nullptr;
    LinearCpu<scalar_t>(x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(), bias_ptr,
                        y.data_ptr<scalar_t>(), M, N, K);
  });
  return y;
}

}  // namespace tinyops
