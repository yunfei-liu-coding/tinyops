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
 * is present the output is pre-filled with the broadcast bias and the CUTLASS
 * epilogue adds it in fp32 (beta = 1), so the result is rounded only once.
 */
#include <algorithm>
#include <climits>
#include <cstdint>
#include <optional>
#include <type_traits>

#include <ATen/Dispatch.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>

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

// Pre-fill the output with the broadcast bias so the CUTLASS epilogue can use
// beta = 1 and add it in fp32 before the single output rounding.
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

  using Small = cutlass::gemm::device::Gemm<
      Element, LayoutA, Element, LayoutB, Element, LayoutC, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<32, 64, 32>,
      cutlass::gemm::GemmShape<16, 8, 16>, Epilogue, Swizzle, 3>;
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
};

// fp32 SIMT configs (scalar loads / epilogue; the SIMT path requires
// kEpilogueElementsPerAccess == 1).
using GemmF32Large = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor, float, cutlass::layout::ColumnMajor, float,
    cutlass::layout::RowMajor, float, cutlass::arch::OpClassSimt, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 8>, cutlass::gemm::GemmShape<32, 64, 8>,
    cutlass::gemm::GemmShape<1, 1, 1>,
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2>;
using GemmF32Small = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor, float, cutlass::layout::ColumnMajor, float,
    cutlass::layout::RowMajor, float, cutlass::arch::OpClassSimt, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 64, 8>, cutlass::gemm::GemmShape<32, 32, 8>,
    cutlass::gemm::GemmShape<1, 1, 1>,
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2>;

// Split-K configs used for small M: the K dimension is partitioned across
// threadblocks to raise occupancy while still reading the weight matrix once.
template <typename Element>
using SplitKSmall = cutlass::gemm::device::GemmSplitKParallel<
    Element, cutlass::layout::RowMajor, Element, cutlass::layout::ColumnMajor, Element,
    cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<32, 32, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<Element, 8, float, float>,
    cutlass::epilogue::thread::Convert<float, 8, float, cutlass::FloatRoundStyle::round_to_nearest>,
    cutlass::reduction::thread::ReduceAdd<float, float, 8>,
    cutlass::gemm::threadblock::GemmSplitKHorizontalThreadblockSwizzle, 3>;
using SplitKF32Small = cutlass::gemm::device::GemmSplitKParallel<
    float, cutlass::layout::RowMajor, float, cutlass::layout::ColumnMajor, float,
    cutlass::layout::RowMajor, float, cutlass::arch::OpClassSimt, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 64, 8>, cutlass::gemm::GemmShape<32, 32, 8>,
    cutlass::gemm::GemmShape<1, 1, 1>,
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::epilogue::thread::Convert<float, 1, float, cutlass::FloatRoundStyle::round_to_nearest>,
    cutlass::reduction::thread::ReduceAdd<float, float, 1>,
    cutlass::gemm::threadblock::GemmSplitKHorizontalThreadblockSwizzle, 3>;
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
             typename Gemm::ElementC* d, int64_t M, int64_t N, int64_t K, float beta,
             cudaStream_t stream) {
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
    // Tiny-M decode path: dedicated vectorized GEMV-style kernel.
    constexpr int kTinyM = std::is_same_v<scalar_t, float> ? 8 : 4;
    bool done = false;
    if (K > 0 && M <= kTinyM) {
      done = TryLaunchTinyM<scalar_t>(x, w, bias, y, M, N, K, stream);
    }

    bool used_cutlass = false;
#if TINYOPS_HAS_CUTLASS
    const bool dims_fit_int = M <= INT_MAX && N <= INT_MAX && K <= INT_MAX;
    if (!done && K > 0 && dims_fit_int) {
      const float beta = bias != nullptr ? 1.0f : 0.0f;
      if constexpr (std::is_same_v<scalar_t, float>) {
        if (bias != nullptr) {
          LaunchFillBiasCuda<scalar_t>(y, bias, M * N, N, stream);
        }
        if (M <= 128) {
          const int64_t m_tiles = (M + 63) / 64;
          const int64_t base_blocks = m_tiles * ((N + 63) / 64);
          int split_k = static_cast<int>((256 + base_blocks - 1) / base_blocks);
          split_k = std::min(split_k, 8);
          split_k = std::min<int64_t>(split_k, std::max<int64_t>(1, K / 8));
          if (split_k >= 2) {
            used_cutlass = cutlass_impl::RunSplitKGemm<cutlass_impl::SplitKF32Small>(
                x, w, y, M, N, K, beta, split_k, stream);
          } else {
            used_cutlass = cutlass_impl::RunGemm<cutlass_impl::GemmF32Small>(
                x, w, y, M, N, K, beta, stream);
          }
        } else {
          // Large 128x128 tiles need enough CTAs to fill the GPU; for small
          // grids (e.g. patch_embed M=256, N=1152 -> 18 CTAs) fall back to the
          // 64x64 tile which exposes ~4x more parallelism.
          const int64_t large_blocks = ((M + 127) / 128) * ((N + 127) / 128);
          if (large_blocks * 2 < sm_count) {
            used_cutlass = cutlass_impl::RunGemm<cutlass_impl::GemmF32Small>(
                x, w, y, M, N, K, beta, stream);
          } else {
            used_cutlass =
                cutlass_impl::RunGemm<cutlass_impl::GemmF32Large>(x, w, y, M, N, K, beta, stream);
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
          if (bias != nullptr) {
            LaunchFillBiasCuda<scalar_t>(y, bias, M * N, N, stream);
          }
          if (M <= 64) {
            const int64_t base_blocks = (N + 63) / 64;
            int split_k = static_cast<int>((256 + base_blocks - 1) / base_blocks);
            split_k = std::min(split_k, 8);
            split_k = std::min<int64_t>(split_k, std::max<int64_t>(1, K / 32));
            if (split_k >= 2) {
              used_cutlass = cutlass_impl::RunSplitKGemm<cutlass_impl::SplitKSmall<Element>>(
                  a, b, d, M, N, K, beta, split_k, stream);
            } else {
              used_cutlass = cutlass_impl::RunGemm<
                  typename cutlass_impl::TensorOpGemm<Element>::Small>(a, b, d, M, N, K, beta,
                                                                     stream);
            }
          } else if (M <= 128) {
            used_cutlass = cutlass_impl::RunGemm<
                typename cutlass_impl::TensorOpGemm<Element>::Mid>(a, b, d, M, N, K, beta,
                                                                  stream);
          } else {
            // Large 128x128 tiles need enough CTAs to fill the GPU; for small
            // grids (e.g. patch_embed M=256, N=1152 -> 18 CTAs) fall back to
            // the 32x128 tile which exposes ~4x more parallelism.
            const int64_t large_blocks = ((M + 127) / 128) * ((N + 127) / 128);
            if (large_blocks * 2 < sm_count) {
              used_cutlass = cutlass_impl::RunGemm<
                  typename cutlass_impl::TensorOpGemm<Element>::Mid>(a, b, d, M, N, K, beta,
                                                                    stream);
            } else {
              used_cutlass = cutlass_impl::RunGemm<
                  typename cutlass_impl::TensorOpGemm<Element>::Large>(a, b, d, M, N, K, beta,
                                                                      stream);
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
