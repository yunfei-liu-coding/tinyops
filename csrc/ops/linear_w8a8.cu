/*!
 * \file tinyops/ops/linear_w8a8.cu
 * \brief W8A8 int8 linear: y = (x_q @ w_q^T) dequantized with per-token x_scale
 *        and per-channel w_scale, plus optional bias.
 *
 * x_q is int8 (..., K), w_q is int8 (N, K). The dot products accumulate exactly
 * in int32, and the int32 accumulator is converted to fp32 once, scaled by
 * x_scale[m] * w_scale[n] (+ bias) and rounded once to the requested output
 * dtype:
 *  - small M (decode): a dp4a GEMV-style kernel streams the weights once with
 *    no workspace and no extra epilogue launch;
 *  - larger M: int8 Tensor Core GEMM through CUTLASS 2.x whose epilogue is a
 *    custom visitor that fuses the dequant + bias into the GEMM store (no int32
 *    workspace tensor, single kernel launch);
 *  - odd shapes / unaligned tensors: naive int32 kernel.
 */
#include <algorithm>
#include <climits>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include <ATen/Dispatch.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "tinyops/awq.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"

#if defined(__has_include)
#if __has_include(<cutlass/cutlass.h>)
#include <cutlass/cutlass.h>
#include <cutlass/device_kernel.h>
#include <cutlass/epilogue/threadblock/epilogue_with_visitor.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/matrix_coord.h>
#define TINYOPS_HAS_CUTLASS 1
#endif
#endif
#ifndef TINYOPS_HAS_CUTLASS
#define TINYOPS_HAS_CUTLASS 0
#endif

namespace tinyops {
namespace {

constexpr int kGemvMaxM = 1;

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
// Output vector helper (4 contiguous elements)
// ---------------------------------------------------------------------------
template <typename out_t>
__device__ __forceinline__ void StoreOut4(out_t* p, const float v[4]) {
  if constexpr (std::is_same_v<out_t, float>) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
  } else if constexpr (std::is_same_v<out_t, at::Half>) {
    const __half2 h0 = __floats2half2_rn(v[0], v[1]);
    const __half2 h1 = __floats2half2_rn(v[2], v[3]);
    uint2 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&h0);
    raw.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(p) = raw;
  } else {
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 h1 = __floats2bfloat162_rn(v[2], v[3]);
    uint2 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&h0);
    raw.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(p) = raw;
  }
}

// ---------------------------------------------------------------------------
// CUDA: decode GEMV (dp4a, one warp per 2 output channels)
// ---------------------------------------------------------------------------
template <typename out_t, int kMaxM>
__global__ void LinearW8A8GemvKernel(const int8_t* __restrict__ xq,
                                     const float* __restrict__ xs,
                                     const int8_t* __restrict__ wq,
                                     const float* __restrict__ ws,
                                     const void* __restrict__ bias, int bias_code,
                                     out_t* __restrict__ y, int64_t M, int64_t N, int64_t K) {
  constexpr int kWarps = 8;
  constexpr int kChannelsPerWarp = 2;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t n0 =
      (static_cast<int64_t>(blockIdx.x) * kWarps + warp) * kChannelsPerWarp;
  if (n0 >= N) {
    return;
  }
  const int64_t n1 = n0 + 1;
  const bool has1 = n1 < N;
  const int8_t* w0 = wq + n0 * K;
  const int8_t* w1 = has1 ? wq + n1 * K : w0;

  int32_t acc0[kMaxM];
  int32_t acc1[kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    acc0[m] = 0;
    acc1[m] = 0;
  }

  const int64_t nvec = K >> 4;
  // Issue several 16-byte weight/activation loads before consuming them so each
  // lane keeps enough requests in flight to cover HBM latency.
  constexpr int kUnroll = (kMaxM == 1) ? 4 : 2;
  for (int64_t i = lane; i < nvec; i += 32 * kUnroll) {
    uint4 w0v[kUnroll];
    uint4 w1v[kUnroll];
    uint4 xv[kUnroll][kMaxM];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const int64_t idx = i + static_cast<int64_t>(u) * 32;
      if (idx < nvec) {
        const int64_t k = idx << 4;
        w0v[u] = *reinterpret_cast<const uint4*>(w0 + k);
        w1v[u] = *reinterpret_cast<const uint4*>(w1 + k);
#pragma unroll
        for (int m = 0; m < kMaxM; ++m) {
          if (m < M) {
            xv[u][m] = *reinterpret_cast<const uint4*>(xq + static_cast<int64_t>(m) * K + k);
          }
        }
      }
    }
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const int64_t idx = i + static_cast<int64_t>(u) * 32;
      if (idx < nvec) {
        const uint4 wv0 = w0v[u];
        const uint4 wv1 = w1v[u];
#pragma unroll
        for (int m = 0; m < kMaxM; ++m) {
          if (m < M) {
            const uint4 xval = xv[u][m];
            acc0[m] = __dp4a(static_cast<int32_t>(xval.x), static_cast<int32_t>(wv0.x), acc0[m]);
            acc0[m] = __dp4a(static_cast<int32_t>(xval.y), static_cast<int32_t>(wv0.y), acc0[m]);
            acc0[m] = __dp4a(static_cast<int32_t>(xval.z), static_cast<int32_t>(wv0.z), acc0[m]);
            acc0[m] = __dp4a(static_cast<int32_t>(xval.w), static_cast<int32_t>(wv0.w), acc0[m]);
            if (has1) {
              acc1[m] = __dp4a(static_cast<int32_t>(xval.x), static_cast<int32_t>(wv1.x), acc1[m]);
              acc1[m] = __dp4a(static_cast<int32_t>(xval.y), static_cast<int32_t>(wv1.y), acc1[m]);
              acc1[m] = __dp4a(static_cast<int32_t>(xval.z), static_cast<int32_t>(wv1.z), acc1[m]);
              acc1[m] = __dp4a(static_cast<int32_t>(xval.w), static_cast<int32_t>(wv1.w), acc1[m]);
            }
          }
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (m < M) {
      int32_t s0 = acc0[m];
      int32_t s1 = acc1[m];
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        s0 += __shfl_down_sync(0xffffffffu, s0, offset);
        s1 += __shfl_down_sync(0xffffffffu, s1, offset);
      }
      if (lane == 0) {
        const float xscale = xs[m];
        float v0 = static_cast<float>(s0) * (xscale * ws[n0]);
        if (bias != nullptr) {
          v0 += LoadBias1(bias, n0, bias_code);
        }
        y[static_cast<int64_t>(m) * N + n0] = static_cast<out_t>(v0);
        if (has1) {
          float v1 = static_cast<float>(s1) * (xscale * ws[n1]);
          if (bias != nullptr) {
            v1 += LoadBias1(bias, n1, bias_code);
          }
          y[static_cast<int64_t>(m) * N + n1] = static_cast<out_t>(v1);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: small-M int8 Tensor Core kernel (M <= 128, BM x 32 tile, 4 warps,
// BK = 64 bytes, cp.async 16B ring of kStages stages, mma.m16n8k32 s32).
// Requires K % 16 == 0, N even and 16B aligned x_q / w_q.
// ---------------------------------------------------------------------------
template <typename out_t, int BM, int BN>
__global__ void LinearW8A8SmallMTCKernel(const int8_t* __restrict__ xq,
                                         const float* __restrict__ xs,
                                         const int8_t* __restrict__ wq,
                                         const float* __restrict__ ws,
                                         const void* __restrict__ bias, int bias_code,
                                         out_t* __restrict__ y, int64_t M, int64_t N, int64_t K) {
  constexpr int kBN = BN;
  constexpr int kBK = (BM <= 32) ? 128 : 64;  // bytes per k-tile
  constexpr int kThreads = 128;
  constexpr int kWarps = 4;
  constexpr int kWarpsM = (BM == 16) ? 1 : (BM == 32 ? 2 : 4);
  constexpr int kWarpsN = kWarps / kWarpsM;
  constexpr int kMTiles = (BM == 128) ? 2 : 1;
  constexpr int kNTiles = kBN / kWarpsN / 8;
  constexpr int kStride = kBK / 4 + 4;        // 16B-padded, bank-conflict-free
  constexpr int kKSteps = kBK / 32;           // mma k-steps (32 int8 each)
  constexpr int kChunks = kBK / 16;           // uint4 chunks per row
  constexpr int kStages = (BM == 128) ? 3 : (BM == 32 ? 3 : 4);
  constexpr int kAChunks = BM * kChunks;
  constexpr int kBChunks = kBN * kChunks;
  constexpr int kAllChunks = kAChunks + kBChunks;
  constexpr int kChunkIters = (kAllChunks + kThreads - 1) / kThreads;
  __shared__ __align__(16) uint32_t sA[kStages][BM * kStride];
  __shared__ __align__(16) uint32_t sB[kStages][kBN * kStride];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBN;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;

  int32_t acc[kMTiles][kNTiles][4];
#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[mt][nt][i] = 0;
      }
    }
  }

  const int row_a = warp_m * kMTiles * 16 + (lane & 15);
  const int col_a = (lane >> 4) * 4;
  const int row_b = warp_n * kNTiles * 8 + (lane & 7);
  const int col_b = (lane & 8) ? 4 : 0;

  auto issue_tile = [&](int64_t k0, int stage) {
    uint32_t* sa = &sA[stage][0];
    uint32_t* sb = &sB[stage][0];
#pragma unroll
    for (int it = 0; it < kChunkIters; ++it) {
      const int idx = tid + it * kThreads;
      if (idx < kAllChunks) {
        if (idx < kAChunks) {
          const int r = idx / kChunks;
          const int c = idx % kChunks;
          const int64_t gm = m0 + r;
          const int64_t gk = k0 + c * 16;
          CpAsync16(&sa[r * kStride + c * 4], xq + gm * K + gk, gm < M && gk < K);
        } else {
          const int bi = idx - kAChunks;
          const int r = bi / kChunks;
          const int c = bi % kChunks;
          const int64_t gn = n0 + r;
          const int64_t gk = k0 + c * 16;
          CpAsync16(&sb[r * kStride + c * 4], wq + gn * K + gk, gn < N && gk < K);
        }
      }
    }
  };
  auto mma_tile = [&](int stage) {
    const uint32_t* sa = &sA[stage][0];
    const uint32_t* sb = &sB[stage][0];
#pragma unroll
    for (int ks = 0; ks < kKSteps; ++ks) {
      uint32_t a[kMTiles][4];
#pragma unroll
      for (int mt = 0; mt < kMTiles; ++mt) {
        LdMatrixX4(a[mt], &sa[(row_a + mt * 16) * kStride + ks * 8 + col_a]);
      }
      // Prefetch B one n-tile ahead to hide ldmatrix latency (volatile asm).
      uint32_t b[2][2];
      LdMatrixX2(b[0], &sb[row_b * kStride + ks * 8 + col_b]);
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        if (nt + 1 < kNTiles) {
          LdMatrixX2(b[(nt + 1) & 1],
                     &sb[(row_b + (nt + 1) * 8) * kStride + ks * 8 + col_b]);
        }
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
          MmaInt8::Run(acc[mt][nt], a[mt], b[nt & 1]);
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
    mma_tile(stage);
    if (t + kStages - 1 < k_tiles) {
      issue_tile((t + kStages - 1) * kBK, static_cast<int>((t + kStages - 1) % kStages));
      CpAsyncCommit();
    }
  }

  // ---- Epilogue: dequantize with per-token x_scale and per-channel w_scale,
  // add bias in fp32, round once to out_t ----
  const int64_t row_base = m0 + warp_m * kMTiles * 16;
  const int64_t col_base = n0 + warp_n * kNTiles * 8;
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
    const float ws0 = ws[col];
    const float ws1 = ws[col + 1];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      const int64_t r0 = row_base + mt * 16 + group_id;
      const int64_t r1 = r0 + 8;
      if (r0 < M) {
        const float xscale = xs[r0];
        StoreOut2<out_t>(y + r0 * N + col,
                         static_cast<float>(acc[mt][nt][0]) * (xscale * ws0) + b0,
                         static_cast<float>(acc[mt][nt][1]) * (xscale * ws1) + b1);
      }
      if (r1 < M) {
        const float xscale = xs[r1];
        StoreOut2<out_t>(y + r1 * N + col,
                         static_cast<float>(acc[mt][nt][2]) * (xscale * ws0) + b0,
                         static_cast<float>(acc[mt][nt][3]) * (xscale * ws1) + b1);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: naive int32-accumulating fallback (odd shapes / no CUTLASS)
// ---------------------------------------------------------------------------
template <typename out_t>
__global__ void LinearW8A8NaiveKernel(const int8_t* __restrict__ xq,
                                      const float* __restrict__ xs,
                                      const int8_t* __restrict__ wq,
                                      const float* __restrict__ ws,
                                      const void* __restrict__ bias, int bias_code,
                                      out_t* __restrict__ y, int64_t M, int64_t N, int64_t K) {
  const int64_t total = M * N;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t m = idx / N;
    const int64_t n = idx - m * N;
    const int8_t* xr = xq + m * K;
    const int8_t* wr = wq + n * K;
    int32_t acc = 0;
    for (int64_t k = 0; k < K; ++k) {
      acc += static_cast<int32_t>(xr[k]) * static_cast<int32_t>(wr[k]);
    }
    float val = static_cast<float>(acc) * (xs[m] * ws[n]);
    if (bias != nullptr) {
      val += LoadBias1(bias, n, bias_code);
    }
    y[idx] = static_cast<out_t>(val);
  }
}

// ---------------------------------------------------------------------------
// CUTLASS int8 Tensor Core GEMM with fused dequant + bias epilogue
// ---------------------------------------------------------------------------
#if TINYOPS_HAS_CUTLASS
namespace cutlass_impl {

using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;

// Placeholder thread op: the real epilogue math lives in W8A8EpilogueVisitor.
// ElementOutput = float fixes the epilogue thread map to 4 elements per access.
struct W8A8DummyOutputOp {
  using ElementOutput = float;
  static int const kCount = 4;
  struct Params {};
};

struct W8A8EpilogueArgs {
  cutlass::TensorRef<float, cutlass::layout::RowMajor> ref_D;
  const float* x_scale;
  const float* w_scale;
  const void* bias;
  int bias_code;
  int M;
  int N;
};

// Epilogue visitor: reads int32 accumulators from the shared-memory epilogue
// stage, converts to fp32 once, applies x_scale[row] * w_scale[col] + bias[col]
// and stores the requested output dtype directly.
template <typename OutputTileIterator_, typename AccumulatorTile_, typename ElementOutput_>
class W8A8EpilogueVisitor {
 public:
  using OutputTileIterator = OutputTileIterator_;
  using AccumulatorTile = AccumulatorTile_;
  using ElementOutput = ElementOutput_;
  using ThreadMap = typename OutputTileIterator::ThreadMap;
  static int const kIterations = OutputTileIterator::kIterations;
  static int const kElementsPerAccess = OutputTileIterator::kElementsPerAccess;
  using AccumulatorFragment = cutlass::Array<int32_t, kElementsPerAccess>;
  using Arguments = W8A8EpilogueArgs;

  struct Params {
    typename OutputTileIterator::Params params_D;
    ElementOutput* ptr_D;
    const float* x_scale;
    const float* w_scale;
    const void* bias;
    int bias_code;
    int M;
    int N;

    Params()
        : ptr_D(nullptr),
          x_scale(nullptr),
          w_scale(nullptr),
          bias(nullptr),
          bias_code(0),
          M(0),
          N(0) {}
    explicit Params(Arguments const& args)
        : params_D(args.ref_D.layout()),
          ptr_D(reinterpret_cast<ElementOutput*>(args.ref_D.data())),
          x_scale(args.x_scale),
          w_scale(args.w_scale),
          bias(args.bias),
          bias_code(args.bias_code),
          M(args.M),
          N(args.N) {}
  };

  struct SharedStorage {};

  CUTLASS_DEVICE
  W8A8EpilogueVisitor(Params const& params, SharedStorage&, cutlass::MatrixCoord const& problem_size,
                      int thread_idx, int /*warp_idx*/, int /*lane_idx*/,
                      cutlass::MatrixCoord const& threadblock_offset = cutlass::MatrixCoord(0, 0))
      : params_(params),
        extent_(problem_size),
        iterator_D_(params.params_D, nullptr, problem_size, thread_idx, threadblock_offset) {}

  CUTLASS_DEVICE void set_k_partition(int, int) {}
  CUTLASS_DEVICE void begin_epilogue() {}
  CUTLASS_DEVICE void begin_step(int) {}
  CUTLASS_DEVICE void begin_row(int) {}

  CUTLASS_DEVICE void visit(int /*iter_idx*/, int /*row_idx*/, int /*column_idx*/, int frag_idx,
                            AccumulatorFragment const& accum) {
    static_assert(kElementsPerAccess == 4, "expected 4-element epilogue accesses");
    const cutlass::MatrixCoord offset =
        iterator_D_.thread_start() + ThreadMap::iteration_offset(frag_idx);
    const int row = offset.row();
    const int col = offset.column();
    if (row >= extent_.row() || col >= extent_.column()) {
      return;
    }
    const float xscale = params_.x_scale[row];
    const float4 wsv = *reinterpret_cast<const float4*>(params_.w_scale + col);
    const float ws[4] = {wsv.x, wsv.y, wsv.z, wsv.w};
    float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (params_.bias != nullptr) {
      LoadBias2(params_.bias, col, params_.bias_code, &b[0], &b[1]);
      LoadBias2(params_.bias, col + 2, params_.bias_code, &b[2], &b[3]);
    }
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      v[e] = static_cast<float>(accum[e]) * (xscale * ws[e]) + b[e];
    }
    StoreOut4<ElementOutput>(params_.ptr_D + static_cast<int64_t>(row) * params_.N + col, v);
  }

  CUTLASS_DEVICE void end_row(int) {}
  CUTLASS_DEVICE void end_step(int) { ++iterator_D_; }
  CUTLASS_DEVICE void end_epilogue() {}

 private:
  Params params_;
  cutlass::MatrixCoord extent_;
  OutputTileIterator iterator_D_;
};

template <typename Mma_, typename Epilogue_, typename ThreadblockSwizzle_>
struct GemmWithW8A8Visitor {
  using Mma = Mma_;
  using Epilogue = Epilogue_;
  using EpilogueVisitor = typename Epilogue::Visitor;
  using ThreadblockSwizzle = ThreadblockSwizzle_;
  using ElementA = typename Mma::IteratorA::Element;
  using LayoutA = typename Mma::IteratorA::Layout;
  using ElementB = typename Mma::IteratorB::Element;
  using LayoutB = typename Mma::IteratorB::Layout;
  using ThreadblockShape = typename Mma::Shape;
  using WarpCount = typename Mma::WarpCount;
  static int const kThreadCount = 32 * WarpCount::kCount;

  struct Arguments {
    cutlass::gemm::GemmCoord problem_size;
    cutlass::TensorRef<ElementA const, LayoutA> ref_A;
    cutlass::TensorRef<ElementB const, LayoutB> ref_B;
    typename EpilogueVisitor::Arguments epilogue_visitor;

    Arguments() {}
    Arguments(cutlass::gemm::GemmCoord problem_size_,
              cutlass::TensorRef<ElementA const, LayoutA> ref_A_,
              cutlass::TensorRef<ElementB const, LayoutB> ref_B_,
              typename EpilogueVisitor::Arguments epilogue_visitor_)
        : problem_size(problem_size_),
          ref_A(ref_A_),
          ref_B(ref_B_),
          epilogue_visitor(epilogue_visitor_) {}
  };

  struct Params {
    cutlass::gemm::GemmCoord problem_size;
    cutlass::gemm::GemmCoord grid_tiled_shape;
    int swizzle_log_tile;
    typename Mma::IteratorA::Params params_A;
    typename Mma::IteratorB::Params params_B;
    ElementA* ptr_A;
    ElementB* ptr_B;
    typename EpilogueVisitor::Params epilogue_visitor;

    Params() : swizzle_log_tile(0), ptr_A(nullptr), ptr_B(nullptr) {}
    Params(Arguments const& args)
        : problem_size(args.problem_size),
          swizzle_log_tile(0),
          params_A(args.ref_A.layout()),
          params_B(args.ref_B.layout()),
          ptr_A(const_cast<ElementA*>(args.ref_A.data())),
          ptr_B(const_cast<ElementB*>(args.ref_B.data())),
          epilogue_visitor(args.epilogue_visitor) {
      ThreadblockSwizzle swizzle;
      grid_tiled_shape = swizzle.get_tiled_shape(
          args.problem_size, {ThreadblockShape::kM, ThreadblockShape::kN, ThreadblockShape::kK},
          1);
      swizzle_log_tile = swizzle.get_log_tile(grid_tiled_shape);
    }
  };

  union SharedStorage {
    typename Mma::SharedStorage main_loop;
    struct {
      typename Epilogue::SharedStorage epilogue;
      typename EpilogueVisitor::SharedStorage visitor;
    } epilogue;
  };

  CUTLASS_DEVICE
  void operator()(Params const& params, SharedStorage& shared_storage) {
    ThreadblockSwizzle threadblock_swizzle;
    cutlass::gemm::GemmCoord threadblock_tile_offset =
        threadblock_swizzle.get_tile_offset(params.swizzle_log_tile);
    if (params.grid_tiled_shape.m() <= threadblock_tile_offset.m() ||
        params.grid_tiled_shape.n() <= threadblock_tile_offset.n()) {
      return;
    }
    const int k_size = params.problem_size.k();
    cutlass::MatrixCoord tb_offset_A{threadblock_tile_offset.m() * Mma::Shape::kM, 0};
    cutlass::MatrixCoord tb_offset_B{0, threadblock_tile_offset.n() * Mma::Shape::kN};

    const int thread_idx = threadIdx.x;
    typename Mma::IteratorA iterator_A(params.params_A, params.ptr_A,
                                       {params.problem_size.m(), k_size}, thread_idx,
                                       tb_offset_A);
    typename Mma::IteratorB iterator_B(params.params_B, params.ptr_B,
                                       {k_size, params.problem_size.n()}, thread_idx,
                                       tb_offset_B);

    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int lane_idx = threadIdx.x % 32;

    Mma mma(shared_storage.main_loop, thread_idx, warp_idx, lane_idx);
    typename Mma::FragmentC accumulators;
    accumulators.clear();
    const int gemm_k_iterations = (k_size + Mma::Shape::kK - 1) / Mma::Shape::kK;
    mma(gemm_k_iterations, accumulators, iterator_A, iterator_B, accumulators);

    const cutlass::MatrixCoord threadblock_offset(threadblock_tile_offset.m() * Mma::Shape::kM,
                                                  threadblock_tile_offset.n() * Mma::Shape::kN);
    EpilogueVisitor epilogue_visitor(params.epilogue_visitor, shared_storage.epilogue.visitor,
                                     params.problem_size.mn(), thread_idx, warp_idx, lane_idx,
                                     threadblock_offset);
    Epilogue epilogue(shared_storage.epilogue.epilogue, thread_idx, warp_idx, lane_idx);
    epilogue(epilogue_visitor, accumulators);
  }
};

template <typename ThreadblockShape, typename WarpShape>
struct W8A8GemmTypes {
  using DefaultKernel = typename cutlass::gemm::kernel::DefaultGemm<
      int8_t, cutlass::layout::RowMajor, 16, int8_t, cutlass::layout::ColumnMajor, 16, float,
      cutlass::layout::RowMajor, int32_t, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, cutlass::gemm::GemmShape<16, 8, 32>, W8A8DummyOutputOp, Swizzle,
      3, false, cutlass::arch::OpMultiplyAddSaturate>::GemmKernel;
  using Mma = typename DefaultKernel::Mma;
  using ExistingEpilogue = typename DefaultKernel::Epilogue;
  using OutputTileIterator = typename ExistingEpilogue::OutputTileIterator;
  using AccumulatorTile = typename ExistingEpilogue::AccumulatorFragmentIterator::AccumulatorTile;
};

template <typename Kernel>
bool ConfigureSmemSize(int smem_size) {
  if (smem_size < (48 << 10)) {
    return true;
  }
  static int configured = 0;
  if (configured == 0) {
    cudaError_t err = cudaFuncSetAttribute(cutlass::Kernel<Kernel>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
    if (err != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    configured = smem_size;
  }
  return true;
}

template <typename Config, typename out_t>
bool RunW8A8Gemm(const int8_t* xq, const float* xs, const int8_t* wq, const float* ws,
                 const void* bias, int bias_code, out_t* y, int64_t M, int64_t N, int64_t K,
                 cudaStream_t stream) {
  using Visitor = W8A8EpilogueVisitor<typename Config::OutputTileIterator,
                                      typename Config::AccumulatorTile, out_t>;
  using Epilogue =
      typename cutlass::epilogue::threadblock::EpilogueWithVisitorFromExistingEpilogue<
          Visitor, typename Config::ExistingEpilogue>::Epilogue;
  using Kernel = GemmWithW8A8Visitor<typename Config::Mma, Epilogue, Swizzle>;
  using LayoutA = typename Kernel::LayoutA;
  using LayoutB = typename Kernel::LayoutB;
  using VisitorArgs = typename Visitor::Arguments;
  using KernelArgs = typename Kernel::Arguments;

  cutlass::TensorRef<float, cutlass::layout::RowMajor> dummy_D(
      reinterpret_cast<float*>(y), cutlass::layout::RowMajor(static_cast<int>(N)));
  VisitorArgs vargs(dummy_D, xs, ws, bias, bias_code, static_cast<int>(M), static_cast<int>(N));
  KernelArgs args(
      cutlass::gemm::GemmCoord(static_cast<int>(M), static_cast<int>(N), static_cast<int>(K)),
      cutlass::TensorRef<int8_t const, LayoutA>(xq, LayoutA(static_cast<int>(K))),
      cutlass::TensorRef<int8_t const, LayoutB>(wq, LayoutB(static_cast<int>(K))), vargs);
  typename Kernel::Params params(args);

  const dim3 grid = Swizzle::get_grid_shape(params.grid_tiled_shape);
  const dim3 block(Kernel::kThreadCount, 1, 1);
  const int smem_size = static_cast<int>(sizeof(typename Kernel::SharedStorage));
  if (!ConfigureSmemSize<Kernel>(smem_size)) {
    return false;
  }
  cutlass::Kernel<Kernel><<<grid, block, smem_size, stream>>>(params);
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace cutlass_impl
#endif  // TINYOPS_HAS_CUTLASS

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename out_t>
void LinearW8A8Cpu(const int8_t* xq, const float* xs, const int8_t* wq, const float* ws,
                   const void* bias, int bias_code, out_t* y, int64_t M, int64_t N, int64_t K) {
  for (int64_t m = 0; m < M; ++m) {
    const int8_t* xr = xq + m * K;
    const float xscale = xs[m];
    for (int64_t n = 0; n < N; ++n) {
      const int8_t* wr = wq + n * K;
      int32_t acc = 0;
      for (int64_t k = 0; k < K; ++k) {
        acc += static_cast<int32_t>(xr[k]) * static_cast<int32_t>(wr[k]);
      }
      float val = static_cast<float>(acc) * (xscale * ws[n]);
      if (bias != nullptr) {
        val += HostLoadBiasValue(bias, n, bias_code);
      }
      y[m * N + n] = static_cast<out_t>(val);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA launchers
// ---------------------------------------------------------------------------
template <typename out_t>
void LaunchFallbackCuda(const int8_t* xq, const float* xs, const int8_t* wq, const float* ws,
                        const void* bias, int bias_code, out_t* y, int64_t M, int64_t N,
                        int64_t K, cudaStream_t stream) {
  const unsigned int blocks = NumBlocks(M * N);
  LinearW8A8NaiveKernel<out_t><<<blocks, kThreadsPerBlock, 0, stream>>>(
      xq, xs, wq, ws, bias, bias_code, y, M, N, K);
}

template <typename out_t>
bool TryLaunchGemvCuda(const int8_t* xq, const float* xs, const int8_t* wq, const float* ws,
                       const void* bias, int bias_code, out_t* y, int64_t M, int64_t N,
                       int64_t K, cudaStream_t stream) {
  if (M <= 0 || M > kGemvMaxM || K % 16 != 0 || !IsAligned16(xq) || !IsAligned16(wq)) {
    return false;
  }
  const unsigned int blocks = static_cast<unsigned int>(CeilDiv(N, 16));
  LinearW8A8GemvKernel<out_t, 1><<<blocks, kThreadsPerBlock, 0, stream>>>(
      xq, xs, wq, ws, bias, bias_code, y, M, N, K);
  return true;
}

template <typename out_t>
bool TryLaunchSmallMTCuda(const int8_t* xq, const float* xs, const int8_t* wq, const float* ws,
                          const void* bias, int bias_code, out_t* y, int64_t M, int64_t N,
                          int64_t K, cudaStream_t stream) {
  if (M <= 1 || M > 32 || K % 16 != 0 || (N & 1) != 0 || !IsAligned16(xq) || !IsAligned16(wq)) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>(CeilDiv(N, 64)), 1u);
  if (M <= 16) {
    LinearW8A8SmallMTCKernel<out_t, 16, 64><<<grid, 128, 0, stream>>>(
        xq, xs, wq, ws, bias, bias_code, y, M, N, K);
  } else {
    LinearW8A8SmallMTCKernel<out_t, 32, 64><<<grid, 128, 0, stream>>>(
        xq, xs, wq, ws, bias, bias_code, y, M, N, K);
  }
  return true;
}

int CachedSmCount() {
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
  return sm_count;
}

template <typename out_t>
bool TryLaunchCutlassCuda(const int8_t* xq, const float* xs, const int8_t* wq, const float* ws,
                          const void* bias, int bias_code, out_t* y, int64_t M, int64_t N,
                          int64_t K, cudaStream_t stream) {
#if TINYOPS_HAS_CUTLASS
  using Large = cutlass_impl::W8A8GemmTypes<cutlass::gemm::GemmShape<128, 128, 64>,
                                            cutlass::gemm::GemmShape<64, 64, 64>>;
  using Small = cutlass_impl::W8A8GemmTypes<cutlass::gemm::GemmShape<64, 128, 64>,
                                            cutlass::gemm::GemmShape<32, 64, 64>>;
  const int64_t large_blocks = ((M + 127) / 128) * ((N + 127) / 128);
  const bool use_small = M <= 128 || large_blocks * 2 < CachedSmCount();
  return use_small
             ? cutlass_impl::RunW8A8Gemm<Small, out_t>(xq, xs, wq, ws, bias, bias_code, y, M, N,
                                                       K, stream)
             : cutlass_impl::RunW8A8Gemm<Large, out_t>(xq, xs, wq, ws, bias, bias_code, y, M, N,
                                                       K, stream);
#else
  (void)xq;
  (void)xs;
  (void)wq;
  (void)ws;
  (void)bias;
  (void)bias_code;
  (void)y;
  (void)M;
  (void)N;
  (void)K;
  (void)stream;
  return false;
#endif
}

template <typename out_t>
void LaunchLinearW8A8Cuda(const int8_t* xq, const float* xs, const int8_t* wq, const float* ws,
                          const void* bias, int bias_code, out_t* y, int64_t M, int64_t N,
                          int64_t K, cudaStream_t stream) {
  if (K == 0) {
    LaunchFallbackCuda<out_t>(xq, xs, wq, ws, bias, bias_code, y, M, N, K, stream);
    return;
  }
  if (TryLaunchGemvCuda<out_t>(xq, xs, wq, ws, bias, bias_code, y, M, N, K, stream)) {
    return;
  }
  if (TryLaunchSmallMTCuda<out_t>(xq, xs, wq, ws, bias, bias_code, y, M, N, K, stream)) {
    return;
  }
#if TINYOPS_HAS_CUTLASS
  const bool dims_fit_int = M <= INT_MAX && N <= INT_MAX && K <= INT_MAX;
  const bool aligned = K % 16 == 0 && N % 16 == 0 && IsAligned16(xq) && IsAligned16(wq);
  if (dims_fit_int && aligned &&
      TryLaunchCutlassCuda<out_t>(xq, xs, wq, ws, bias, bias_code, y, M, N, K, stream)) {
    return;
  }
#endif
  LaunchFallbackCuda<out_t>(xq, xs, wq, ws, bias, bias_code, y, M, N, K, stream);
}

}  // namespace

torch::Tensor LinearW8A8(const torch::Tensor& x_q, const torch::Tensor& x_scale,
                         const torch::Tensor& w_q, const torch::Tensor& w_scale,
                         const std::optional<torch::Tensor>& bias_opt,
                         const std::optional<at::ScalarType>& out_dtype,
                         const std::optional<torch::Tensor>& out_opt) {
  TORCH_CHECK(x_q.is_cpu() || x_q.is_cuda(),
              "tinyops.linear_w8a8: expected a CPU or CUDA tensor, got device ", x_q.device());
  TORCH_CHECK(x_q.scalar_type() == at::kChar, "tinyops.linear_w8a8: x_q must be int8, got ",
              x_q.scalar_type());
  TORCH_CHECK(x_q.is_contiguous(), "tinyops.linear_w8a8: x_q must be contiguous");
  TORCH_CHECK(x_q.dim() >= 1, "tinyops.linear_w8a8: x_q must have at least 1 dimension, got ",
              x_q.sizes());
  TORCH_CHECK(w_q.scalar_type() == at::kChar, "tinyops.linear_w8a8: w_q must be int8, got ",
              w_q.scalar_type());
  TORCH_CHECK(w_q.is_contiguous(), "tinyops.linear_w8a8: w_q must be contiguous");
  TORCH_CHECK(w_q.dim() == 2, "tinyops.linear_w8a8: w_q must be 2-D (N, K), got ", w_q.sizes());
  TORCH_CHECK(w_q.device() == x_q.device(),
              "tinyops.linear_w8a8: w_q must be on the same device as x_q");
  TORCH_CHECK(x_scale.device() == x_q.device() && w_scale.device() == x_q.device(),
              "tinyops.linear_w8a8: scales must be on the same device as x_q");
  TORCH_CHECK(x_scale.scalar_type() == at::kFloat && w_scale.scalar_type() == at::kFloat,
              "tinyops.linear_w8a8: scales must be float32");
  TORCH_CHECK(x_scale.is_contiguous() && w_scale.is_contiguous(),
              "tinyops.linear_w8a8: scales must be contiguous");

  const int64_t N = w_q.size(0);
  const int64_t K = w_q.size(1);
  TORCH_CHECK(x_q.size(-1) == K, "tinyops.linear_w8a8: x_q K dim ", x_q.size(-1),
              " must match w_q K dim ", K);
  std::vector<int64_t> row_shape(x_q.sizes().begin(), x_q.sizes().end() - 1);
  TORCH_CHECK(x_scale.sizes().equals(row_shape),
              "tinyops.linear_w8a8: x_scale must have shape ", row_shape, ", got ",
              x_scale.sizes());
  TORCH_CHECK(w_scale.dim() == 1 && w_scale.size(0) == N,
              "tinyops.linear_w8a8: w_scale must have shape (", N, ",), got ", w_scale.sizes());

  const at::ScalarType out_st = out_dtype.value_or(
      out_opt.has_value() ? out_opt->scalar_type() : at::kFloat);
  TORCH_CHECK(out_st == at::kFloat || out_st == at::kHalf || out_st == at::kBFloat16,
              "tinyops.linear_w8a8: out_dtype must be float32, float16 or bfloat16, got ", out_st);

  const void* bias_ptr = nullptr;
  int bias_code = 0;
  if (bias_opt.has_value()) {
    const torch::Tensor& bias = *bias_opt;
    TORCH_CHECK(bias.dim() == 1 && bias.size(0) == N,
                "tinyops.linear_w8a8: bias must have shape (", N, ",), got ", bias.sizes());
    TORCH_CHECK(bias.device() == x_q.device(),
                "tinyops.linear_w8a8: bias must be on the same device as x_q");
    TORCH_CHECK(bias.is_contiguous(), "tinyops.linear_w8a8: bias must be contiguous");
    TORCH_CHECK(bias.scalar_type() == at::kFloat || bias.scalar_type() == at::kHalf ||
                    bias.scalar_type() == at::kBFloat16,
                "tinyops.linear_w8a8: bias dtype must be float32, float16 or bfloat16, got ",
                bias.scalar_type());
    bias_ptr = bias.data_ptr();
    bias_code = bias.scalar_type() == at::kFloat ? 0
                : (bias.scalar_type() == at::kHalf ? 1 : 2);
  }

  std::vector<int64_t> out_shape(x_q.sizes().begin(), x_q.sizes().end() - 1);
  out_shape.push_back(N);
  torch::Tensor y;
  if (out_opt.has_value()) {
    y = *out_opt;
    TORCH_CHECK(y.is_cpu() || y.is_cuda(),
                "tinyops.linear_w8a8: out must be a CPU or CUDA tensor, got device ", y.device());
    TORCH_CHECK(y.device() == x_q.device(),
                "tinyops.linear_w8a8: out must be on the same device as x_q");
    TORCH_CHECK(y.scalar_type() == out_st,
                "tinyops.linear_w8a8: out dtype must match out_dtype, got ", y.scalar_type(),
                " vs ", out_st);
    TORCH_CHECK(y.is_contiguous(), "tinyops.linear_w8a8: out must be contiguous");
    TORCH_CHECK(y.sizes().equals(out_shape),
                "tinyops.linear_w8a8: out must have shape ", out_shape, ", got ", y.sizes());
  } else {
    y = torch::empty(out_shape, x_q.options().dtype(out_st));
  }
  const int64_t M = x_scale.numel();
  if (M == 0 || N == 0) {
    return y;
  }
  if (K == 0) {
    // Empty dot product: output is bias (or zero); avoids 0 * scale on
    // uninitialized scale buffers.
    if (bias_opt.has_value()) {
      y.copy_((*bias_opt).to(y.scalar_type()));
    } else {
      y.zero_();
    }
    return y;
  }

  if (x_q.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x_q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_st, "linear_w8a8_cuda", [&] {
      if constexpr (!std::is_same_v<scalar_t, double>) {
        LaunchLinearW8A8Cuda<scalar_t>(
            x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(),
            w_scale.data_ptr<float>(), bias_ptr, bias_code, y.data_ptr<scalar_t>(), M, N, K,
            stream);
      }
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_st, "linear_w8a8_cpu", [&] {
    if constexpr (!std::is_same_v<scalar_t, double>) {
      LinearW8A8Cpu<scalar_t>(x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(),
                              w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(), bias_ptr,
                              bias_code, y.data_ptr<scalar_t>(), M, N, K);
    }
  });
  return y;
}

}  // namespace tinyops
