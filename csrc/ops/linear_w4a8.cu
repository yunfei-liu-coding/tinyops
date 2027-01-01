/*!
 * \file tinyops/ops/linear_w4a8.cu
 * \brief W4A8 AWQ linear: y = (x_q @ dequant(qweight, w_scales, w_qzeros)^T) * scales + bias.
 *
 * ``x_q`` is int8 (..., K) quantized per token (``x_scale`` (...,)) or per token
 * per group (``x_scale`` (..., K/G)); the AWQ int4 weight
 * ``(qweight, w_scales, w_qzeros)`` describes W (N, K) with
 *   W[n, k] = (q[k, n] - zp[k / G, n]) * w_scale[k / G, n]
 * and ``w_scales`` in float32.
 *
 * The int4 weight nibbles are unpacked to int8 ``q - zp`` (exact, values in
 * [-15, 15]) straight into shared memory and multiplied with ``x_q`` through
 * int8 Tensor Core ``mma.sync.m16n8k32`` (exact int32 accumulation) once per
 * k-tile. At every group boundary the int32 accumulator is flushed into fp32:
 *   facc += float(iacc) * (w_scale[g, n] * x_scale[m, g or token])
 * bias is added in fp32 and the result is rounded once to ``out_dtype``.
 *
 * Tiles: BN = 64, BK = 32, 4 warps; BM = 16 for decode (M <= 16) and BM = 64
 * for prefill. The Tensor Core path requires group_size % 32 == 0 (so every
 * k-tile lies inside one group); other group sizes use a naive scalar kernel.
 * Small output grids are split along the group dimension (split-K) to raise
 * occupancy.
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

// ---------------------------------------------------------------------------
// CUDA: W4A8 Tensor Core kernel
// ---------------------------------------------------------------------------
template <typename out_t, int BM>
__global__ void LinearW4A8Kernel(const int8_t* __restrict__ xq,
                                 const float* __restrict__ x_scale, int x_group,
                                 const int32_t* __restrict__ qweight,
                                 const float* __restrict__ w_scales,
                                 const int32_t* __restrict__ w_qzeros,
                                 const void* __restrict__ bias, int bias_code,
                                 out_t* __restrict__ y, float* __restrict__ partial,
                                 int64_t M, int64_t N, int64_t K, int64_t G, int64_t J,
                                 int64_t groups) {
  constexpr int kWarpsM = BM / 16;
  constexpr int kWarpsN = 4 / kWarpsM;
  constexpr int kNTiles = kBN / kWarpsN / 8;
  constexpr int kAWords = BM * (kBK / 4);
  constexpr int kAIter = kAWords / kThreads;            // 1 (BM=16) or 4 (BM=64)
  constexpr int kBIter = kBK / 8;                       // 4 words per 16-byte half-row

  __shared__ __align__(16) uint32_t sA[2][BM * kStrideWords];
  __shared__ __align__(16) uint32_t sB[2][kBN * kStrideWords];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  // blockIdx.x sweeps N, blockIdx.y sweeps M (concurrent blocks share x rows).
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBN;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;

  // Split-K over whole groups: blockIdx.z selects [g_begin, g_end).
  const int z = static_cast<int>(blockIdx.z);
  const int split = static_cast<int>(gridDim.z);
  const int64_t g_begin = groups * z / split;
  const int64_t g_end = groups * (z + 1) / split;

  // Per-thread B-tile ownership: output channel n = n0 + (tid & 63) and k
  // half kh = tid >> 6 (16 int8 values = 4 words of the 32-byte row).
  const int r_b = tid & (kBN - 1);
  const int kh = tid >> 6;
  const int64_t gn = n0 + r_b;
  const int64_t j = gn >> 3;
  const int shift = AwqNibbleShift(static_cast<int>(gn & 7));
  const bool b_valid = gn < N;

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

  const int row_a = warp_m * 16 + (lane & 15);
  const int col_a = (lane >> 4) * 4;
  const int row_b = warp_n * kNTiles * 8 + (lane & 7);
  const int col_b = (lane & 8) ? 4 : 0;

  // Per-lane output coordinates for the accumulator flush and epilogue.
  const int64_t row_base = m0 + warp_m * 16;
  const int64_t col_base = n0 + warp_n * kNTiles * 8;
  const int64_t r0 = row_base + group_id;
  const int64_t r1 = r0 + 8;

  // Software-pipelined k-tile loop: tile t+1 is prefetched into registers
  // (A activations + B packed weights) while tile t runs its mma, then stored
  // into the other shared-memory buffer before the single __syncthreads per
  // tile. ldmatrix.B is issued one n-tile ahead of its mma because the inline
  // asm is volatile and cannot be rescheduled by the compiler.
  const int64_t k_begin = g_begin * G;
  const int64_t k_end = g_end * G;
  const int64_t tiles = (k_end - k_begin) / kBK;

  uint32_t av[kAIter];
  int32_t qw[16];

  auto load_tile = [&](int64_t k0) {
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreads;
      const int ra = idx >> 3;
      const int cw = idx & 7;
      const int64_t gm = m0 + ra;
      av[it] = gm < M ? *reinterpret_cast<const uint32_t*>(xq + gm * K + k0 + cw * 4) : 0u;
    }
    if (b_valid) {
      const int32_t* p = qweight + (k0 + kh * 16) * J + j;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        qw[k] = p[k * J];
      }
    }
  };

  auto store_tile = [&](int64_t g, int buf) {
#pragma unroll
    for (int it = 0; it < kAIter; ++it) {
      const int idx = tid + it * kThreads;
      const int ra = idx >> 3;
      const int cw = idx & 7;
      sA[buf][ra * kStrideWords + cw] = av[it];
    }
    if (b_valid) {
      const int z0 = (w_qzeros[g * J + j] >> shift) & 0xF;
#pragma unroll
      for (int w = 0; w < kBIter; ++w) {
        const uint32_t v0 = static_cast<uint32_t>(((qw[4 * w + 0] >> shift) & 0xF) - z0) & 0xFFu;
        const uint32_t v1 = static_cast<uint32_t>(((qw[4 * w + 1] >> shift) & 0xF) - z0) & 0xFFu;
        const uint32_t v2 = static_cast<uint32_t>(((qw[4 * w + 2] >> shift) & 0xF) - z0) & 0xFFu;
        const uint32_t v3 = static_cast<uint32_t>(((qw[4 * w + 3] >> shift) & 0xF) - z0) & 0xFFu;
        sB[buf][r_b * kStrideWords + kh * kBIter + w] = v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
      }
    } else {
#pragma unroll
      for (int w = 0; w < kBIter; ++w) {
        sB[buf][r_b * kStrideWords + kh * kBIter + w] = 0u;
      }
    }
  };

  auto mma_tile = [&](int buf) {
    uint32_t a[4];
    LdMatrixX4(a, &sA[buf][row_a * kStrideWords + col_a]);
    uint32_t b[2][2];
    LdMatrixX2(b[0], &sB[buf][row_b * kStrideWords + col_b]);
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      if (nt + 1 < kNTiles) {
        LdMatrixX2(b[(nt + 1) & 1], &sB[buf][(row_b + (nt + 1) * 8) * kStrideWords + col_b]);
      }
      MmaInt8::Run(iacc[nt], a, b[nt & 1]);
    }
  };

  auto flush_group = [&](int64_t g) {
    float xs0;
    float xs1;
    if (x_group) {
      xs0 = r0 < M ? x_scale[r0 * groups + g] : 0.0f;
      xs1 = r1 < M ? x_scale[r1 * groups + g] : 0.0f;
    } else {
      xs0 = r0 < M ? x_scale[r0] : 0.0f;
      xs1 = r1 < M ? x_scale[r1] : 0.0f;
    }
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int64_t col = col_base + nt * 8 + tid_in_group * 2;
      float ws0 = 0.0f;
      float ws1 = 0.0f;
      if (col < N) {
        ws0 = w_scales[g * N + col];
        ws1 = w_scales[g * N + col + 1];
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
  };

  if (tiles > 0) {
    int cur = 0;
    int64_t k0 = k_begin;
    load_tile(k0);
    store_tile(k0 / G, 0);
    __syncthreads();
    for (int64_t t = 0; t + 1 < tiles; ++t) {
      const int nxt = cur ^ 1;
      const int64_t k_next = k_begin + (t + 1) * kBK;
      load_tile(k_next);
      mma_tile(cur);
      if ((k0 + kBK) % G == 0) {
        flush_group(k0 / G);
      }
      store_tile(k_next / G, nxt);
      __syncthreads();
      cur = nxt;
      k0 = k_next;
    }
    mma_tile(cur);
    flush_group(k0 / G);
  }

  // ---- Epilogue: add bias in fp32 and round once to out_t (or write fp32
  // partial sums when running split-K) ----
  if (partial != nullptr) {
    float* pbase = partial + static_cast<int64_t>(z) * M * N;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int64_t col = col_base + nt * 8 + tid_in_group * 2;
      if (col >= N) {
        continue;
      }
      if (r0 < M) {
        pbase[r0 * N + col] = facc[nt][0];
        pbase[r0 * N + col + 1] = facc[nt][1];
      }
      if (r1 < M) {
        pbase[r1 * N + col] = facc[nt][2];
        pbase[r1 * N + col + 1] = facc[nt][3];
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
        StoreOut2<out_t>(y + r0 * N + col, facc[nt][0] + b0, facc[nt][1] + b1);
      }
      if (r1 < M) {
        StoreOut2<out_t>(y + r1 * N + col, facc[nt][2] + b0, facc[nt][3] + b1);
      }
    }
  }
}

// Split-K reduction: sum the fp32 partial sums, add bias, round once to out_t.
template <typename out_t>
__global__ void LinearW4A8ReduceKernel(const float* __restrict__ partial, int split,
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
// CUDA: naive fallback for group sizes not aligned to BK = 32
// ---------------------------------------------------------------------------
template <typename out_t>
__global__ void LinearW4A8NaiveKernel(const int8_t* __restrict__ xq,
                                      const float* __restrict__ x_scale, int x_group,
                                      const int32_t* __restrict__ qweight,
                                      const float* __restrict__ w_scales,
                                      const int32_t* __restrict__ w_qzeros,
                                      const void* __restrict__ bias, int bias_code,
                                      out_t* __restrict__ y, int64_t M, int64_t N, int64_t K,
                                      int64_t G, int64_t J, int64_t groups) {
  const int64_t total = M * N;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t m = idx / N;
    const int64_t n = idx - m * N;
    const int64_t j = n >> 3;
    const int shift = AwqNibbleShift(static_cast<int>(n & 7));
    const int8_t* xr = xq + m * K;
    float acc = 0.0f;
    for (int64_t g = 0; g < groups; ++g) {
      const int z0 = (w_qzeros[g * J + j] >> shift) & 0xF;
      const int8_t* xg = xr + g * G;
      const int32_t* qg = qweight + g * G * J + j;
      int32_t iacc = 0;
      for (int64_t k = 0; k < G; ++k) {
        const int q = (qg[k * J] >> shift) & 0xF;
        iacc += static_cast<int32_t>(xg[k]) * (q - z0);
      }
      const float xs = x_group ? x_scale[m * groups + g] : x_scale[m];
      acc += static_cast<float>(iacc) * (w_scales[g * N + n] * xs);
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
template <typename out_t>
void LaunchW4A8TensorCore(const int8_t* xq, const float* x_scale, int x_group,
                          const int32_t* qweight, const float* w_scales,
                          const int32_t* w_qzeros, const void* bias, int bias_code, out_t* y,
                          int64_t M, int64_t N, int64_t K, int64_t G, int64_t J,
                          int64_t groups, cudaStream_t stream) {
  const int64_t blocks_n = CeilDiv(N, kBN);
  const int bm = (M <= 16) ? 16 : 64;
  const int64_t blocks_m = CeilDiv(M, bm);
  const int64_t blocks_mn = blocks_m * blocks_n;
  // Split-K over whole groups when the output grid is too small to fill the GPU.
  int split = 1;
  while (split < 8 && blocks_mn * split < 256 && split * 4 <= groups) {
    split *= 2;
  }
  if (split > 1) {
    auto partial = at::empty({split, M, N}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
    float* p_ptr = static_cast<float*>(partial.data_ptr());
    const dim3 grid(static_cast<unsigned int>(blocks_n), static_cast<unsigned int>(blocks_m),
                    static_cast<unsigned int>(split));
    if (bm == 16) {
      LinearW4A8Kernel<out_t, 16><<<grid, kThreads, 0, stream>>>(
          xq, x_scale, x_group, qweight, w_scales, w_qzeros, bias, bias_code, y, p_ptr, M, N, K,
          G, J, groups);
    } else {
      LinearW4A8Kernel<out_t, 64><<<grid, kThreads, 0, stream>>>(
          xq, x_scale, x_group, qweight, w_scales, w_qzeros, bias, bias_code, y, p_ptr, M, N, K,
          G, J, groups);
    }
    const int64_t total = M * N;
    LinearW4A8ReduceKernel<out_t><<<NumBlocks(total), kThreads, 0, stream>>>(
        p_ptr, split, total, bias, bias_code, y, N);
    return;
  }
  const dim3 grid(static_cast<unsigned int>(blocks_n), static_cast<unsigned int>(blocks_m));
  if (bm == 16) {
    LinearW4A8Kernel<out_t, 16><<<grid, kThreads, 0, stream>>>(
        xq, x_scale, x_group, qweight, w_scales, w_qzeros, bias, bias_code, y, nullptr, M, N, K, G,
        J, groups);
  } else {
    LinearW4A8Kernel<out_t, 64><<<grid, kThreads, 0, stream>>>(
        xq, x_scale, x_group, qweight, w_scales, w_qzeros, bias, bias_code, y, nullptr, M, N, K, G,
        J, groups);
  }
}

template <typename out_t>
void LaunchW4A8Cuda(const int8_t* xq, const float* x_scale, int x_group,
                    const int32_t* qweight, const float* w_scales, const int32_t* w_qzeros,
                    const void* bias, int bias_code, out_t* y, int64_t M, int64_t N, int64_t K,
                    int64_t G, int64_t J, int64_t groups, cudaStream_t stream) {
  if (G % kBK == 0) {
    LaunchW4A8TensorCore<out_t>(xq, x_scale, x_group, qweight, w_scales, w_qzeros, bias,
                               bias_code, y, M, N, K, G, J, groups, stream);
  } else {
    LinearW4A8NaiveKernel<out_t><<<NumBlocks(M * N), kThreads, 0, stream>>>(
        xq, x_scale, x_group, qweight, w_scales, w_qzeros, bias, bias_code, y, M, N, K, G, J,
        groups);
  }
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename out_t>
void LinearW4A8Cpu(const int8_t* xq, const float* x_scale, int x_group, const int32_t* qweight,
                   const float* w_scales, const int32_t* w_qzeros, const void* bias, int bias_code,
                   out_t* y, int64_t M, int64_t N, int64_t K, int64_t G, int64_t J,
                   int64_t groups) {
  for (int64_t m = 0; m < M; ++m) {
    const int8_t* xr = xq + m * K;
    for (int64_t n = 0; n < N; ++n) {
      const int64_t j = n >> 3;
      const int shift = AwqNibbleShift(static_cast<int>(n & 7));
      float acc = 0.0f;
      for (int64_t g = 0; g < groups; ++g) {
        const int z0 = (w_qzeros[g * J + j] >> shift) & 0xF;
        const int8_t* xg = xr + g * G;
        const int32_t* qg = qweight + g * G * J + j;
        int32_t iacc = 0;
        for (int64_t k = 0; k < G; ++k) {
          const int q = (qg[k * J] >> shift) & 0xF;
          iacc += static_cast<int32_t>(xg[k]) * (q - z0);
        }
        const float xs = x_group ? x_scale[m * groups + g] : x_scale[m];
        acc += static_cast<float>(iacc) * (w_scales[g * N + n] * xs);
      }
      if (bias != nullptr) {
        acc += HostLoadBiasValue(bias, n, bias_code);
      }
      y[m * N + n] = static_cast<out_t>(acc);
    }
  }
}

template <typename out_t>
void DispatchCudaOut(const int8_t* xq, const float* x_scale, int x_group,
                     const int32_t* qweight, const float* w_scales, const int32_t* w_qzeros,
                     const void* bias, int bias_code, void* y, at::ScalarType out_dtype,
                     int64_t M, int64_t N, int64_t K, int64_t G, int64_t J, int64_t groups,
                     cudaStream_t stream) {
  (void)out_dtype;
  LaunchW4A8Cuda<out_t>(xq, x_scale, x_group, qweight, w_scales, w_qzeros, bias, bias_code,
                        static_cast<out_t*>(y), M, N, K, G, J, groups, stream);
}

}  // namespace

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------
torch::Tensor LinearW4A8(const torch::Tensor& x_q, const torch::Tensor& x_scale,
                         const torch::Tensor& qweight, const torch::Tensor& w_scales,
                         const torch::Tensor& w_qzeros,
                         const std::optional<torch::Tensor>& bias,
                         const std::optional<at::ScalarType>& out_dtype) {
  TORCH_CHECK(x_q.is_cpu() || x_q.is_cuda(),
              "tinyops.linear_w4a8: expected a CPU or CUDA tensor, got device ", x_q.device());
  TORCH_CHECK(x_q.scalar_type() == at::kChar, "tinyops.linear_w4a8: x_q must be int8, got ",
              x_q.scalar_type());
  TORCH_CHECK(x_q.is_contiguous(), "tinyops.linear_w4a8: x_q must be contiguous");
  TORCH_CHECK(x_q.dim() >= 1, "tinyops.linear_w4a8: x_q must have at least 1 dimension, got ",
              x_q.sizes());
  TORCH_CHECK(qweight.scalar_type() == at::kInt,
              "tinyops.linear_w4a8: qweight must be int32, got ", qweight.scalar_type());
  TORCH_CHECK(qweight.is_contiguous(), "tinyops.linear_w4a8: qweight must be contiguous");
  TORCH_CHECK(qweight.dim() == 2, "tinyops.linear_w4a8: qweight must be 2-D (K, N/8), got ",
              qweight.sizes());
  TORCH_CHECK(qweight.device() == x_q.device() && x_scale.device() == x_q.device() &&
                  w_scales.device() == x_q.device() && w_qzeros.device() == x_q.device(),
              "tinyops.linear_w4a8: x_q, x_scale, qweight, w_scales and w_qzeros must be on the "
              "same device");
  TORCH_CHECK(x_scale.scalar_type() == at::kFloat && w_scales.scalar_type() == at::kFloat,
              "tinyops.linear_w4a8: x_scale and w_scales must be float32");
  TORCH_CHECK(x_scale.is_contiguous() && w_scales.is_contiguous() && w_qzeros.is_contiguous(),
              "tinyops.linear_w4a8: x_scale, w_scales and w_qzeros must be contiguous");
  TORCH_CHECK(w_scales.dim() == 2, "tinyops.linear_w4a8: w_scales must be 2-D (K/G, N), got ",
              w_scales.sizes());
  TORCH_CHECK(w_qzeros.scalar_type() == at::kInt,
              "tinyops.linear_w4a8: w_qzeros must be int32, got ", w_qzeros.scalar_type());
  TORCH_CHECK(w_qzeros.dim() == 2,
              "tinyops.linear_w4a8: w_qzeros must be 2-D (K/G, N/8), got ", w_qzeros.sizes());

  const int64_t K = qweight.size(0);
  const int64_t J = qweight.size(1);
  const int64_t N = J * 8;
  TORCH_CHECK(K > 0, "tinyops.linear_w4a8: K must be positive, got ", K);
  TORCH_CHECK(x_q.size(x_q.dim() - 1) == K, "tinyops.linear_w4a8: x_q last dim (",
              x_q.size(x_q.dim() - 1), ") must match qweight K (", K, ")");
  TORCH_CHECK(w_scales.size(1) == N, "tinyops.linear_w4a8: w_scales N dim (", w_scales.size(1),
              ") must equal qweight columns * 8 (", N, ")");
  TORCH_CHECK(w_qzeros.size(0) == w_scales.size(0) && w_qzeros.size(1) == J,
              "tinyops.linear_w4a8: w_qzeros must have shape (", w_scales.size(0), ", ", J,
              "), got ", w_qzeros.sizes());
  const int64_t groups = w_scales.size(0);
  TORCH_CHECK(groups > 0 && K % groups == 0, "tinyops.linear_w4a8: K (", K,
              ") must be divisible by the group count (", groups, ")");
  const int64_t G = K / groups;

  // x_scale: per-token (...,) or per-token-per-group (..., groups).
  std::vector<int64_t> lead_shape(x_q.sizes().begin(), x_q.sizes().end() - 1);
  int x_group = 0;
  if (x_scale.sizes().equals(lead_shape)) {
    x_group = 0;
  } else {
    std::vector<int64_t> group_shape = lead_shape;
    group_shape.push_back(groups);
    TORCH_CHECK(x_scale.sizes().equals(group_shape),
                "tinyops.linear_w4a8: x_scale must have shape ", lead_shape, " (per-token) or ",
                group_shape, " (per-token per-group), got ", x_scale.sizes());
    x_group = 1;
  }

  const at::ScalarType od = out_dtype.value_or(at::kFloat);
  TORCH_CHECK(od == at::kFloat || od == at::kHalf || od == at::kBFloat16,
              "tinyops.linear_w4a8: unsupported out_dtype ", od,
              " (expected float32, float16 or bfloat16)");
  int bias_code = 0;
  if (bias.has_value()) {
    const torch::Tensor& b = *bias;
    TORCH_CHECK(b.device() == x_q.device(),
                "tinyops.linear_w4a8: bias must be on the same device as x_q");
    TORCH_CHECK(b.dim() == 1 && b.size(0) == N, "tinyops.linear_w4a8: bias must be 1-D (", N,
                "), got ", b.sizes());
    TORCH_CHECK(b.is_contiguous(), "tinyops.linear_w4a8: bias must be contiguous");
    TORCH_CHECK(b.scalar_type() == at::kFloat || b.scalar_type() == at::kHalf ||
                    b.scalar_type() == at::kBFloat16,
                "tinyops.linear_w4a8: unsupported bias dtype ", b.scalar_type(),
                " (expected float32, float16 or bfloat16)");
    bias_code = b.scalar_type() == at::kFloat ? 0 : (b.scalar_type() == at::kHalf ? 1 : 2);
  }
  const void* bias_ptr = bias.has_value() ? bias->data_ptr() : nullptr;

  std::vector<int64_t> out_shape = lead_shape;
  out_shape.push_back(N);
  torch::Tensor out = torch::empty(out_shape, x_q.options().dtype(od));
  const int64_t M = x_q.numel() / K;
  if (M == 0 || N == 0) {
    return out;
  }

  if (x_q.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x_q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (od == at::kFloat) {
      DispatchCudaOut<float>(x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), x_group,
                             qweight.data_ptr<int32_t>(), w_scales.data_ptr<float>(),
                             w_qzeros.data_ptr<int32_t>(), bias_ptr, bias_code, out.data_ptr(),
                             od, M, N, K, G, J, groups, stream);
    } else if (od == at::kHalf) {
      DispatchCudaOut<at::Half>(x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), x_group,
                                qweight.data_ptr<int32_t>(), w_scales.data_ptr<float>(),
                                w_qzeros.data_ptr<int32_t>(), bias_ptr, bias_code, out.data_ptr(),
                                od, M, N, K, G, J, groups, stream);
    } else {
      DispatchCudaOut<at::BFloat16>(x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), x_group,
                                    qweight.data_ptr<int32_t>(), w_scales.data_ptr<float>(),
                                    w_qzeros.data_ptr<int32_t>(), bias_ptr, bias_code,
                                    out.data_ptr(), od, M, N, K, G, J, groups, stream);
    }
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }

  if (od == at::kFloat) {
    LinearW4A8Cpu<float>(x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), x_group,
                         qweight.data_ptr<int32_t>(), w_scales.data_ptr<float>(),
                         w_qzeros.data_ptr<int32_t>(), bias_ptr, bias_code, out.data_ptr<float>(),
                         M, N, K, G, J, groups);
  } else if (od == at::kHalf) {
    LinearW4A8Cpu<at::Half>(x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), x_group,
                            qweight.data_ptr<int32_t>(), w_scales.data_ptr<float>(),
                            w_qzeros.data_ptr<int32_t>(), bias_ptr, bias_code,
                            out.data_ptr<at::Half>(), M, N, K, G, J, groups);
  } else {
    LinearW4A8Cpu<at::BFloat16>(x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), x_group,
                                qweight.data_ptr<int32_t>(), w_scales.data_ptr<float>(),
                                w_qzeros.data_ptr<int32_t>(), bias_ptr, bias_code,
                                out.data_ptr<at::BFloat16>(), M, N, K, G, J, groups);
  }
  return out;
}

}  // namespace tinyops
