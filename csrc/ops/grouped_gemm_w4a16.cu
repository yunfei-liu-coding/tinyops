/*!
 * \file tinyops/ops/grouped_gemm_w4a16.cu
 * \brief Grouped AWQ W4A16 expert GEMM over block-aligned rows.
 *
 * Block b (rows [b * block_m, (b + 1) * block_m)) uses expert e = expert_ids[b]:
 *   W_e[n, k] = round_to_x_dtype((q[e, k, n] - zp[e, k/G, n]) * scale[e, k/G, n])
 *   y[r, n]   = sum_k x[r, k] * W_e[n, k] + bias[e, n]
 *
 * float16 / bfloat16 activations with block_m in {16, 32, 64} use the Tensor
 * Core kernel (mma.sync.m16n8k16, fp32 accumulation, dequantized weights stored
 * in shared memory in conflict-free padded layout); float32 activations and
 * other block sizes use a naive scalar kernel. Blocks with expert id < 0 or
 * >= E, blocks starting at or after num_rows and rows at/after num_rows are
 * zero-filled (without bias).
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
constexpr int kStrideWords = 20;

__host__ __device__ __forceinline__ int64_t ReadIndex(const void* ptr, int64_t i, bool is64) {
  return is64 ? reinterpret_cast<const int64_t*>(ptr)[i]
              : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

template <typename T, typename out_t, int BM>
__global__ void GroupedGemmW4A16Kernel(const T* __restrict__ x,
                                       const int32_t* __restrict__ qweight,
                                       const T* __restrict__ scales,
                                       const int32_t* __restrict__ qzeros,
                                       const void* __restrict__ bias, int bias_code,
                                       const void* __restrict__ expert_ids, bool ids64,
                                       const void* __restrict__ num_rows_ptr, bool nr64,
                                       out_t* __restrict__ y, int64_t M, int64_t N, int64_t K,
                                       int64_t G, int64_t J, int64_t groups, int64_t E) {
  constexpr int kWarpsM = BM / 16;
  constexpr int kWarpsN = 4 / kWarpsM;
  constexpr int kNTiles = kBN / kWarpsN / 8;
  constexpr int kAWords = BM * (kBK / 2);
  constexpr int kAIter = kAWords / kThreads;
  constexpr int kBIter = (kBN * (kBK / 2)) / kThreads;

  __shared__ __align__(16) uint32_t sA[BM * kStrideWords];
  __shared__ __align__(16) uint32_t sB[kBN * kStrideWords];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  const int64_t block = static_cast<int64_t>(blockIdx.y);
  const int64_t m0 = block * BM;
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBN;
  const int64_t nr = (num_rows_ptr != nullptr) ? ReadIndex(num_rows_ptr, 0, nr64) : M;
  const int64_t limit = nr < M ? nr : M;
  const int64_t e = ReadIndex(expert_ids, block, ids64);

  if (e < 0 || e >= E || m0 >= limit) {
    if (m0 < M) {
      const int64_t rows = (M - m0 < BM) ? (M - m0) : BM;
      const int64_t total = rows * N;
      for (int64_t idx = tid; idx < total; idx += kThreads) {
        const int64_t r = m0 + idx / N;
        const int64_t c = idx % N;
        y[r * N + c] = static_cast<out_t>(0);
      }
    }
    return;
  }

  const int32_t* qweight_e = qweight + e * K * J;
  const T* scales_e = scales + e * groups * N;
  const int32_t* qzeros_e = qzeros + e * groups * J;
  const int G_i = static_cast<int>(G);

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

  auto mma_tile = [&]() {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      LdMatrixX4(a, &sA[row_a * kStrideWords + ks * 8 + col_a]);
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        uint32_t b[2];
        LdMatrixX2(b, &sB[(row_b + nt * 8) * kStrideWords + ks * 8 + col_b]);
        MmaF16<T>::Run(acc[nt], a, b);
      }
    }
  };

  if ((G % kBK == 0) && ((K & 1) == 0)) {
    // Fast path: every k-tile is full and lies inside one group.
    for (int64_t k0 = 0; k0 < K; k0 += kBK) {
      const int64_t g0 = k0 / G;
#pragma unroll
      for (int it = 0; it < kAIter; ++it) {
        const int idx = tid + it * kThreads;
        const int ra = idx >> 4;
        const int cw = idx & 15;
        const int64_t gm = m0 + ra;
        sA[ra * kStrideWords + cw] =
            gm < limit ? *reinterpret_cast<const uint32_t*>(x + gm * K + k0 + cw * 2) : 0u;
      }
      if (b_valid) {
        const float s = static_cast<float>(scales_e[g0 * N + gn]);
        const int z0 = (qzeros_e[g0 * J + j] >> shift) & 0xF;
        const int32_t* p = qweight_e + k0 * J + j + static_cast<int64_t>(2 * k2_base) * J;
#pragma unroll
        for (int it = 0; it < kBIter; ++it) {
          const int q0 = (p[0] >> shift) & 0xF;
          const int q1 = (p[J] >> shift) & 0xF;
          const float v0 = static_cast<float>(q0 - z0) * s;
          const float v1 = static_cast<float>(q1 - z0) * s;
          sB[r_b * kStrideWords + k2_base + 2 * it] =
              PackPairBits<T>(static_cast<T>(v0), static_cast<T>(v1));
          p += 4 * J;
        }
      } else {
#pragma unroll
        for (int it = 0; it < kBIter; ++it) {
          sB[r_b * kStrideWords + k2_base + 2 * it] = 0u;
        }
      }
      __syncthreads();
      mma_tile();
      __syncthreads();
    }
  } else {
    // General path: partial k tiles and group boundaries inside a tile.
    int64_t g_tile = 0;
    int64_t group_end = G;
    for (int64_t k0 = 0; k0 < K; k0 += kBK) {
      while (k0 >= group_end) {
        ++g_tile;
        group_end += G;
      }
      const bool full_tile = k0 + kBK <= K;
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
          val = gm < limit ? *reinterpret_cast<const uint32_t*>(x + gm * K + gk) : 0u;
        } else if (gm < limit && gk < K) {
          val = LoadPairU16<T>(x + gm * K + gk, K - gk);
        }
        sA[ra * kStrideWords + cw] = val;
      }
      if (b_valid && single_group) {
        const int g0 = static_cast<int>(g_tile);
        const float s = static_cast<float>(scales_e[g0 * N + gn]);
        const int z0 = (qzeros_e[g0 * J + j] >> shift) & 0xF;
        const int32_t* p = qweight_e + k0 * J + j + static_cast<int64_t>(2 * k2_base) * J;
#pragma unroll
        for (int it = 0; it < kBIter; ++it) {
          const int q0 = (p[0] >> shift) & 0xF;
          const int q1 = (p[J] >> shift) & 0xF;
          const float v0 = static_cast<float>(q0 - z0) * s;
          const float v1 = static_cast<float>(q1 - z0) * s;
          sB[r_b * kStrideWords + k2_base + 2 * it] =
              PackPairBits<T>(static_cast<T>(v0), static_cast<T>(v1));
          p += 4 * J;
        }
      } else if (!b_valid) {
#pragma unroll
        for (int it = 0; it < kBIter; ++it) {
          sB[r_b * kStrideWords + k2_base + 2 * it] = 0u;
        }
      } else {
#pragma unroll
        for (int it = 0; it < kBIter; ++it) {
          const int k2 = k2_base + 2 * it;
          const int64_t gk0 = k0 + k2 * 2;
          uint32_t word = 0;
          if (gk0 < K) {
            const int g0 = static_cast<int>(gk0) / G_i;
            const int q0 = (qweight_e[gk0 * J + j] >> shift) & 0xF;
            const int z0 = (qzeros_e[g0 * J + j] >> shift) & 0xF;
            const float v0 = static_cast<float>(q0 - z0) * static_cast<float>(scales_e[g0 * N + gn]);
            float v1 = 0.0f;
            if (gk0 + 1 < K) {
              const int g1 = static_cast<int>(gk0 + 1) / G_i;
              const int q1 = (qweight_e[(gk0 + 1) * J + j] >> shift) & 0xF;
              const int z1 = (qzeros_e[g1 * J + j] >> shift) & 0xF;
              v1 = static_cast<float>(q1 - z1) * static_cast<float>(scales_e[g1 * N + gn]);
            }
            word = PackPairBits<T>(static_cast<T>(v0), static_cast<T>(v1));
          }
          sB[r_b * kStrideWords + k2] = word;
        }
      }
      __syncthreads();
      mma_tile();
      __syncthreads();
    }
  }

  // ---- Epilogue: rows >= limit are zeroed (without bias) ----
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
      LoadBias2(bias, e * N + col, bias_code, &b0, &b1);
    }
    if (r0 < M) {
      if (r0 < limit) {
        StoreOut2<out_t>(y + r0 * N + col, acc[nt][0] + b0, acc[nt][1] + b1);
      } else {
        StoreOut2<out_t>(y + r0 * N + col, 0.0f, 0.0f);
      }
    }
    if (r1 < M) {
      if (r1 < limit) {
        StoreOut2<out_t>(y + r1 * N + col, acc[nt][2] + b0, acc[nt][3] + b1);
      } else {
        StoreOut2<out_t>(y + r1 * N + col, 0.0f, 0.0f);
      }
    }
  }
}

template <typename T, typename out_t>
__global__ void GroupedGemmW4A16NaiveKernel(
    const T* __restrict__ x, const int32_t* __restrict__ qweight,
    const T* __restrict__ scales, const int32_t* __restrict__ qzeros,
    const void* __restrict__ bias, int bias_code, const void* __restrict__ expert_ids, bool ids64,
    const void* __restrict__ num_rows_ptr, bool nr64, out_t* __restrict__ y, int64_t M, int64_t N,
    int64_t K, int64_t G, int64_t J, int64_t groups, int64_t E, int64_t block_m) {
  const int64_t total = M * N;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t nr = (num_rows_ptr != nullptr) ? ReadIndex(num_rows_ptr, 0, nr64) : M;
  const int64_t limit = nr < M ? nr : M;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t m = idx / N;
    const int64_t n = idx - m * N;
    const int64_t block = m / block_m;
    const int64_t e = ReadIndex(expert_ids, block, ids64);
    if (e < 0 || e >= E || m >= limit) {
      y[idx] = static_cast<out_t>(0);
      continue;
    }
    const int64_t j = n >> 3;
    const int shift = AwqNibbleShift(static_cast<int>(n & 7));
    const int32_t* qweight_e = qweight + e * K * J;
    const T* scales_e = scales + e * groups * N;
    const int32_t* qzeros_e = qzeros + e * groups * J;
    const T* xr = x + m * K;
    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
      const int64_t g = k / G;
      const int q = (qweight_e[k * J + j] >> shift) & 0xF;
      const int z = (qzeros_e[g * J + j] >> shift) & 0xF;
      const float s = static_cast<float>(scales_e[g * N + n]);
      const T w = static_cast<T>(static_cast<float>(q - z) * s);
      acc += static_cast<float>(xr[k]) * static_cast<float>(w);
    }
    if (bias != nullptr) {
      acc += LoadBias1(bias, e * N + n, bias_code);
    }
    y[idx] = static_cast<out_t>(acc);
  }
}

template <typename T, typename out_t>
void GroupedGemmW4A16Cpu(const T* x, const int32_t* qweight, const T* scales,
                         const int32_t* qzeros, const void* bias, int bias_code,
                         const void* expert_ids, bool ids64, int64_t cpu_num_rows, out_t* y,
                         int64_t M, int64_t N, int64_t K, int64_t G, int64_t J, int64_t groups,
                         int64_t E, int64_t block_m) {
  const int64_t limit = cpu_num_rows < M ? cpu_num_rows : M;
  const int64_t num_blocks = CeilDiv(M, block_m);
  for (int64_t block = 0; block < num_blocks; ++block) {
    const int64_t e = ReadIndex(expert_ids, block, ids64);
    const int64_t r_begin = block * block_m;
    const int64_t r_end = std::min(M, r_begin + block_m);
    for (int64_t r = r_begin; r < r_end; ++r) {
      if (e < 0 || e >= E || r >= limit) {
        std::fill(y + r * N, y + (r + 1) * N, static_cast<out_t>(0));
        continue;
      }
      const int32_t* qweight_e = qweight + e * K * J;
      const T* scales_e = scales + e * groups * N;
      const int32_t* qzeros_e = qzeros + e * groups * J;
      const T* xr = x + r * K;
      for (int64_t n = 0; n < N; ++n) {
        const int64_t j = n >> 3;
        const int shift = AwqNibbleShift(static_cast<int>(n & 7));
        double acc = 0.0;
        for (int64_t k = 0; k < K; ++k) {
          const int64_t g = k / G;
          const int q = (qweight_e[k * J + j] >> shift) & 0xF;
          const int z = (qzeros_e[g * J + j] >> shift) & 0xF;
          const float s = static_cast<float>(scales_e[g * N + n]);
          const T w = static_cast<T>(static_cast<float>(q - z) * s);
          acc += static_cast<double>(static_cast<float>(xr[k])) *
                 static_cast<double>(static_cast<float>(w));
        }
        if (bias != nullptr) {
          acc += static_cast<double>(HostLoadBiasValue(bias, e * N + n, bias_code));
        }
        y[r * N + n] = static_cast<out_t>(static_cast<float>(acc));
      }
    }
  }
}

template <typename T, typename out_t>
void LaunchGroupedGemmW4A16Cuda(const T* x, const int32_t* qweight, const T* scales,
                                const int32_t* qzeros, const void* bias, int bias_code,
                                const void* expert_ids, bool ids64, const void* num_rows_ptr,
                                bool nr64, out_t* y, int64_t M, int64_t N, int64_t K, int64_t G,
                                int64_t J, int64_t groups, int64_t E, int64_t block_m,
                                cudaStream_t stream) {
  const int64_t num_blocks = CeilDiv(M, block_m);
  if constexpr (std::is_same_v<T, at::Half> || std::is_same_v<T, at::BFloat16>) {
    if ((block_m == 16 || block_m == 32 || block_m == 64) && num_blocks <= 65535 &&
        IsAligned16(x)) {
      const dim3 grid(static_cast<unsigned int>(CeilDiv(N, kBN)),
                      static_cast<unsigned int>(num_blocks));
      if (block_m == 16) {
        GroupedGemmW4A16Kernel<T, out_t, 16><<<grid, kThreads, 0, stream>>>(
            x, qweight, scales, qzeros, bias, bias_code, expert_ids, ids64, num_rows_ptr, nr64, y,
            M, N, K, G, J, groups, E);
      } else if (block_m == 32) {
        GroupedGemmW4A16Kernel<T, out_t, 32><<<grid, kThreads, 0, stream>>>(
            x, qweight, scales, qzeros, bias, bias_code, expert_ids, ids64, num_rows_ptr, nr64, y,
            M, N, K, G, J, groups, E);
      } else {
        GroupedGemmW4A16Kernel<T, out_t, 64><<<grid, kThreads, 0, stream>>>(
            x, qweight, scales, qzeros, bias, bias_code, expert_ids, ids64, num_rows_ptr, nr64, y,
            M, N, K, G, J, groups, E);
      }
      return;
    }
  }
  GroupedGemmW4A16NaiveKernel<T, out_t><<<NumBlocks(M * N), kThreadsPerBlock, 0, stream>>>(
      x, qweight, scales, qzeros, bias, bias_code, expert_ids, ids64, num_rows_ptr, nr64, y, M, N,
      K, G, J, groups, E, block_m);
}

}  // namespace

torch::Tensor GroupedGemmW4A16(const torch::Tensor& x, const torch::Tensor& qweight,
                               const torch::Tensor& scales, const torch::Tensor& qzeros,
                               const torch::Tensor& expert_ids, int64_t block_m,
                               const std::optional<torch::Tensor>& bias,
                               const std::optional<torch::Tensor>& num_rows,
                               const std::optional<at::ScalarType>& out_dtype) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.grouped_gemm_w4a16: expected a CPU or CUDA tensor, got device ",
              x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.grouped_gemm_w4a16: x must be float32, float16 or bfloat16, got ",
              x.scalar_type());
  TORCH_CHECK(x.is_contiguous(), "tinyops.grouped_gemm_w4a16: x must be contiguous");
  TORCH_CHECK(x.dim() == 2, "tinyops.grouped_gemm_w4a16: x must be 2-D (M, K), got ",
              x.sizes());
  TORCH_CHECK(qweight.scalar_type() == at::kInt,
              "tinyops.grouped_gemm_w4a16: qweight must be int32, got ", qweight.scalar_type());
  TORCH_CHECK(qweight.is_contiguous(), "tinyops.grouped_gemm_w4a16: qweight must be contiguous");
  TORCH_CHECK(qweight.dim() == 3,
              "tinyops.grouped_gemm_w4a16: qweight must be 3-D (E, K, N/8), got ",
              qweight.sizes());
  TORCH_CHECK(qzeros.scalar_type() == at::kInt,
              "tinyops.grouped_gemm_w4a16: qzeros must be int32, got ", qzeros.scalar_type());
  TORCH_CHECK(qzeros.is_contiguous(), "tinyops.grouped_gemm_w4a16: qzeros must be contiguous");
  TORCH_CHECK(qzeros.dim() == 3,
              "tinyops.grouped_gemm_w4a16: qzeros must be 3-D (E, K/G, N/8), got ",
              qzeros.sizes());
  TORCH_CHECK(qweight.device() == x.device() && scales.device() == x.device() &&
                  qzeros.device() == x.device(),
              "tinyops.grouped_gemm_w4a16: x, qweight, scales and qzeros must be on the same device");
  TORCH_CHECK(scales.scalar_type() == x.scalar_type(),
              "tinyops.grouped_gemm_w4a16: scales dtype must match x dtype");
  TORCH_CHECK(scales.is_contiguous(), "tinyops.grouped_gemm_w4a16: scales must be contiguous");
  TORCH_CHECK(scales.dim() == 3,
              "tinyops.grouped_gemm_w4a16: scales must be 3-D (E, K/G, N), got ", scales.sizes());

  const int64_t M = x.size(0);
  const int64_t E = qweight.size(0);
  const int64_t K = qweight.size(1);
  const int64_t J = qweight.size(2);
  const int64_t N = J * 8;
  TORCH_CHECK(E >= 1, "tinyops.grouped_gemm_w4a16: qweight must have at least one expert");
  TORCH_CHECK(K > 0, "tinyops.grouped_gemm_w4a16: K must be positive, got ", K);
  TORCH_CHECK(x.size(1) == K, "tinyops.grouped_gemm_w4a16: x K (", x.size(1),
              ") does not match qweight K (", K, ")");
  TORCH_CHECK(scales.size(0) == E && scales.size(2) == N,
              "tinyops.grouped_gemm_w4a16: scales must have shape (", E, ", K/G, ", N, "), got ",
              scales.sizes());
  const int64_t groups = scales.size(1);
  TORCH_CHECK(groups > 0 && K % groups == 0, "tinyops.grouped_gemm_w4a16: K (", K,
              ") must be divisible by the group count (", groups, ")");
  TORCH_CHECK(qzeros.size(0) == E && qzeros.size(1) == groups && qzeros.size(2) == J,
              "tinyops.grouped_gemm_w4a16: qzeros must have shape (", E, ", ", groups, ", ", J,
              "), got ", qzeros.sizes());
  const int64_t G = K / groups;

  TORCH_CHECK(block_m >= 1, "tinyops.grouped_gemm_w4a16: block_m must be >= 1, got ", block_m);
  const int64_t num_blocks = CeilDiv(M, block_m);
  TORCH_CHECK(expert_ids.is_contiguous(),
              "tinyops.grouped_gemm_w4a16: expert_ids must be contiguous");
  TORCH_CHECK(expert_ids.dim() == 1, "tinyops.grouped_gemm_w4a16: expert_ids must be 1-D");
  TORCH_CHECK(expert_ids.device() == x.device(),
              "tinyops.grouped_gemm_w4a16: expert_ids must be on the same device as x");
  TORCH_CHECK(expert_ids.scalar_type() == at::kInt || expert_ids.scalar_type() == at::kLong,
              "tinyops.grouped_gemm_w4a16: expert_ids must be int32 or int64, got ",
              expert_ids.scalar_type());
  TORCH_CHECK(expert_ids.numel() == num_blocks,
              "tinyops.grouped_gemm_w4a16: expert_ids length (", expert_ids.numel(),
              ") must equal ceil(M / block_m) = ", num_blocks);

  const at::ScalarType od = out_dtype.value_or(at::kFloat);
  TORCH_CHECK(od == at::kFloat || od == at::kHalf || od == at::kBFloat16,
              "tinyops.grouped_gemm_w4a16: unsupported out_dtype ", od,
              " (expected float32, float16 or bfloat16)");

  const void* bias_ptr = nullptr;
  int bias_code = 0;
  if (bias.has_value()) {
    const torch::Tensor& b = *bias;
    TORCH_CHECK(b.is_contiguous(), "tinyops.grouped_gemm_w4a16: bias must be contiguous");
    TORCH_CHECK(b.dim() == 2, "tinyops.grouped_gemm_w4a16: bias must be 2-D (E, N), got ",
                b.sizes());
    TORCH_CHECK(b.device() == x.device(),
                "tinyops.grouped_gemm_w4a16: bias must be on the same device as x");
    TORCH_CHECK(b.size(0) == E && b.size(1) == N,
                "tinyops.grouped_gemm_w4a16: bias shape ", b.sizes(), " does not match (E, N) = (",
                E, ", ", N, ")");
    TORCH_CHECK(b.scalar_type() == at::kFloat || b.scalar_type() == at::kHalf ||
                    b.scalar_type() == at::kBFloat16,
                "tinyops.grouped_gemm_w4a16: unsupported bias dtype ", b.scalar_type(),
                " (expected float32, float16 or bfloat16)");
    bias_ptr = b.data_ptr();
    bias_code = b.scalar_type() == at::kFloat ? 0 : (b.scalar_type() == at::kHalf ? 1 : 2);
  }

  int64_t cpu_num_rows = M;
  const void* nr_ptr = nullptr;
  bool nr64 = false;
  if (num_rows.has_value()) {
    const torch::Tensor& nr = *num_rows;
    TORCH_CHECK(nr.is_contiguous(), "tinyops.grouped_gemm_w4a16: num_rows must be contiguous");
    TORCH_CHECK(nr.numel() == 1, "tinyops.grouped_gemm_w4a16: num_rows must hold exactly one value");
    TORCH_CHECK(nr.device() == x.device(),
                "tinyops.grouped_gemm_w4a16: num_rows must be on the same device as x");
    TORCH_CHECK(nr.scalar_type() == at::kInt || nr.scalar_type() == at::kLong,
                "tinyops.grouped_gemm_w4a16: num_rows must be int32 or int64, got ",
                nr.scalar_type());
    if (!x.is_cuda()) {
      cpu_num_rows = nr.scalar_type() == at::kLong
                         ? *nr.data_ptr<int64_t>()
                         : static_cast<int64_t>(*nr.data_ptr<int32_t>());
    } else {
      nr_ptr = nr.data_ptr();
      nr64 = nr.scalar_type() == at::kLong;
    }
  }

  torch::Tensor y = torch::empty({M, N}, x.options().dtype(od));
  if (M == 0 || N == 0) {
    return y;
  }
  const bool ids64 = expert_ids.scalar_type() == at::kLong;

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "grouped_gemm_w4a16_x_cuda", [&] {
          using T = scalar_t;
          AT_DISPATCH_FLOATING_TYPES_AND2(
              at::kHalf, at::kBFloat16, od, "grouped_gemm_w4a16_out_cuda", [&] {
                using out_t = scalar_t;
                if constexpr (!std::is_same_v<T, double> && !std::is_same_v<out_t, double>) {
                  LaunchGroupedGemmW4A16Cuda<T, out_t>(
                      x.data_ptr<T>(), qweight.data_ptr<int32_t>(), scales.data_ptr<T>(),
                      qzeros.data_ptr<int32_t>(), bias_ptr, bias_code, expert_ids.data_ptr(),
                      ids64, nr_ptr, nr64, y.data_ptr<out_t>(), M, N, K, G, J, groups, E, block_m,
                      stream);
                }
              });
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, x.scalar_type(), "grouped_gemm_w4a16_x_cpu", [&] {
        using T = scalar_t;
        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::kHalf, at::kBFloat16, od, "grouped_gemm_w4a16_out_cpu", [&] {
              using out_t = scalar_t;
              GroupedGemmW4A16Cpu<T, out_t>(
                  x.data_ptr<T>(), qweight.data_ptr<int32_t>(), scales.data_ptr<T>(),
                  qzeros.data_ptr<int32_t>(), bias_ptr, bias_code, expert_ids.data_ptr(), ids64,
                  cpu_num_rows, y.data_ptr<out_t>(), M, N, K, G, J, groups, E, block_m);
            });
      });
  return y;
}

}  // namespace tinyops
