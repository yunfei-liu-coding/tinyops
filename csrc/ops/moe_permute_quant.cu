/*!
 * \file tinyops/ops/moe_permute_quant.cu
 * \brief Fused expert token permutation + symmetric int8 quantization.
 *
 * For each padded row p (from moe_align_block_size's sorted_token_ids):
 *   id = sorted_token_ids[p]; token = id / topk (invalid ids -> zero row)
 *   per-token (group_size == 0):
 *     scale = max_abs(x[token]) / 127, q = clamp(round_half_to_even(x / scale), -127, 127)
 *   per-token per-group (group_size > 0):
 *     scale[p, g] = max_abs(x[token, g]) / 127, q likewise per group
 * Padding rows and all-zero rows/groups produce q = 0 and scale = 0.
 *
 * CUDA: one 256-thread block per padded row for per-token quantization
 * (128-bit vector loads when aligned), and one 128-thread block per
 * (padded row, group) for grouped quantization.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

__host__ __device__ __forceinline__ int64_t ReadIndex(const void* ptr, int64_t i, bool is64) {
  return is64 ? reinterpret_cast<const int64_t*>(ptr)[i]
              : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

template <int kThreads>
__device__ __forceinline__ float BlockReduceMax(float val, float* shared) {
  static_assert(kThreads % 32 == 0 && kThreads <= 1024);
  constexpr int kWarps = kThreads / 32;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    shared[warp] = val;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kWarps) ? shared[lane] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    if (lane == 0) {
      shared[0] = v;
    }
  }
  __syncthreads();
  const float result = shared[0];
  __syncthreads();
  return result;
}

template <int kElems>
__device__ __forceinline__ void StoreInt8Chunk(int8_t* dst, const int vals[kElems]) {
  if constexpr (kElems == 4) {
    uint32_t packed = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      packed |= static_cast<uint32_t>(static_cast<uint8_t>(vals[k])) << (8 * k);
    }
    *reinterpret_cast<uint32_t*>(dst) = packed;
  } else {
    static_assert(kElems == 8);
    uint64_t packed = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      packed |= static_cast<uint64_t>(static_cast<uint8_t>(vals[k])) << (8 * k);
    }
    *reinterpret_cast<uint64_t*>(dst) = packed;
  }
}

template <typename T, int kThreads, bool kVec>
__global__ void MoePermuteQuantRowKernel(const T* __restrict__ x,
                                         const void* __restrict__ sorted_ids, bool ids64,
                                         int8_t* __restrict__ q, float* __restrict__ scale,
                                         int64_t padded_rows, int64_t num_assignments, int64_t topk,
                                         int64_t H) {
  __shared__ float red[kThreads / 32];
  const int tid = static_cast<int>(threadIdx.x);
  for (int64_t p = blockIdx.x; p < padded_rows; p += gridDim.x) {
    const int64_t id = ReadIndex(sorted_ids, p, ids64);
    if (id < 0 || id >= num_assignments) {
      for (int64_t j = tid; j < H; j += kThreads) {
        q[p * H + j] = 0;
      }
      if (tid == 0) {
        scale[p] = 0.0f;
      }
      continue;
    }
    const int64_t token = id / topk;
    const T* src = x + token * H;
    float local_max = 0.0f;
    if constexpr (kVec) {
      using Traits = RowVecTraits<T>;
      constexpr int kElems = Traits::kElems;
      using Raw = typename Traits::Raw;
      const int64_t nvec = H / kElems;
      const Raw* src_vec = reinterpret_cast<const Raw*>(src);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float f[kElems];
        Traits::Unpack(src_vec[i], f);
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          local_max = fmaxf(local_max, fabsf(f[k]));
        }
      }
      const float row_max = BlockReduceMax<kThreads>(local_max, red);
      const float s = row_max / 127.0f;
      if (tid == 0) {
        scale[p] = s;
      }
      if (row_max == 0.0f) {
        int8_t* dst = q + p * H;
        for (int64_t i = tid; i < nvec; i += kThreads) {
          int vals[kElems];
#pragma unroll
          for (int k = 0; k < kElems; ++k) {
            vals[k] = 0;
          }
          StoreInt8Chunk<kElems>(dst + i * kElems, vals);
        }
        continue;
      }
      int8_t* dst = q + p * H;
      for (int64_t i = tid; i < nvec; i += kThreads) {
        float f[kElems];
        Traits::Unpack(src_vec[i], f);
        int vals[kElems];
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          int iv = __float2int_rn(f[k] / s);
          iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
          vals[k] = iv;
        }
        StoreInt8Chunk<kElems>(dst + i * kElems, vals);
      }
    } else {
      for (int64_t j = tid; j < H; j += kThreads) {
        local_max = fmaxf(local_max, fabsf(static_cast<float>(src[j])));
      }
      const float row_max = BlockReduceMax<kThreads>(local_max, red);
      const float s = row_max / 127.0f;
      if (tid == 0) {
        scale[p] = s;
      }
      if (row_max == 0.0f) {
        for (int64_t j = tid; j < H; j += kThreads) {
          q[p * H + j] = 0;
        }
        continue;
      }
      for (int64_t j = tid; j < H; j += kThreads) {
        int iv = __float2int_rn(static_cast<float>(src[j]) / s);
        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        q[p * H + j] = static_cast<int8_t>(iv);
      }
    }
  }
}

template <typename T, int kWarps>
__global__ void MoePermuteQuantGroupKernel(const T* __restrict__ x,
                                           const void* __restrict__ sorted_ids, bool ids64,
                                           int8_t* __restrict__ q, float* __restrict__ scale,
                                           int64_t padded_rows, int64_t num_assignments,
                                           int64_t topk, int64_t H, int64_t group_size,
                                           int64_t groups) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  for (int64_t p = blockIdx.x; p < padded_rows; p += gridDim.x) {
    const int64_t id = ReadIndex(sorted_ids, p, ids64);
    const bool valid = (id >= 0 && id < num_assignments);
    const T* src_row = valid ? x + (id / topk) * H : nullptr;
    for (int64_t g = warp; g < groups; g += kWarps) {
      const int64_t base = g * group_size;
      if (!valid) {
        for (int64_t j = lane; j < group_size; j += 32) {
          q[p * H + base + j] = 0;
        }
        if (lane == 0) {
          scale[p * groups + g] = 0.0f;
        }
        continue;
      }
      const T* src = src_row + base;
      float local_max = 0.0f;
      for (int64_t j = lane; j < group_size; j += 32) {
        local_max = fmaxf(local_max, fabsf(static_cast<float>(src[j])));
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
      }
      const float row_max = __shfl_sync(0xffffffffu, local_max, 0);
      const float s = row_max / 127.0f;
      if (lane == 0) {
        scale[p * groups + g] = s;
      }
      if (row_max == 0.0f) {
        for (int64_t j = lane; j < group_size; j += 32) {
          q[p * H + base + j] = 0;
        }
        continue;
      }
      for (int64_t j = lane; j < group_size; j += 32) {
        int iv = __float2int_rn(static_cast<float>(src[j]) / s);
        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        q[p * H + base + j] = static_cast<int8_t>(iv);
      }
    }
  }
}

template <typename scalar_t>
void MoePermuteQuantCpu(const scalar_t* x, const void* sorted_ids, bool ids64, int8_t* q,
                        float* scale, int64_t padded_rows, int64_t num_assignments, int64_t topk,
                        int64_t H, int64_t group_size) {
  const int64_t groups = group_size > 0 ? H / group_size : 1;
  for (int64_t p = 0; p < padded_rows; ++p) {
    const int64_t id = ReadIndex(sorted_ids, p, ids64);
    if (id < 0 || id >= num_assignments) {
      std::fill(q + p * H, q + (p + 1) * H, static_cast<int8_t>(0));
      for (int64_t g = 0; g < groups; ++g) {
        scale[p * groups + g] = 0.0f;
      }
      continue;
    }
    const scalar_t* src = x + (id / topk) * H;
    for (int64_t g = 0; g < groups; ++g) {
      const int64_t base = g * group_size;
      const int64_t len = group_size > 0 ? group_size : H;
      float max_abs = 0.0f;
      for (int64_t j = 0; j < len; ++j) {
        max_abs = std::max(max_abs, std::fabs(static_cast<float>(src[base + j])));
      }
      const float s = max_abs / 127.0f;
      scale[p * groups + g] = s;
      for (int64_t j = 0; j < len; ++j) {
        if (s == 0.0f) {
          q[p * H + base + j] = 0;
        } else {
          const int iv =
              static_cast<int>(std::nearbyint(static_cast<float>(src[base + j]) / s));
          q[p * H + base + j] = static_cast<int8_t>(std::max(-127, std::min(127, iv)));
        }
      }
    }
  }
}

template <typename scalar_t>
void LaunchMoePermuteQuantCuda(const scalar_t* x, const void* sorted_ids, bool ids64, int8_t* q,
                               float* scale, int64_t P, int64_t num_assignments, int64_t topk,
                               int64_t H, int64_t group_size, int64_t groups,
                               cudaStream_t stream) {
  if (group_size == 0) {
    constexpr int kThreads = 256;
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    const bool vec = (H % kElems == 0) && IsAligned16(x) && IsAligned16(q);
    const unsigned int blocks = NumBlocks(P, 1);
    if (vec) {
      MoePermuteQuantRowKernel<scalar_t, kThreads, true><<<blocks, kThreads, 0, stream>>>(
          x, sorted_ids, ids64, q, scale, P, num_assignments, topk, H);
    } else {
      MoePermuteQuantRowKernel<scalar_t, kThreads, false><<<blocks, kThreads, 0, stream>>>(
          x, sorted_ids, ids64, q, scale, P, num_assignments, topk, H);
    }
  } else {
    constexpr int kWarps = 8;
    const unsigned int blocks = NumBlocks(P, 1);
    MoePermuteQuantGroupKernel<scalar_t, kWarps><<<blocks, kWarps * 32, 0, stream>>>(
        x, sorted_ids, ids64, q, scale, P, num_assignments, topk, H, group_size, groups);
  }
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> MoePermuteQuant(const torch::Tensor& x,
                                                         const torch::Tensor& sorted_token_ids,
                                                         int64_t topk, int64_t group_size) {
  TORCH_CHECK(x.dim() == 2, "tinyops.moe_permute_quant: x must be 2-D (T, H)");
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.moe_permute_quant: x must be float32, float16 or bfloat16");
  TORCH_CHECK(x.is_contiguous(), "tinyops.moe_permute_quant: x must be contiguous");
  TORCH_CHECK(sorted_token_ids.dim() == 1,
              "tinyops.moe_permute_quant: sorted_token_ids must be 1-D");
  TORCH_CHECK(sorted_token_ids.scalar_type() == at::kInt ||
                  sorted_token_ids.scalar_type() == at::kLong,
              "tinyops.moe_permute_quant: sorted_token_ids must be int32 or int64");
  TORCH_CHECK(sorted_token_ids.device() == x.device(),
              "tinyops.moe_permute_quant: sorted_token_ids must be on x's device");
  TORCH_CHECK(sorted_token_ids.is_contiguous(),
              "tinyops.moe_permute_quant: sorted_token_ids must be contiguous");
  TORCH_CHECK(topk >= 1, "tinyops.moe_permute_quant: topk must be >= 1");
  TORCH_CHECK(group_size >= 0, "tinyops.moe_permute_quant: group_size must be >= 0");
  const int64_t T = x.size(0);
  const int64_t H = x.size(1);
  const int64_t P = sorted_token_ids.numel();
  if (group_size > 0) {
    TORCH_CHECK(H % group_size == 0,
                "tinyops.moe_permute_quant: H (", H, ") must be divisible by group_size (",
                group_size, ")");
  }
  const int64_t groups = group_size > 0 ? H / group_size : 1;

  auto q = torch::empty({P, H}, x.options().dtype(at::kChar));
  auto scale = group_size == 0
                   ? torch::empty({P}, x.options().dtype(at::kFloat))
                   : torch::empty({P, groups}, x.options().dtype(at::kFloat));
  if (P == 0 || H == 0) {
    return {q, scale};
  }
  const int64_t num_assignments = T * topk;
  const bool ids64 = sorted_token_ids.scalar_type() == at::kLong;

  if (x.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "moe_permute_quant_cpu", [&] {
          MoePermuteQuantCpu<scalar_t>(x.data_ptr<scalar_t>(), sorted_token_ids.data_ptr(), ids64,
                                       q.data_ptr<int8_t>(), scale.data_ptr<float>(), P,
                                       num_assignments, topk, H, group_size);
        });
    return {q, scale};
  }

  TORCH_CHECK(x.is_cuda(), "tinyops.moe_permute_quant: x must be on CPU or CUDA");
  const c10::cuda::CUDAGuard device_guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, x.scalar_type(), "moe_permute_quant_cuda", [&] {
        if constexpr (!std::is_same_v<scalar_t, double>) {
          LaunchMoePermuteQuantCuda<scalar_t>(
              x.data_ptr<scalar_t>(), sorted_token_ids.data_ptr(), ids64, q.data_ptr<int8_t>(),
              scale.data_ptr<float>(), P, num_assignments, topk, H, group_size, groups, stream);
        }
      });
  return {q, scale};
}

}  // namespace tinyops
