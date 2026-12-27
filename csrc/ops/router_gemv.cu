/*!
 * \file tinyops/ops/router_gemv.cu
 * \brief Small-M MoE router logits GEMV: y = x @ weight^T (float32 output).
 *
 * x is (..., K) (leading dims flattened to M), weight is (N, K); both have the
 * same dtype (float32 / float16 / bfloat16). The CUDA kernel assigns one block
 * per output channel and a tile of up to 8 token rows per block, so each
 * weight row is read once per 8 token rows; aligned shapes use 128-bit vector
 * loads, other shapes use a scalar loop. Accumulation is fp32 and the output is
 * always float32 (router logits).
 */
#include <algorithm>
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

constexpr int kRowsPerBlock = 8;
constexpr int kRouterThreads = 256;

template <typename T>
__global__ void RouterGemvVecKernel(const T* __restrict__ x, const T* __restrict__ w,
                                    float* __restrict__ out, int64_t M, int64_t N, int64_t K) {
  using Traits = RowVecTraits<T>;
  constexpr int kElems = Traits::kElems;
  using Raw = typename Traits::Raw;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int64_t n = blockIdx.x;
  if (n >= N) return;
  const int64_t nvec = K / kElems;
  const Raw* wv = reinterpret_cast<const Raw*>(w + n * K);
  const Raw* xv = reinterpret_cast<const Raw*>(x);
  __shared__ float s[kRouterThreads / 32][kRowsPerBlock];

  for (int64_t m0 = static_cast<int64_t>(blockIdx.y) * kRowsPerBlock; m0 < M;
       m0 += static_cast<int64_t>(gridDim.y) * kRowsPerBlock) {
    const int rows_valid = (M - m0 < kRowsPerBlock) ? static_cast<int>(M - m0) : kRowsPerBlock;
    float acc[kRowsPerBlock];
#pragma unroll
    for (int r = 0; r < kRowsPerBlock; ++r) {
      acc[r] = 0.0f;
    }
    for (int64_t i = tid; i < nvec; i += kRouterThreads) {
      float wf[kElems];
      Traits::Unpack(wv[i], wf);
      for (int r = 0; r < rows_valid; ++r) {
        float xf[kElems];
        Traits::Unpack(xv[(m0 + r) * nvec + i], xf);
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          dot += xf[k] * wf[k];
        }
        acc[r] += dot;
      }
    }
#pragma unroll
    for (int r = 0; r < kRowsPerBlock; ++r) {
      float v = acc[r];
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
      }
      if (lane == 0) {
        s[warp][r] = v;
      }
    }
    __syncthreads();
    if (warp == 0) {
      for (int r = 0; r < rows_valid; ++r) {
        float v = (lane < kRouterThreads / 32) ? s[lane][r] : 0.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        if (lane == 0) {
          out[(m0 + r) * N + n] = v;
        }
      }
    }
    __syncthreads();
  }
}

template <typename T>
__global__ void RouterGemvScalarKernel(const T* __restrict__ x, const T* __restrict__ w,
                                       float* __restrict__ out, int64_t M, int64_t N, int64_t K) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int64_t n = blockIdx.x;
  if (n >= N) return;
  const T* wn = w + n * K;
  __shared__ float s[kRouterThreads / 32][kRowsPerBlock];

  for (int64_t m0 = static_cast<int64_t>(blockIdx.y) * kRowsPerBlock; m0 < M;
       m0 += static_cast<int64_t>(gridDim.y) * kRowsPerBlock) {
    const int rows_valid = (M - m0 < kRowsPerBlock) ? static_cast<int>(M - m0) : kRowsPerBlock;
    float acc[kRowsPerBlock];
#pragma unroll
    for (int r = 0; r < kRowsPerBlock; ++r) {
      acc[r] = 0.0f;
    }
    for (int64_t k = tid; k < K; k += kRouterThreads) {
      const float wv = static_cast<float>(wn[k]);
      for (int r = 0; r < rows_valid; ++r) {
        acc[r] += static_cast<float>(x[(m0 + r) * K + k]) * wv;
      }
    }
#pragma unroll
    for (int r = 0; r < kRowsPerBlock; ++r) {
      float v = acc[r];
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
      }
      if (lane == 0) {
        s[warp][r] = v;
      }
    }
    __syncthreads();
    if (warp == 0) {
      for (int r = 0; r < rows_valid; ++r) {
        float v = (lane < kRouterThreads / 32) ? s[lane][r] : 0.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        if (lane == 0) {
          out[(m0 + r) * N + n] = v;
        }
      }
    }
    __syncthreads();
  }
}

template <typename T>
void RouterGemvCpu(const T* x, const T* w, float* out, int64_t M, int64_t N, int64_t K) {
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int64_t k = 0; k < K; ++k) {
        acc += static_cast<double>(static_cast<float>(x[m * K + k])) *
               static_cast<double>(static_cast<float>(w[n * K + k]));
      }
      out[m * N + n] = static_cast<float>(acc);
    }
  }
}

template <typename T>
void LaunchRouterGemvCuda(const T* x, const T* w, float* out, int64_t M, int64_t N, int64_t K,
                          const dim3& grid, cudaStream_t stream) {
  constexpr int kElems = RowVecTraits<T>::kElems;
  const bool vec = (K % kElems == 0) && IsAligned16(x) && IsAligned16(w);
  if (vec) {
    RouterGemvVecKernel<T><<<grid, kRouterThreads, 0, stream>>>(x, w, out, M, N, K);
  } else {
    RouterGemvScalarKernel<T><<<grid, kRouterThreads, 0, stream>>>(x, w, out, M, N, K);
  }
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
}

}  // namespace

torch::Tensor RouterGemv(const torch::Tensor& x, const torch::Tensor& weight) {
  TORCH_CHECK(x.dim() >= 1, "tinyops.router_gemv: x must have at least 1 dim");
  TORCH_CHECK(weight.dim() == 2, "tinyops.router_gemv: weight must be 2-D (N, K)");
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.router_gemv: x must be float32, float16 or bfloat16");
  TORCH_CHECK(weight.scalar_type() == x.scalar_type(),
              "tinyops.router_gemv: weight dtype must match x dtype");
  TORCH_CHECK(x.device() == weight.device(), "tinyops.router_gemv: x and weight must be on the same device");
  TORCH_CHECK(x.is_contiguous(), "tinyops.router_gemv: x must be contiguous");
  TORCH_CHECK(weight.is_contiguous(), "tinyops.router_gemv: weight must be contiguous");
  const int64_t K = x.size(-1);
  TORCH_CHECK(weight.size(1) == K, "tinyops.router_gemv: weight.size(1) (", weight.size(1),
              ") must match x.size(-1) (", K, ")");
  const int64_t N = weight.size(0);
  int64_t M = 1;
  for (int64_t d = 0; d + 1 < x.dim(); ++d) {
    M *= x.size(d);
  }

  std::vector<int64_t> out_shape(x.sizes().begin(), x.sizes().end() - 1);
  out_shape.push_back(N);
  auto out = torch::empty(out_shape, x.options().dtype(at::kFloat));
  if (M == 0 || N == 0) {
    return out;
  }
  if (K == 0) {
    out.zero_();
    return out;
  }

  if (x.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "router_gemv_cpu", [&] {
      RouterGemvCpu<scalar_t>(x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                              out.data_ptr<float>(), M, N, K);
    });
    return out;
  }

  TORCH_CHECK(x.is_cuda(), "tinyops.router_gemv: x must be on CPU or CUDA");
  const c10::cuda::CUDAGuard device_guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t row_tiles = CeilDiv(M, kRowsPerBlock);
  const unsigned int gy = static_cast<unsigned int>(row_tiles < 65535 ? row_tiles : 65535);
  const dim3 grid(static_cast<unsigned int>(N), gy);
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "router_gemv_cuda", [&] {
    if constexpr (!std::is_same_v<scalar_t, double>) {
      LaunchRouterGemvCuda<scalar_t>(x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                     out.data_ptr<float>(), M, N, K, grid, stream);
    }
  });
  return out;
}

}  // namespace tinyops
