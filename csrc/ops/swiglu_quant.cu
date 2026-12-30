/*!
 * \file tinyops/ops/swiglu_quant.cu
 * \brief Fused W8A8 GEMV gate_up + SwiGLU + per-token int8 quantize.
 *
 * Replaces three kernels (quantize_per_token + linear_w8a8 gate_up +
 * silu_and_mul_quant_split) with one kernel for the Qwen4 shared expert:
 *   1. each block quantizes the M activation rows into shared memory,
 *   2. each warp computes one (gate j, up j) pair over K with dp4a for all M,
 *   3. lane 0 writes the rounded SwiGLU value to a float workspace and updates
 *      a per-row atomic max,
 *   4. the last block for each row quantizes the row from the workspace.
 *
 * Workspace tensors ``sw`` (float32, (8, inter)), ``max_buf`` (int32, (8,))
 * and ``counter`` (int32, (8,)) must be persistent, zero-initialized for the
 * max/counter slots; the last block resets them before returning so the same
 * buffers can be reused across calls and CUDA graph replays.
 */
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <tuple>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include "tinyops/activation.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

constexpr int kSwiThreads = 256;
constexpr int kSwiWarps = kSwiThreads / 32;
constexpr int kSwiMaxM = 8;

template <int kThreads>
__device__ __forceinline__ float BlockReduceMaxSwi(float val, float* shared) {
  static_assert(kThreads % 32 == 0);
  constexpr int kWarps = kThreads / 32;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) shared[warp] = val;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kWarps) ? shared[lane] : -INFINITY;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    if (lane == 0) shared[0] = v;
  }
  __syncthreads();
  const float result = shared[0];
  __syncthreads();
  return result;
}

template <typename T, int kM>
__global__ void __launch_bounds__(kSwiThreads)
LinearW8A8SwigluQuantKernel(const T* __restrict__ x, const int8_t* __restrict__ wq,
                            const float* __restrict__ ws, float* __restrict__ sw,
                            int32_t* __restrict__ max_buf, int32_t* __restrict__ counter,
                            int8_t* __restrict__ q, float* __restrict__ scale, int64_t K,
                            int64_t inter) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  int8_t* sx = reinterpret_cast<int8_t*>(smem_raw);
  float* sx_scale = reinterpret_cast<float*>(smem_raw + ((static_cast<size_t>(kM) * K + 15) & ~size_t(15)));
  __shared__ float red[kSwiWarps];
  __shared__ int last_flag[kSwiMaxM];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 1) Quantize the M activation rows into shared memory (per-row symmetric int8).
  for (int m = 0; m < kM; ++m) {
    const T* xr = x + static_cast<int64_t>(m) * K;
    float amax = 0.0f;
    for (int64_t i = tid; i < K; i += kSwiThreads) {
      amax = fmaxf(amax, fabsf(static_cast<float>(xr[i])));
    }
    const float row_max = BlockReduceMaxSwi<kSwiThreads>(amax, red);
    const float s = row_max / 127.0f;
    if (tid == 0) sx_scale[m] = s;
    int8_t* qr = sx + static_cast<int64_t>(m) * K;
    if (s == 0.0f) {
      for (int64_t i = tid; i < K; i += kSwiThreads) qr[i] = 0;
    } else {
      for (int64_t i = tid; i < K; i += kSwiThreads) {
        const int iv = __float2int_rn(static_cast<float>(xr[i]) / s);
        qr[i] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
      }
    }
  }
  __syncthreads();

  // 2) Each warp computes one (gate, up) output pair for all M rows.
  const int64_t j = static_cast<int64_t>(blockIdx.x) * kSwiWarps + warp;
  const bool active = j < inter;
  if (active) {
    const int8_t* wg = wq + j * K;
    const int8_t* wu = wq + (inter + j) * K;
    int32_t accg[kM];
    int32_t accu[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      accg[m] = 0;
      accu[m] = 0;
    }
    const int64_t nvec = K >> 4;
    for (int64_t i = lane; i < nvec; i += 32) {
      const int64_t k0 = i << 4;
      const uint4 wgv = *reinterpret_cast<const uint4*>(wg + k0);
      const uint4 wuv = *reinterpret_cast<const uint4*>(wu + k0);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const uint4 xv = *reinterpret_cast<const uint4*>(sx + static_cast<int64_t>(m) * K + k0);
        accg[m] = __dp4a(static_cast<int32_t>(xv.x), static_cast<int32_t>(wgv.x), accg[m]);
        accg[m] = __dp4a(static_cast<int32_t>(xv.y), static_cast<int32_t>(wgv.y), accg[m]);
        accg[m] = __dp4a(static_cast<int32_t>(xv.z), static_cast<int32_t>(wgv.z), accg[m]);
        accg[m] = __dp4a(static_cast<int32_t>(xv.w), static_cast<int32_t>(wgv.w), accg[m]);
        accu[m] = __dp4a(static_cast<int32_t>(xv.x), static_cast<int32_t>(wuv.x), accu[m]);
        accu[m] = __dp4a(static_cast<int32_t>(xv.y), static_cast<int32_t>(wuv.y), accu[m]);
        accu[m] = __dp4a(static_cast<int32_t>(xv.z), static_cast<int32_t>(wuv.z), accu[m]);
        accu[m] = __dp4a(static_cast<int32_t>(xv.w), static_cast<int32_t>(wuv.w), accu[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      int32_t sg = accg[m];
      int32_t su = accu[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sg += __shfl_down_sync(0xffffffffu, sg, off);
        su += __shfl_down_sync(0xffffffffu, su, off);
      }
      if (lane == 0) {
        const float xs = sx_scale[m];
        const float g = static_cast<float>(sg) * (xs * ws[j]);
        const float u = static_cast<float>(su) * (xs * ws[inter + j]);
        const float y = SiluMulQuantValueDet<T>(RoundToDtype<T>(g), RoundToDtype<T>(u));
        const T yr = static_cast<T>(y);
        sw[static_cast<int64_t>(m) * inter + j] = static_cast<float>(yr);
        const float ay = fabsf(static_cast<float>(yr));
        if (ay > 0.0f) {
          atomicMax(max_buf + m, __float_as_int(ay));
        }
      }
    }
  }
  __syncthreads();
  __threadfence();
  if (tid == 0) {
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const int old = atomicAdd(counter + m, 1);
      last_flag[m] = (old == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
    }
  }
  __syncthreads();
  // 3) Last block per row: quantize the row from the float workspace.
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    if (!last_flag[m]) continue;
    __threadfence();
    const float row_max = __int_as_float(__ldcg(max_buf + m));
    const float s = row_max / 127.0f;
    if (tid == 0) {
      scale[m] = s;
      max_buf[m] = 0;
      counter[m] = 0;
    }
    int8_t* qm = q + static_cast<int64_t>(m) * inter;
    const float* swm = sw + static_cast<int64_t>(m) * inter;
    if (s == 0.0f) {
      for (int64_t c = tid; c < inter; c += kSwiThreads) qm[c] = 0;
    } else {
      for (int64_t c = tid; c < inter; c += kSwiThreads) {
        const float y = __ldcg(swm + c);
        const int iv = __float2int_rn(y / s);
        qm[c] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
      }
    }
    __syncthreads();
  }
}

template <typename T>
void LinearW8A8SwigluQuantCpu(const T* x, const int8_t* wq, const float* ws, int8_t* q,
                              float* scale, int64_t M, int64_t K, int64_t inter) {
  for (int64_t m = 0; m < M; ++m) {
    const T* xr = x + m * K;
    std::vector<float> xs(static_cast<size_t>(K));
    float amax = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
      const float v = static_cast<float>(xr[k]);
      xs[static_cast<size_t>(k)] = v;
      amax = std::fmax(amax, std::fabs(v));
    }
    const float sx = amax / 127.0f;
    std::vector<float> xq(static_cast<size_t>(K), 0.0f);
    if (sx != 0.0f) {
      for (int64_t k = 0; k < K; ++k) {
        int iv = static_cast<int>(std::nearbyint(xs[static_cast<size_t>(k)] / sx));
        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        xq[static_cast<size_t>(k)] = static_cast<float>(iv);
      }
    }
    std::vector<float> y(static_cast<size_t>(inter));
    float ymax = 0.0f;
    for (int64_t j = 0; j < inter; ++j) {
      double ag = 0.0;
      double au = 0.0;
      for (int64_t k = 0; k < K; ++k) {
        const float xv = xq[static_cast<size_t>(k)];
        ag += static_cast<double>(xv) * wq[j * K + k];
        au += static_cast<double>(xv) * wq[(inter + j) * K + k];
      }
      const float g = static_cast<float>(ag) * (sx * ws[j]);
      const float u = static_cast<float>(au) * (sx * ws[inter + j]);
      const float gv = static_cast<float>(static_cast<T>(g));
      const float uv = static_cast<float>(static_cast<T>(u));
      const float yv = static_cast<float>(static_cast<T>(
          static_cast<float>(static_cast<T>(gv / (1.0f + std::exp(-gv)))) * uv));
      y[static_cast<size_t>(j)] = yv;
      ymax = std::fmax(ymax, std::fabs(yv));
    }
    const float s = ymax / 127.0f;
    scale[m] = s;
    int8_t* qm = q + m * inter;
    if (s == 0.0f) {
      for (int64_t j = 0; j < inter; ++j) qm[j] = 0;
    } else {
      for (int64_t j = 0; j < inter; ++j) {
        int iv = static_cast<int>(std::nearbyint(y[static_cast<size_t>(j)] / s));
        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        qm[j] = static_cast<int8_t>(iv);
      }
    }
  }
}

template <typename T, int kM>
void LaunchSwiKernel(const T* x, const int8_t* wq, const float* ws, float* sw, int32_t* max_buf,
                     int32_t* counter, int8_t* q, float* scale, int64_t K, int64_t inter,
                     size_t smem, cudaStream_t stream) {
  const unsigned blocks = static_cast<unsigned>(CeilDiv(inter, kSwiWarps));
  LinearW8A8SwigluQuantKernel<T, kM><<<blocks, kSwiThreads, smem, stream>>>(
      x, wq, ws, sw, max_buf, counter, q, scale, K, inter);
}

template <typename T>
void DispatchSwi(const T* x, const int8_t* wq, const float* ws, float* sw, int32_t* max_buf,
                 int32_t* counter, int8_t* q, float* scale, int64_t M, int64_t K, int64_t inter,
                 size_t smem, cudaStream_t stream) {
  switch (M) {
    case 1:
      LaunchSwiKernel<T, 1>(x, wq, ws, sw, max_buf, counter, q, scale, K, inter, smem, stream);
      break;
    case 2:
      LaunchSwiKernel<T, 2>(x, wq, ws, sw, max_buf, counter, q, scale, K, inter, smem, stream);
      break;
    case 3:
      LaunchSwiKernel<T, 3>(x, wq, ws, sw, max_buf, counter, q, scale, K, inter, smem, stream);
      break;
    case 4:
      LaunchSwiKernel<T, 4>(x, wq, ws, sw, max_buf, counter, q, scale, K, inter, smem, stream);
      break;
    case 5:
      LaunchSwiKernel<T, 5>(x, wq, ws, sw, max_buf, counter, q, scale, K, inter, smem, stream);
      break;
    case 6:
      LaunchSwiKernel<T, 6>(x, wq, ws, sw, max_buf, counter, q, scale, K, inter, smem, stream);
      break;
    case 7:
      LaunchSwiKernel<T, 7>(x, wq, ws, sw, max_buf, counter, q, scale, K, inter, smem, stream);
      break;
    default:
      LaunchSwiKernel<T, 8>(x, wq, ws, sw, max_buf, counter, q, scale, K, inter, smem, stream);
      break;
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> LinearW8A8SwigluQuant(
    const torch::Tensor& x, const torch::Tensor& wq, const torch::Tensor& ws,
    const torch::Tensor& sw, const torch::Tensor& max_buf, const torch::Tensor& counter,
    int64_t inter) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.linear_w8a8_swiglu_quant: expected a CPU or CUDA tensor");
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.linear_w8a8_swiglu_quant: unsupported x dtype");
  TORCH_CHECK(x.is_contiguous() && x.dim() == 2,
              "tinyops.linear_w8a8_swiglu_quant: x must be contiguous 2-D (M, K)");
  TORCH_CHECK(wq.scalar_type() == at::kChar && wq.is_contiguous() && wq.dim() == 2,
              "tinyops.linear_w8a8_swiglu_quant: wq must be contiguous int8 (2*inter, K)");
  TORCH_CHECK(ws.scalar_type() == at::kFloat && ws.is_contiguous() && ws.dim() == 1,
              "tinyops.linear_w8a8_swiglu_quant: ws must be contiguous float32 (2*inter,)");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  TORCH_CHECK(inter > 0 && wq.size(0) == 2 * inter && wq.size(1) == K,
              "tinyops.linear_w8a8_swiglu_quant: wq shape mismatch");
  TORCH_CHECK(ws.size(0) == 2 * inter, "tinyops.linear_w8a8_swiglu_quant: ws shape mismatch");
  TORCH_CHECK(K % 16 == 0, "tinyops.linear_w8a8_swiglu_quant: K must be a multiple of 16");
  TORCH_CHECK(M >= 1 && M <= kSwiMaxM,
              "tinyops.linear_w8a8_swiglu_quant: M must be in [1, 8]");
  TORCH_CHECK(sw.scalar_type() == at::kFloat && sw.is_contiguous() && sw.dim() == 2 &&
                  sw.size(0) >= M && sw.size(1) == inter,
              "tinyops.linear_w8a8_swiglu_quant: sw workspace must be float32 (>=M, inter)");
  TORCH_CHECK(max_buf.scalar_type() == at::kInt && max_buf.is_contiguous() &&
                  max_buf.numel() >= M,
              "tinyops.linear_w8a8_swiglu_quant: max_buf must be contiguous int32 (>=M,)");
  TORCH_CHECK(counter.scalar_type() == at::kInt && counter.is_contiguous() &&
                  counter.numel() >= M,
              "tinyops.linear_w8a8_swiglu_quant: counter must be contiguous int32 (>=M,)");
  const torch::Device device = x.device();
  TORCH_CHECK(wq.device() == device && ws.device() == device && sw.device() == device &&
                  max_buf.device() == device && counter.device() == device,
              "tinyops.linear_w8a8_swiglu_quant: device mismatch");
  torch::Tensor q = torch::empty({M, inter}, x.options().dtype(at::kChar));
  torch::Tensor scale = torch::empty({M}, x.options().dtype(at::kFloat));
  if (x.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "linear_w8a8_swiglu_quant_cpu", [&] {
          if constexpr (!std::is_same_v<scalar_t, double>) {
            LinearW8A8SwigluQuantCpu<scalar_t>(
                x.data_ptr<scalar_t>(), wq.data_ptr<int8_t>(), ws.data_ptr<float>(),
                q.data_ptr<int8_t>(), scale.data_ptr<float>(), M, K, inter);
          }
        });
    return {q, scale};
  }
  const c10::cuda::CUDAGuard guard(device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const size_t smem = ((static_cast<size_t>(M) * K + 15) & ~size_t(15)) +
                      static_cast<size_t>(M) * sizeof(float);
  TORCH_CHECK(smem <= 48 * 1024,
              "tinyops.linear_w8a8_swiglu_quant: activation staging exceeds shared memory");
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, x.scalar_type(), "linear_w8a8_swiglu_quant_cuda", [&] {
        if constexpr (!std::is_same_v<scalar_t, double>) {
          DispatchSwi<scalar_t>(x.data_ptr<scalar_t>(), wq.data_ptr<int8_t>(),
                                ws.data_ptr<float>(), sw.data_ptr<float>(),
                                max_buf.data_ptr<int32_t>(), counter.data_ptr<int32_t>(),
                                q.data_ptr<int8_t>(), scale.data_ptr<float>(), M, K, inter, smem,
                                stream);
        }
      });
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  return {q, scale};
}

}  // namespace tinyops
