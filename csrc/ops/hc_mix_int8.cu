/*!
 * \file tinyops/ops/hc_mix_int8.cu
 * \brief Qwen4 mHC low-rank mix with per-row int8 weights (W8A16).
 *
 * Same math as ``hc_mix`` but ``w_down`` (L, K) and ``w_up`` (K, L) are stored
 * as symmetric per-row int8 with float32 row scales, halving weight bandwidth.
 * Activations stay in the input dtype (bf16/fp16/fp32) and are dequantized on
 * the fly, so no activation quantization kernel is needed.
 *
 * Small batches (M <= 8) use dedicated SIMT kernels with one warp per output
 * row (down) / output column (up) and optional fused grouped GemmaRMSNorm in
 * the down kernel for M == 1. Larger batches dequantize the weights and reuse
 * the existing Tensor Core ``hc_mix`` path.
 */
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <tuple>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

constexpr int kDecThreads = 256;
constexpr int kDecWarps = kDecThreads / 32;
constexpr int kMaxHc = 16;
constexpr int kMaxSmemBytes = 96 * 1024;

__device__ __forceinline__ float SigmoidF(float v) { return 1.0f / (1.0f + expf(-v)); }

inline float SigmoidHost(float v) { return 1.0f / (1.0f + std::exp(-v)); }

template <typename T>
__device__ __forceinline__ void LoadInt8x4(uint32_t word, float* out) {
  out[0] = static_cast<float>(static_cast<int8_t>(word & 0xFFu));
  out[1] = static_cast<float>(static_cast<int8_t>((word >> 8) & 0xFFu));
  out[2] = static_cast<float>(static_cast<int8_t>((word >> 16) & 0xFFu));
  out[3] = static_cast<float>(static_cast<int8_t>((word >> 24) & 0xFFu));
}

template <typename T>
__device__ __forceinline__ float2 UnpackPair16(uint32_t raw);

template <>
__device__ __forceinline__ float2 UnpackPair16<at::Half>(uint32_t raw) {
  return __half22float2(*reinterpret_cast<const __half2*>(&raw));
}

template <>
__device__ __forceinline__ float2 UnpackPair16<at::BFloat16>(uint32_t raw) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
}

// ---------------------------------------------------------------------------
// CUDA decode kernels (M <= 8)
// ---------------------------------------------------------------------------
template <typename T, int kM>
__global__ void __launch_bounds__(kDecThreads)
HcMixInt8DownKernel(const T* __restrict__ x, const int8_t* __restrict__ wq,
                    const float* __restrict__ ws, T* __restrict__ t, int64_t N, int64_t K,
                    float inv_hc) {
  __shared__ float red[kM][kDecWarps];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t l = static_cast<int64_t>(blockIdx.x);
  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;
  if (l < N) {
    const int8_t* wrow = wq + l * K;
    const int64_t nvec = K >> 4;
    for (int64_t i = tid; i < nvec; i += kDecThreads) {
      const uint4 w = reinterpret_cast<const uint4*>(wrow)[i];
      const int8_t* wb = reinterpret_cast<const int8_t*>(&w);
      const int64_t k0 = i << 4;
      float wf[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) wf[j] = static_cast<float>(wb[j]);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const T* xr = x + static_cast<int64_t>(m) * K + k0;
        float xf[16];
        if constexpr (std::is_same_v<T, float>) {
          const float4* xv = reinterpret_cast<const float4*>(xr);
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            const float4 f = xv[v];
            xf[4 * v + 0] = f.x;
            xf[4 * v + 1] = f.y;
            xf[4 * v + 2] = f.z;
            xf[4 * v + 3] = f.w;
          }
        } else {
          const uint4* xv = reinterpret_cast<const uint4*>(xr);
          const uint4 a = xv[0];
          const uint4 b = xv[1];
          const uint32_t words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            const float2 f = UnpackPair16<T>(words[v]);
            xf[2 * v + 0] = f.x;
            xf[2 * v + 1] = f.y;
          }
        }
        float s = acc[m];
#pragma unroll
        for (int j = 0; j < 16; ++j) s = fmaf(xf[j], wf[j], s);
        acc[m] = s;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    float v = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) red[m][warp] = v;
  }
  __syncthreads();
  if (l < N && tid < kM) {
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < kDecWarps; ++w) v += red[tid][w];
    const float sc = ws[l] * inv_hc;
    const float a = v * sc;
    t[static_cast<int64_t>(tid) * N + l] = static_cast<T>(a * SigmoidF(a));
  }
}

template <typename T, int kM>
__global__ void __launch_bounds__(kDecThreads)
HcMixInt8UpKernel(const T* __restrict__ t, const int8_t* __restrict__ wq,
                  const float* __restrict__ ws, const T* __restrict__ x, T* __restrict__ out,
                  int64_t L, int64_t hs, int64_t hc, float inv_hc, int stage_t) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  T* st = reinterpret_cast<T*>(smem_raw);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t total = static_cast<int64_t>(kM) * L;
  if (stage_t) {
    for (int64_t i = tid; i < total; i += kDecThreads) st[i] = t[i];
    __syncthreads();
  }
  const T* tsrc = stage_t ? st : t;
  const int64_t j = static_cast<int64_t>(blockIdx.x) * kDecWarps + warp;
  if (j >= hs) return;
  const int64_t K = hc * hs;
  float comb = 0.0f;  // lane m (< kM) owns the accumulator of row m
  for (int64_t g = 0; g < hc; ++g) {
    const int64_t row = g * hs + j;
    const uint2* wv = reinterpret_cast<const uint2*>(wq + row * L);
    const int64_t n8 = L >> 3;
    float acc[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) acc[m] = 0.0f;
    for (int64_t i = lane; i < n8; i += 32) {
      const uint2 w = wv[i];
      const uint32_t words[2] = {w.x, w.y};
      const int64_t k0 = i << 3;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        float wf[4];
        LoadInt8x4<T>(words[q], wf);
        const int64_t kb = k0 + static_cast<int64_t>(q) * 4;
#pragma unroll
        for (int m = 0; m < kM; ++m) {
          const T* tr = tsrc + static_cast<int64_t>(m) * L + kb;
          float tf[4];
          if constexpr (std::is_same_v<T, float>) {
            const float4 f = *reinterpret_cast<const float4*>(tr);
            tf[0] = f.x;
            tf[1] = f.y;
            tf[2] = f.z;
            tf[3] = f.w;
          } else {
            const uint2 raw = *reinterpret_cast<const uint2*>(tr);
            const float2 f0 = UnpackPair16<T>(raw.x);
            const float2 f1 = UnpackPair16<T>(raw.y);
            tf[0] = f0.x;
            tf[1] = f0.y;
            tf[2] = f1.x;
            tf[3] = f1.y;
          }
          acc[m] = fmaf(tf[0], wf[0], acc[m]);
          acc[m] = fmaf(tf[1], wf[1], acc[m]);
          acc[m] = fmaf(tf[2], wf[2], acc[m]);
          acc[m] = fmaf(tf[3], wf[3], acc[m]);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
      }
      acc[m] = v;
    }
    if (lane < kM) {
      const float wscale = ws[row];
      const float a = acc[lane] * wscale;
      comb = fmaf(SigmoidF(a),
                  static_cast<float>(x[static_cast<int64_t>(lane) * K + g * hs + j]), comb);
    }
  }
  if (lane < kM) {
    out[static_cast<int64_t>(lane) * hs + j] = static_cast<T>(comb * inv_hc);
  }
}

// Fallback for large batches: dequantize int8 rows to T then reuse ``hc_mix``.
template <typename T>
__global__ void DequantRowInt8Kernel(const int8_t* __restrict__ q, const float* __restrict__ s,
                                     T* __restrict__ out, int64_t cols) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const float scale = s[row];
  const int8_t* qrow = q + row * cols;
  T* orow = out + row * cols;
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
    orow[c] = static_cast<T>(static_cast<float>(qrow[c]) * scale);
  }
}

template <typename T>
void LaunchDequantInt8(const int8_t* q, const float* s, T* out, int64_t rows, int64_t cols,
                       cudaStream_t stream) {
  const int threads = static_cast<int>(cols < 256 ? ((cols + 31) / 32) * 32 : 256);
  DequantRowInt8Kernel<T><<<static_cast<unsigned int>(rows), threads, 0, stream>>>(q, s, out,
                                                                                  cols);
}

template <typename T, int kM>
void LaunchDecodeCuda(const T* x, const int8_t* w_down_q, const float* w_down_s,
                      const int8_t* w_up_q, const float* w_up_s, T* out, T* t_buf,
                      int64_t K, int64_t L, int64_t hs, int64_t hc, cudaStream_t stream) {
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const unsigned down_blocks = static_cast<unsigned int>(L);
  HcMixInt8DownKernel<T, kM><<<down_blocks, kDecThreads, 0, stream>>>(
      x, w_down_q, w_down_s, t_buf, L, K, inv_hc);
  const size_t t_bytes = static_cast<size_t>(kM * L) * sizeof(T);
  const bool stage_t = t_bytes <= static_cast<size_t>(kMaxSmemBytes);
  const unsigned up_blocks = static_cast<unsigned int>(CeilDiv(hs, kDecWarps));
  HcMixInt8UpKernel<T, kM><<<up_blocks, kDecThreads, stage_t ? t_bytes : 0, stream>>>(
      t_buf, w_up_q, w_up_s, x, out, L, hs, hc, inv_hc, stage_t ? 1 : 0);
}

template <typename T>
void DispatchDecodeCuda(const T* x, const int8_t* w_down_q, const float* w_down_s,
                        const int8_t* w_up_q, const float* w_up_s, T* out, T* t_buf,
                        int64_t M, int64_t K, int64_t L, int64_t hs, int64_t hc,
                        cudaStream_t stream) {
  switch (M) {
    case 1:
      LaunchDecodeCuda<T, 1>(x, w_down_q, w_down_s, w_up_q, w_up_s, out, t_buf, K, L, hs, hc,
                             stream);
      break;
    case 2:
      LaunchDecodeCuda<T, 2>(x, w_down_q, w_down_s, w_up_q, w_up_s, out, t_buf, K, L, hs, hc,
                             stream);
      break;
    case 3:
      LaunchDecodeCuda<T, 3>(x, w_down_q, w_down_s, w_up_q, w_up_s, out, t_buf, K, L, hs, hc,
                             stream);
      break;
    case 4:
      LaunchDecodeCuda<T, 4>(x, w_down_q, w_down_s, w_up_q, w_up_s, out, t_buf, K, L, hs, hc,
                             stream);
      break;
    case 5:
      LaunchDecodeCuda<T, 5>(x, w_down_q, w_down_s, w_up_q, w_up_s, out, t_buf, K, L, hs, hc,
                             stream);
      break;
    case 6:
      LaunchDecodeCuda<T, 6>(x, w_down_q, w_down_s, w_up_q, w_up_s, out, t_buf, K, L, hs, hc,
                             stream);
      break;
    case 7:
      LaunchDecodeCuda<T, 7>(x, w_down_q, w_down_s, w_up_q, w_up_s, out, t_buf, K, L, hs, hc,
                             stream);
      break;
    default:
      LaunchDecodeCuda<T, 8>(x, w_down_q, w_down_s, w_up_q, w_up_s, out, t_buf, K, L, hs, hc,
                             stream);
      break;
  }
}

// ---------------------------------------------------------------------------
// CPU fallback
// ---------------------------------------------------------------------------
template <typename T>
void HcMixInt8Cpu(const T* x, const int8_t* w_down_q, const float* w_down_s,
                  const int8_t* w_up_q, const float* w_up_s, T* out, const T* norm_w,
                  T* normed_out, int64_t M, int64_t K, int64_t L, int64_t hs, int64_t hc,
                  float eps) {
  const float inv_hc = 1.0f / static_cast<float>(hc);
  std::vector<float> xbuf(static_cast<size_t>(M * K));
  for (int64_t m = 0; m < M; ++m) {
    const T* xr = x + m * K;
    for (int64_t k = 0; k < K; ++k) xbuf[static_cast<size_t>(m * K + k)] = static_cast<float>(xr[k]);
  }
  if (norm_w != nullptr) {
    for (int64_t m = 0; m < M; ++m) {
      for (int64_t c = 0; c < hc; ++c) {
        double sq = 0.0;
        for (int64_t i = 0; i < hs; ++i) {
          const float v = xbuf[static_cast<size_t>(m * K + c * hs + i)];
          sq += static_cast<double>(v) * v;
        }
        const float inv_rms =
            static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(hs) + eps));
        for (int64_t i = 0; i < hs; ++i) {
          const int64_t idx = m * K + c * hs + i;
          const float v = xbuf[static_cast<size_t>(idx)] * inv_rms *
                          (1.0f + static_cast<float>(norm_w[c * hs + i]));
          const T q = static_cast<T>(v);
          if (normed_out != nullptr) normed_out[idx] = q;
          xbuf[static_cast<size_t>(idx)] = static_cast<float>(q);
        }
      }
    }
  }
  std::vector<float> tbuf(static_cast<size_t>(M * L));
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t l = 0; l < L; ++l) {
      double acc = 0.0;
      for (int64_t k = 0; k < K; ++k) {
        acc += static_cast<double>(xbuf[static_cast<size_t>(m * K + k)]) *
               (static_cast<float>(w_down_q[l * K + k]) * w_down_s[l]);
      }
      const float a = static_cast<float>(acc) * inv_hc;
      tbuf[static_cast<size_t>(m * L + l)] =
          static_cast<float>(static_cast<T>(a * SigmoidHost(a)));
    }
  }
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t j = 0; j < hs; ++j) {
      double comb = 0.0;
      for (int64_t g = 0; g < hc; ++g) {
        const int64_t row = g * hs + j;
        double acc = 0.0;
        for (int64_t r = 0; r < L; ++r) {
          acc += static_cast<double>(tbuf[static_cast<size_t>(m * L + r)]) *
                 (static_cast<float>(w_up_q[row * L + r]) * w_up_s[row]);
        }
        const float a = static_cast<float>(acc);
        comb += static_cast<double>(SigmoidHost(a)) *
                xbuf[static_cast<size_t>(m * K + g * hs + j)];
      }
      out[m * hs + j] = static_cast<T>(static_cast<float>(comb) * inv_hc);
    }
  }
}

struct HcInt8Args {
  const torch::Tensor* x;
  const torch::Tensor* norm_weight;
  const torch::Tensor* w_down_q;
  const torch::Tensor* w_down_s;
  const torch::Tensor* w_up_q;
  const torch::Tensor* w_up_s;
  int64_t hc;
  float eps;
  bool fused_norm;
};

void CheckHcInt8(const HcInt8Args& a, int64_t& M, int64_t& K, int64_t& L, int64_t& hs,
                 const torch::Device& device) {
  const torch::Tensor& x = *a.x;
  TORCH_CHECK(x.is_cpu() || x.is_cuda(), "tinyops.hc_mix_int8: expected CPU or CUDA tensor");
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.hc_mix_int8: unsupported x dtype");
  TORCH_CHECK(x.is_contiguous() && x.dim() >= 1, "tinyops.hc_mix_int8: x must be contiguous");
  TORCH_CHECK(a.w_down_q->scalar_type() == at::kChar && a.w_down_q->dim() == 2 &&
                  a.w_down_q->is_contiguous(),
              "tinyops.hc_mix_int8: w_down_q must be contiguous int8 2-D (L, K)");
  TORCH_CHECK(a.w_up_q->scalar_type() == at::kChar && a.w_up_q->dim() == 2 &&
                  a.w_up_q->is_contiguous(),
              "tinyops.hc_mix_int8: w_up_q must be contiguous int8 2-D (K, L)");
  TORCH_CHECK(a.w_down_s->scalar_type() == at::kFloat && a.w_down_s->dim() == 1 &&
                  a.w_down_s->is_contiguous() && a.w_down_s->size(0) == a.w_down_q->size(0),
              "tinyops.hc_mix_int8: w_down_s must be contiguous float32 (L,)");
  TORCH_CHECK(a.w_up_s->scalar_type() == at::kFloat && a.w_up_s->dim() == 1 &&
                  a.w_up_s->is_contiguous() && a.w_up_s->size(0) == a.w_up_q->size(0),
              "tinyops.hc_mix_int8: w_up_s must be contiguous float32 (K,)");
  TORCH_CHECK(a.w_down_q->device() == device && a.w_up_q->device() == device &&
                  a.w_down_s->device() == device && a.w_up_s->device() == device,
              "tinyops.hc_mix_int8: device mismatch");
  K = x.size(-1);
  L = a.w_down_q->size(0);
  hs = K / a.hc;
  TORCH_CHECK(a.hc >= 1 && K > 0 && K % a.hc == 0, "tinyops.hc_mix_int8: invalid hc/K");
  TORCH_CHECK(a.w_down_q->size(1) == K, "tinyops.hc_mix_int8: w_down_q shape mismatch");
  TORCH_CHECK(a.w_up_q->size(0) == K && a.w_up_q->size(1) == L,
              "tinyops.hc_mix_int8: w_up_q shape mismatch");
  TORCH_CHECK(L > 0, "tinyops.hc_mix_int8: lowrank must be > 0");
  if (a.fused_norm) {
    TORCH_CHECK(a.norm_weight != nullptr, "tinyops.fused_hc_mix_int8: norm_weight required");
    const torch::Tensor& nw = *a.norm_weight;
    TORCH_CHECK(nw.scalar_type() == x.scalar_type() && nw.device() == device &&
                    nw.is_contiguous() && nw.dim() == 1 && nw.size(0) == K,
                "tinyops.fused_hc_mix_int8: norm_weight must be contiguous (K,) same dtype");
  }
  M = x.numel() / K;
}

std::tuple<torch::Tensor, torch::Tensor> RunHcInt8(const HcInt8Args& a) {
  const torch::Tensor& x = *a.x;
  const torch::Device device = x.device();
  int64_t M = 0, K = 0, L = 0, hs = 0;
  CheckHcInt8(a, M, K, L, hs, device);
  torch::Tensor out = torch::empty({M, hs}, x.options());
  torch::Tensor normed;
  if (a.fused_norm) {
    normed = torch::empty({M, K}, x.options());
  }
  if (M == 0) {
    return {normed, out};
  }
  const float eps = a.eps;
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool aligned = IsAligned16(x.data_ptr()) && IsAligned16(a.w_down_q->data_ptr()) &&
                         IsAligned16(a.w_up_q->data_ptr()) && IsAligned16(out.data_ptr()) &&
                         (K % 16 == 0) && (L % 8 == 0) && (hs % 8 == 0) &&
                         a.hc <= kMaxHc;
    torch::Tensor t_buf = torch::empty({M, L}, x.options());
    if (M <= 8 && aligned) {
      if (a.fused_norm) {
        normed = GroupedGemmaRmsNorm(x, *a.norm_weight, hs, eps);
      }
      const torch::Tensor& xin_t = a.fused_norm ? normed : x;
      AT_DISPATCH_FLOATING_TYPES_AND2(
          at::kHalf, at::kBFloat16, x.scalar_type(), "hc_mix_int8_cuda", [&] {
            if constexpr (!std::is_same_v<scalar_t, double>) {
              DispatchDecodeCuda<scalar_t>(
                  xin_t.data_ptr<scalar_t>(), a.w_down_q->data_ptr<int8_t>(),
                  a.w_down_s->data_ptr<float>(), a.w_up_q->data_ptr<int8_t>(),
                  a.w_up_s->data_ptr<float>(), out.data_ptr<scalar_t>(),
                  t_buf.data_ptr<scalar_t>(), M, K, L, hs, a.hc, stream);
            }
          });
      TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
      return {normed, out};
    }
    // Large batch / unaligned fallback: dequantize to x dtype and call hc_mix.
    torch::Tensor wd = torch::empty({L, K}, x.options());
    torch::Tensor wu = torch::empty({K, L}, x.options());
    torch::Tensor input = x;
    if (a.fused_norm) {
      normed = GroupedGemmaRmsNorm(x, *a.norm_weight, hs, eps);
      input = normed;
    }
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "hc_mix_int8_dequant_cuda", [&] {
          if constexpr (!std::is_same_v<scalar_t, double>) {
            LaunchDequantInt8<scalar_t>(a.w_down_q->data_ptr<int8_t>(),
                                        a.w_down_s->data_ptr<float>(),
                                        wd.data_ptr<scalar_t>(), L, K, stream);
            LaunchDequantInt8<scalar_t>(a.w_up_q->data_ptr<int8_t>(),
                                        a.w_up_s->data_ptr<float>(),
                                        wu.data_ptr<scalar_t>(), K, L, stream);
          }
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    out = HcMix(input, wd, wu, a.hc);
    return {normed, out};
  }
  // CPU
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, x.scalar_type(), "hc_mix_int8_cpu", [&] {
        if constexpr (!std::is_same_v<scalar_t, double>) {
          HcMixInt8Cpu<scalar_t>(
              x.data_ptr<scalar_t>(), a.w_down_q->data_ptr<int8_t>(),
              a.w_down_s->data_ptr<float>(), a.w_up_q->data_ptr<int8_t>(),
              a.w_up_s->data_ptr<float>(), out.data_ptr<scalar_t>(),
              a.fused_norm ? a.norm_weight->data_ptr<scalar_t>() : nullptr,
              a.fused_norm ? normed.data_ptr<scalar_t>() : nullptr, M, K, L, hs, a.hc, eps);
        }
      });
  return {normed, out};
}

}  // namespace

torch::Tensor HcMixInt8(const torch::Tensor& x, const torch::Tensor& w_down_q,
                        const torch::Tensor& w_down_s, const torch::Tensor& w_up_q,
                        const torch::Tensor& w_up_s, int64_t hc) {
  HcInt8Args a{&x, nullptr, &w_down_q, &w_down_s, &w_up_q, &w_up_s, hc, 0.0f, false};
  return std::get<1>(RunHcInt8(a));
}

std::tuple<torch::Tensor, torch::Tensor> FusedHcMixInt8(
    const torch::Tensor& x, const torch::Tensor& norm_weight, const torch::Tensor& w_down_q,
    const torch::Tensor& w_down_s, const torch::Tensor& w_up_q, const torch::Tensor& w_up_s,
    int64_t hc, double eps) {
  HcInt8Args a{&x,      &norm_weight, &w_down_q, &w_down_s,
               &w_up_q, &w_up_s,      hc,        static_cast<float>(eps),
               true};
  return RunHcInt8(a);
}

}  // namespace tinyops
