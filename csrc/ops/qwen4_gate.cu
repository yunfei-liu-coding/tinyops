/*!
 * \file tinyops/ops/qwen4_gate.cu
 * \brief Qwen4 PLE gated-value activations.
 *
 * Both ops reproduce sglang's ``kernels/ops/elementwise/qwen4_gate.py``
 * boundary-rounding semantics (bf16 in sglang): every intermediate result is
 * rounded to the input dtype before the next operation:
 *
 *   qwen4_gate_value(gate (T, hc, 1), value (T, H)) -> out (T, hc, H)
 *     g          = gate[t, c, 0]                      (fp32)
 *     magnitude  = max(|g|, 1e-6)                     (no rounding, as in sglang)
 *     root       = round(sqrt(magnitude))
 *     transformed= round(root * sign(g))
 *     activated  = round(sigmoid(transformed))
 *     out[t,c,h] = cast(activated * value[t,h])
 *
 *   qwen4_gate_reduce(key, query (T, hc, H), value (T, H)) -> out (T, hc, H)
 *     product    = round(key[t,c,h] * query[t,c,h])   per element
 *     gate       = round(sum_h product)               fp32 accumulation
 *     gate       = round(gate * H^-0.5)
 *     magnitude  = round(max(|gate|, 1e-6))
 *     root       = round(sqrt(magnitude))
 *     transformed= round(root * sign(gate))
 *     activated  = round(sigmoid(transformed))
 *     out[t,c,h] = cast(activated * value[t,h])
 *
 * ``round`` is a round-trip through the input dtype (round-to-nearest-even);
 * for float32 it is the identity.
 */
#include <cmath>
#include <cstdint>
#include <type_traits>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <cuda_runtime.h>

#include "tinyops/activation.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

__device__ __forceinline__ float SigmoidDev(float v) { return 1.0f / (1.0f + expf(-v)); }

inline float SigmoidHost(float v) { return 1.0f / (1.0f + std::exp(-v)); }

template <typename scalar_t>
__device__ __forceinline__ float GateActivation(float g, bool round_magnitude) {
  const float magnitude =
      round_magnitude ? RoundToDtype<scalar_t>(fmaxf(fabsf(g), 1.0e-6f))
                      : fmaxf(fabsf(g), 1.0e-6f);
  const float root = RoundToDtype<scalar_t>(sqrtf(magnitude));
  const float sign = g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f);
  const float transformed = RoundToDtype<scalar_t>(root * sign);
  return RoundToDtype<scalar_t>(SigmoidDev(transformed));
}

template <typename scalar_t>
inline float GateActivationHost(float g, bool round_magnitude) {
  const float magnitude =
      round_magnitude ? RoundToDtype<scalar_t>(std::fmax(std::fabs(g), 1.0e-6f))
                      : std::fmax(std::fabs(g), 1.0e-6f);
  const float root = RoundToDtype<scalar_t>(std::sqrt(magnitude));
  const float sign = g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f);
  const float transformed = RoundToDtype<scalar_t>(root * sign);
  return RoundToDtype<scalar_t>(SigmoidHost(transformed));
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t>
void Qwen4GateValueCpu(const scalar_t* gate, const scalar_t* value, scalar_t* out, int64_t tokens,
                       int64_t hc, int64_t hidden) {
  for (int64_t t = 0; t < tokens; ++t) {
    const scalar_t* v = value + t * hidden;
    for (int64_t c = 0; c < hc; ++c) {
      const float act = GateActivationHost<scalar_t>(static_cast<float>(gate[t * hc + c]),
                                                      /*round_magnitude=*/false);
      scalar_t* o = out + (t * hc + c) * hidden;
      for (int64_t h = 0; h < hidden; ++h) {
        o[h] = static_cast<scalar_t>(act * static_cast<float>(v[h]));
      }
    }
  }
}

template <typename scalar_t>
void Qwen4GateReduceCpu(const scalar_t* key, const scalar_t* query, const scalar_t* value,
                        scalar_t* out, int64_t tokens, int64_t hc, int64_t hidden,
                        float inv_sqrt_hidden) {
  for (int64_t t = 0; t < tokens; ++t) {
    const scalar_t* v = value + t * hidden;
    for (int64_t c = 0; c < hc; ++c) {
      const int64_t g = t * hc + c;
      const scalar_t* krow = key + g * hidden;
      const scalar_t* qrow = query + g * hidden;
      float sum = 0.0f;
      for (int64_t h = 0; h < hidden; ++h) {
        sum += RoundToDtype<scalar_t>(static_cast<float>(krow[h]) * static_cast<float>(qrow[h]));
      }
      const float gate = RoundToDtype<scalar_t>(RoundToDtype<scalar_t>(sum) * inv_sqrt_hidden);
      const float act = GateActivationHost<scalar_t>(gate, /*round_magnitude=*/true);
      scalar_t* o = out + g * hidden;
      for (int64_t h = 0; h < hidden; ++h) {
        o[h] = static_cast<scalar_t>(act * static_cast<float>(v[h]));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA
// ---------------------------------------------------------------------------
// One block per (token, stream) group; thread 0 computes the scalar gate
// activation (into shared memory), then all threads scale the shared value row.
template <typename scalar_t, int kThreads>
__device__ __forceinline__ void ScaleValueRow(const scalar_t* __restrict__ v,
                                              scalar_t* __restrict__ o, int64_t hidden, float act,
                                              bool vectorized) {
  if (vectorized) {
    using Traits = RowVecTraits<scalar_t>;
    constexpr int kElems = Traits::kElems;
    const int64_t nvec = hidden / kElems;
    const auto* vv = reinterpret_cast<const typename Traits::Raw*>(v);
    auto* ov = reinterpret_cast<typename Traits::Raw*>(o);
    for (int64_t i = threadIdx.x; i < nvec; i += kThreads) {
      float f[kElems];
      Traits::Unpack(vv[i], f);
#pragma unroll
      for (int k = 0; k < kElems; ++k) {
        f[k] = f[k] * act;
      }
      ov[i] = Traits::Pack(f);
    }
  } else {
    for (int64_t h = threadIdx.x; h < hidden; h += kThreads) {
      o[h] = static_cast<scalar_t>(act * static_cast<float>(v[h]));
    }
  }
}

template <typename scalar_t, int kThreads>
__global__ void Qwen4GateValueKernel(const scalar_t* __restrict__ gate,
                                     const scalar_t* __restrict__ value,
                                     scalar_t* __restrict__ out, int64_t groups, int64_t hc,
                                     int64_t hidden, bool vectorized) {
  __shared__ float s_act;
  for (int64_t g = blockIdx.x; g < groups; g += gridDim.x) {
    if (threadIdx.x == 0) {
      const float gv = static_cast<float>(gate[g]);
      s_act = GateActivation<scalar_t>(gv, /*round_magnitude=*/false);
    }
    __syncthreads();
    const float act = s_act;
    const int64_t t = g / hc;
    ScaleValueRow<scalar_t, kThreads>(value + t * hidden, out + g * hidden, hidden, act,
                                      vectorized);
    __syncthreads();
  }
}

template <typename scalar_t, int kThreads>
__global__ void Qwen4GateReduceKernel(const scalar_t* __restrict__ key,
                                      const scalar_t* __restrict__ query,
                                      const scalar_t* __restrict__ value,
                                      scalar_t* __restrict__ out, int64_t groups, int64_t hc,
                                      int64_t hidden, float inv_sqrt_hidden, bool vectorized) {
  __shared__ float shared[kThreads / 32];
  __shared__ float s_act;
  for (int64_t g = blockIdx.x; g < groups; g += gridDim.x) {
    const scalar_t* krow = key + g * hidden;
    const scalar_t* qrow = query + g * hidden;
    float sum = 0.0f;
    if (vectorized) {
      using Traits = RowVecTraits<scalar_t>;
      constexpr int kElems = Traits::kElems;
      const int64_t nvec = hidden / kElems;
      const auto* kv = reinterpret_cast<const typename Traits::Raw*>(krow);
      const auto* qv = reinterpret_cast<const typename Traits::Raw*>(qrow);
      for (int64_t i = threadIdx.x; i < nvec; i += kThreads) {
        float kf[kElems];
        float qf[kElems];
        Traits::Unpack(kv[i], kf);
        Traits::Unpack(qv[i], qf);
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
          sum += RoundToDtype<scalar_t>(kf[k] * qf[k]);
        }
      }
    } else {
      for (int64_t h = threadIdx.x; h < hidden; h += kThreads) {
        sum += RoundToDtype<scalar_t>(static_cast<float>(krow[h]) * static_cast<float>(qrow[h]));
      }
    }
    const float total = BlockReduceSum<kThreads>(sum, shared);
    if (threadIdx.x == 0) {
      const float gate = RoundToDtype<scalar_t>(RoundToDtype<scalar_t>(total) * inv_sqrt_hidden);
      s_act = GateActivation<scalar_t>(gate, /*round_magnitude=*/true);
    }
    __syncthreads();
    const float act = s_act;
    const int64_t t = g / hc;
    ScaleValueRow<scalar_t, kThreads>(value + t * hidden, out + g * hidden, hidden, act,
                                      vectorized);
    __syncthreads();
  }
}

int PickThreads(int64_t hidden) {
  if (hidden <= 32) return 32;
  if (hidden <= 64) return 64;
  if (hidden <= 128) return 128;
  return 256;
}

template <typename scalar_t>
void LaunchQwen4GateValueCuda(const scalar_t* gate, const scalar_t* value, scalar_t* out,
                              int64_t tokens, int64_t hc, int64_t hidden,
                              cudaStream_t stream) {
  const int64_t groups = tokens * hc;
  const unsigned int blocks = static_cast<unsigned int>(groups < 65535 ? groups : 65535);
  constexpr int kElems = RowVecTraits<scalar_t>::kElems;
  const bool vectorized =
      hidden % kElems == 0 && IsAligned16(value) && IsAligned16(out);
  switch (PickThreads(hidden)) {
    case 32:
      Qwen4GateValueKernel<scalar_t, 32><<<blocks, 32, 0, stream>>>(
          gate, value, out, groups, hc, hidden, vectorized);
      break;
    case 64:
      Qwen4GateValueKernel<scalar_t, 64><<<blocks, 64, 0, stream>>>(
          gate, value, out, groups, hc, hidden, vectorized);
      break;
    case 128:
      Qwen4GateValueKernel<scalar_t, 128><<<blocks, 128, 0, stream>>>(
          gate, value, out, groups, hc, hidden, vectorized);
      break;
    default:
      Qwen4GateValueKernel<scalar_t, 256><<<blocks, 256, 0, stream>>>(
          gate, value, out, groups, hc, hidden, vectorized);
      break;
  }
}

template <typename scalar_t>
void LaunchQwen4GateReduceCuda(const scalar_t* key, const scalar_t* query, const scalar_t* value,
                               scalar_t* out, int64_t tokens, int64_t hc, int64_t hidden,
                               float inv_sqrt_hidden, cudaStream_t stream) {
  const int64_t groups = tokens * hc;
  const unsigned int blocks = static_cast<unsigned int>(groups < 65535 ? groups : 65535);
  constexpr int kElems = RowVecTraits<scalar_t>::kElems;
  const bool vectorized = hidden % kElems == 0 && IsAligned16(key) && IsAligned16(query) &&
                          IsAligned16(value) && IsAligned16(out);
  switch (PickThreads(hidden)) {
    case 32:
      Qwen4GateReduceKernel<scalar_t, 32><<<blocks, 32, 0, stream>>>(
          key, query, value, out, groups, hc, hidden, inv_sqrt_hidden, vectorized);
      break;
    case 64:
      Qwen4GateReduceKernel<scalar_t, 64><<<blocks, 64, 0, stream>>>(
          key, query, value, out, groups, hc, hidden, inv_sqrt_hidden, vectorized);
      break;
    case 128:
      Qwen4GateReduceKernel<scalar_t, 128><<<blocks, 128, 0, stream>>>(
          key, query, value, out, groups, hc, hidden, inv_sqrt_hidden, vectorized);
      break;
    default:
      Qwen4GateReduceKernel<scalar_t, 256><<<blocks, 256, 0, stream>>>(
          key, query, value, out, groups, hc, hidden, inv_sqrt_hidden, vectorized);
      break;
  }
}

void CheckGateDtype(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.scalar_type() == at::kFloat || t.scalar_type() == at::kHalf ||
                  t.scalar_type() == at::kBFloat16,
              "tinyops.qwen4_gate: ", name, " has unsupported dtype ", t.scalar_type(),
              " (expected float32, float16 or bfloat16)");
}

void CheckCommon(const torch::Tensor& a, const torch::Tensor& b, const char* name_a,
                 const char* name_b, const char* op_name) {
  TORCH_CHECK(a.is_cpu() || a.is_cuda(), "tinyops.", op_name, ": ", name_a,
              " must be a CPU or CUDA tensor, got device ", a.device());
  TORCH_CHECK(b.device() == a.device(), "tinyops.", op_name, ": ", name_b,
              " must be on the same device as ", name_a);
  TORCH_CHECK(b.scalar_type() == a.scalar_type(), "tinyops.", op_name, ": ", name_b,
              " must have the same dtype as ", name_a);
  TORCH_CHECK(a.is_contiguous(), "tinyops.", op_name, ": ", name_a, " must be contiguous");
  TORCH_CHECK(b.is_contiguous(), "tinyops.", op_name, ": ", name_b, " must be contiguous");
}

}  // namespace

torch::Tensor Qwen4GateValue(const torch::Tensor& gate, const torch::Tensor& value) {
  TORCH_CHECK(gate.is_cpu() || gate.is_cuda(),
              "tinyops.qwen4_gate_value: gate must be a CPU or CUDA tensor, got device ",
              gate.device());
  CheckGateDtype(gate, "gate");
  CheckGateDtype(value, "value");
  CheckCommon(gate, value, "gate", "value", "qwen4_gate_value");
  TORCH_CHECK(gate.dim() == 3 && gate.size(2) == 1,
              "tinyops.qwen4_gate_value: gate must have shape (tokens, hc, 1), got ", gate.sizes());
  TORCH_CHECK(value.dim() == 2,
              "tinyops.qwen4_gate_value: value must have shape (tokens, hidden), got ",
              value.sizes());
  const int64_t tokens = gate.size(0);
  const int64_t hc = gate.size(1);
  const int64_t hidden = value.size(1);
  TORCH_CHECK(value.size(0) == tokens, "tinyops.qwen4_gate_value: value.size(0) (", value.size(0),
              ") must equal gate.size(0) (", tokens, ")");
  TORCH_CHECK(hc > 0, "tinyops.qwen4_gate_value: hc must be > 0, got ", hc);
  TORCH_CHECK(hidden > 0, "tinyops.qwen4_gate_value: hidden must be > 0, got ", hidden);

  torch::Tensor out = torch::empty({tokens, hc, hidden}, value.options());
  if (tokens == 0) {
    return out;
  }

  if (gate.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(gate.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, gate.scalar_type(), "qwen4_gate_value_cuda", [&] {
          if constexpr (!std::is_same_v<scalar_t, double>) {
            LaunchQwen4GateValueCuda<scalar_t>(gate.data_ptr<scalar_t>(),
                                               value.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
                                               tokens, hc, hidden, stream);
          }
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, gate.scalar_type(), "qwen4_gate_value_cpu", [&] {
        Qwen4GateValueCpu<scalar_t>(gate.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(),
                                    out.data_ptr<scalar_t>(), tokens, hc, hidden);
      });
  return out;
}

torch::Tensor Qwen4GateReduce(const torch::Tensor& key, const torch::Tensor& query,
                              const torch::Tensor& value) {
  TORCH_CHECK(key.is_cpu() || key.is_cuda(),
              "tinyops.qwen4_gate_reduce: key must be a CPU or CUDA tensor, got device ",
              key.device());
  CheckGateDtype(key, "key");
  CheckGateDtype(query, "query");
  CheckGateDtype(value, "value");
  CheckCommon(key, query, "key", "query", "qwen4_gate_reduce");
  CheckCommon(key, value, "key", "value", "qwen4_gate_reduce");
  TORCH_CHECK(key.dim() == 3,
              "tinyops.qwen4_gate_reduce: key must have shape (tokens, hc, hidden), got ",
              key.sizes());
  TORCH_CHECK(query.sizes() == key.sizes(),
              "tinyops.qwen4_gate_reduce: query shape ", query.sizes(),
              " must match key shape ", key.sizes());
  TORCH_CHECK(value.dim() == 2,
              "tinyops.qwen4_gate_reduce: value must have shape (tokens, hidden), got ",
              value.sizes());
  const int64_t tokens = key.size(0);
  const int64_t hc = key.size(1);
  const int64_t hidden = key.size(2);
  TORCH_CHECK(value.size(0) == tokens, "tinyops.qwen4_gate_reduce: value.size(0) (",
              value.size(0), ") must equal key.size(0) (", tokens, ")");
  TORCH_CHECK(value.size(1) == hidden, "tinyops.qwen4_gate_reduce: value.size(1) (",
              value.size(1), ") must equal hidden (", hidden, ")");
  TORCH_CHECK(hc > 0, "tinyops.qwen4_gate_reduce: hc must be > 0, got ", hc);
  TORCH_CHECK(hidden > 0, "tinyops.qwen4_gate_reduce: hidden must be > 0, got ", hidden);

  torch::Tensor out = torch::empty_like(key);
  if (tokens == 0) {
    return out;
  }
  const float inv_sqrt_hidden = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hidden)));

  if (key.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(key.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, key.scalar_type(), "qwen4_gate_reduce_cuda", [&] {
          if constexpr (!std::is_same_v<scalar_t, double>) {
            LaunchQwen4GateReduceCuda<scalar_t>(
                key.data_ptr<scalar_t>(), query.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(), tokens, hc, hidden, inv_sqrt_hidden, stream);
          }
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, key.scalar_type(), "qwen4_gate_reduce_cpu", [&] {
        Qwen4GateReduceCpu<scalar_t>(key.data_ptr<scalar_t>(), query.data_ptr<scalar_t>(),
                                     value.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), tokens,
                                     hc, hidden, inv_sqrt_hidden);
      });
  return out;
}

}  // namespace tinyops
