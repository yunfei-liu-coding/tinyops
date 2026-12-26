/*!
 * \file tinyops/ops/causal_conv.cu
 * \brief Depthwise causal Conv1d on token-major (B, S, C) inputs, fused with an
 * activation and split into 3 contiguous output tensors (q / k / v for Qwen3.5
 * GatedDeltaNet):
 *   out[b, t, c] = act(sum_{l=0}^{K-1} weight[c, 0, K-1-l] * x[b, t-l, c])
 * with x[b, t-l, :] = 0 when t - l < 0.
 */
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include <ATen/Dispatch.h>

#include "tinyops/activation.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

int ParseCausalConvActivation(const std::string& activation) {
  TORCH_CHECK(activation == "silu" || activation == "gelu" || activation == "gelu_tanh",
              "tinyops.causal_conv: unsupported activation '", activation,
              "' (expected 'silu', 'gelu' or 'gelu_tanh')");
  if (activation == "silu") {
    return kActSilu;
  }
  if (activation == "gelu") {
    return kActGelu;
  }
  return kActGeluTanh;
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t, int kAct>
void CausalConvCpu(const scalar_t* x, const scalar_t* weight, scalar_t* out0, scalar_t* out1,
                   scalar_t* out2, int64_t batch, int64_t seq, int64_t channels, int64_t kernel,
                   int64_t s0, int64_t s1, int64_t s2) {
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < seq; ++t) {
      const int64_t row = b * seq + t;
      const scalar_t* x_row = x + row * channels;
      for (int64_t c = 0; c < channels; ++c) {
        const scalar_t* wc = weight + c * kernel;
        float acc = 0.0f;
        for (int64_t l = 0; l < kernel; ++l) {
          const int64_t src_t = t - l;
          if (src_t < 0) {
            break;
          }
          const float xv = static_cast<float>(x_row[c - l * channels]);
          const float wv = static_cast<float>(wc[kernel - 1 - l]);
          acc += wv * xv;
        }
        const scalar_t val = static_cast<scalar_t>(ActFloat<kAct>(acc));
        if (c < s0) {
          out0[row * s0 + c] = val;
        } else if (c < s0 + s1) {
          out1[row * s1 + (c - s0)] = val;
        } else {
          out2[row * s2 + (c - s0 - s1)] = val;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: one block per (batch, token) row, threads stride over channels
// ---------------------------------------------------------------------------
template <typename scalar_t, int kAct, int kThreads>
__global__ void CausalConvKernel(const scalar_t* __restrict__ x,
                                 const scalar_t* __restrict__ weight,
                                 scalar_t* __restrict__ out0, scalar_t* __restrict__ out1,
                                 scalar_t* __restrict__ out2, int64_t rows, int64_t seq,
                                 int64_t channels, int64_t kernel, int64_t s0, int64_t s1,
                                 int64_t s2) {
  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t t = row % seq;
    const scalar_t* x_row = x + row * channels;
    for (int64_t c = tid; c < channels; c += kThreads) {
      const scalar_t* wc = weight + c * kernel;
      float acc = 0.0f;
      for (int64_t l = 0; l < kernel; ++l) {
        const int64_t src_t = t - l;
        if (src_t < 0) {
          break;
        }
        const float xv = static_cast<float>(x_row[c - l * channels]);
        const float wv = static_cast<float>(wc[kernel - 1 - l]);
        acc += wv * xv;
      }
      const scalar_t val = static_cast<scalar_t>(ActFloat<kAct>(acc));
      if (c < s0) {
        out0[row * s0 + c] = val;
      } else if (c < s0 + s1) {
        out1[row * s1 + (c - s0)] = val;
      } else {
        out2[row * s2 + (c - s0 - s1)] = val;
      }
    }
  }
}

template <typename scalar_t, int kAct>
void LaunchCausalConvActCuda(const scalar_t* x, const scalar_t* weight, scalar_t* out0,
                             scalar_t* out1, scalar_t* out2, int64_t rows, int64_t seq,
                             int64_t channels, int64_t kernel, int64_t s0, int64_t s1, int64_t s2,
                             cudaStream_t stream) {
  constexpr int64_t kMaxBlocks = 65535;
  const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
  if (channels <= 32) {
    CausalConvKernel<scalar_t, kAct, 32><<<blocks, 32, 0, stream>>>(
        x, weight, out0, out1, out2, rows, seq, channels, kernel, s0, s1, s2);
  } else if (channels <= 64) {
    CausalConvKernel<scalar_t, kAct, 64><<<blocks, 64, 0, stream>>>(
        x, weight, out0, out1, out2, rows, seq, channels, kernel, s0, s1, s2);
  } else if (channels <= 128) {
    CausalConvKernel<scalar_t, kAct, 128><<<blocks, 128, 0, stream>>>(
        x, weight, out0, out1, out2, rows, seq, channels, kernel, s0, s1, s2);
  } else {
    CausalConvKernel<scalar_t, kAct, 256><<<blocks, 256, 0, stream>>>(
        x, weight, out0, out1, out2, rows, seq, channels, kernel, s0, s1, s2);
  }
}

template <typename scalar_t>
void DispatchCausalConvCuda(const scalar_t* x, const scalar_t* weight, scalar_t* out0,
                            scalar_t* out1, scalar_t* out2, int64_t rows, int64_t seq,
                            int64_t channels, int64_t kernel, int64_t s0, int64_t s1, int64_t s2,
                            int act, cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    switch (act) {
      case kActSilu:
        LaunchCausalConvActCuda<scalar_t, kActSilu>(x, weight, out0, out1, out2, rows, seq,
                                                    channels, kernel, s0, s1, s2, stream);
        break;
      case kActGelu:
        LaunchCausalConvActCuda<scalar_t, kActGelu>(x, weight, out0, out1, out2, rows, seq,
                                                    channels, kernel, s0, s1, s2, stream);
        break;
      default:
        LaunchCausalConvActCuda<scalar_t, kActGeluTanh>(x, weight, out0, out1, out2, rows, seq,
                                                        channels, kernel, s0, s1, s2, stream);
        break;
    }
  }
}

template <typename scalar_t>
void DispatchCausalConvCpu(const scalar_t* x, const scalar_t* weight, scalar_t* out0,
                           scalar_t* out1, scalar_t* out2, int64_t batch, int64_t seq,
                           int64_t channels, int64_t kernel, int64_t s0, int64_t s1, int64_t s2,
                           int act) {
  switch (act) {
    case kActSilu:
      CausalConvCpu<scalar_t, kActSilu>(x, weight, out0, out1, out2, batch, seq, channels, kernel,
                                        s0, s1, s2);
      break;
    case kActGelu:
      CausalConvCpu<scalar_t, kActGelu>(x, weight, out0, out1, out2, batch, seq, channels, kernel,
                                        s0, s1, s2);
      break;
    default:
      CausalConvCpu<scalar_t, kActGeluTanh>(x, weight, out0, out1, out2, batch, seq, channels,
                                            kernel, s0, s1, s2);
      break;
  }
}

}  // namespace

std::vector<torch::Tensor> CausalConv(const torch::Tensor& x, const torch::Tensor& weight,
                                      const std::vector<int64_t>& split_sizes,
                                      const std::string& activation) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.causal_conv: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.causal_conv: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.causal_conv: x must be contiguous");
  TORCH_CHECK(x.dim() == 3, "tinyops.causal_conv: x must be 3-D (batch, seq, channels), got ",
              x.sizes());
  TORCH_CHECK(weight.is_contiguous(), "tinyops.causal_conv: weight must be contiguous");
  TORCH_CHECK(weight.device() == x.device(),
              "tinyops.causal_conv: weight must be on the same device as x");
  TORCH_CHECK(weight.scalar_type() == x.scalar_type(),
              "tinyops.causal_conv: weight must have the same dtype as x");
  TORCH_CHECK(weight.dim() == 3,
              "tinyops.causal_conv: weight must be 3-D (channels, 1, kernel), got ",
              weight.sizes());
  const int64_t batch = x.size(0);
  const int64_t seq = x.size(1);
  const int64_t channels = x.size(2);
  TORCH_CHECK(channels > 0, "tinyops.causal_conv: channels must be > 0");
  TORCH_CHECK(weight.size(0) == channels, "tinyops.causal_conv: weight channels ",
              weight.size(0), " does not match x channels ", channels);
  TORCH_CHECK(weight.size(1) == 1,
              "tinyops.causal_conv: depthwise weight groups dimension must be 1, got ",
              weight.size(1));
  const int64_t kernel = weight.size(2);
  TORCH_CHECK(kernel > 0, "tinyops.causal_conv: kernel size must be > 0");
  TORCH_CHECK(split_sizes.size() == 3, "tinyops.causal_conv: split_sizes must have 3 entries, got ",
              split_sizes.size());
  TORCH_CHECK(split_sizes[0] >= 0 && split_sizes[1] >= 0 && split_sizes[2] >= 0,
              "tinyops.causal_conv: split_sizes entries must be non-negative");
  TORCH_CHECK(split_sizes[0] + split_sizes[1] + split_sizes[2] == channels,
              "tinyops.causal_conv: split_sizes must sum to channels ", channels, ", got ",
              split_sizes[0], " + ", split_sizes[1], " + ", split_sizes[2]);
  const int act = ParseCausalConvActivation(activation);

  const int64_t s0 = split_sizes[0];
  const int64_t s1 = split_sizes[1];
  const int64_t s2 = split_sizes[2];
  const auto options = x.options();
  std::vector<torch::Tensor> outputs = {
      torch::empty({batch, seq, s0}, options),
      torch::empty({batch, seq, s1}, options),
      torch::empty({batch, seq, s2}, options),
  };
  const int64_t rows = batch * seq;
  if (rows == 0) {
    return outputs;
  }

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "causal_conv_cuda",
                                    [&] {
                                      DispatchCausalConvCuda<scalar_t>(
                                          x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                          outputs[0].data_ptr<scalar_t>(),
                                          outputs[1].data_ptr<scalar_t>(),
                                          outputs[2].data_ptr<scalar_t>(), rows, seq, channels,
                                          kernel, s0, s1, s2, act, stream);
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return outputs;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "causal_conv_cpu", [&] {
    DispatchCausalConvCpu<scalar_t>(x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                    outputs[0].data_ptr<scalar_t>(),
                                    outputs[1].data_ptr<scalar_t>(),
                                    outputs[2].data_ptr<scalar_t>(), batch, seq, channels, kernel,
                                    s0, s1, s2, act);
  });
  return outputs;
}

}  // namespace tinyops
