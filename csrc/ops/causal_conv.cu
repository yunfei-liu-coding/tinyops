/*!
 * \file tinyops/ops/causal_conv.cu
 * \brief Depthwise causal Conv1d fused with an activation and a 3-way split
 * (q / k / v for Qwen3.5 GatedDeltaNet):
 *   out[b, t, c] = act(sum_{l=0}^{K-1} weight[c, 0, K-1-l] * x[b, t-l, c])
 * with x[b, t-l, :] = 0 when t - l < 0.
 *
 * Three execution modes:
 *   - padded prefill: x (B, S, C) -> three (B, S, s_i) tensors.
 *   - ragged prefill: x (T, C) + cu_seqlens (B + 1,) -> three (T, s_i) tensors;
 *     the convolution history resets at every sequence boundary.
 *   - decode / incremental: x (B, C) (or (B, 1, C)) with an in-place conv state
 *     (num_slots, C, K - 1) holding the last K - 1 inputs per channel; returns
 *     three (B, s_i) tensors and updates the state slots in place.
 */
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <ATen/Dispatch.h>

#include "tinyops/activation.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

int ParseCausalConvActivation(const std::string& activation, const char* op_name) {
  TORCH_CHECK(activation == "silu" || activation == "gelu" || activation == "gelu_tanh",
              "tinyops.", op_name, ": unsupported activation '", activation,
              "' (expected 'silu', 'gelu' or 'gelu_tanh')");
  if (activation == "silu") {
    return kActSilu;
  }
  if (activation == "gelu") {
    return kActGelu;
  }
  return kActGeluTanh;
}

__device__ __forceinline__ int64_t LoadDeviceIndex(const void* p, bool is64, int64_t i) {
  if (is64) {
    return static_cast<const int64_t*>(p)[i];
  }
  return static_cast<const int32_t*>(p)[i];
}

inline int64_t ReadHostIndex(const void* p, bool is64, int64_t i) {
  if (is64) {
    return static_cast<const int64_t*>(p)[i];
  }
  return static_cast<const int32_t*>(p)[i];
}

// ---------------------------------------------------------------------------
// CPU: padded prefill
// ---------------------------------------------------------------------------
template <typename scalar_t, int kAct>
void CausalConvCpu(const scalar_t* x, const scalar_t* weight, scalar_t* out0, scalar_t* out1,
                   scalar_t* out2, int64_t batch, int64_t seq, int64_t channels, int64_t kernel,
                   int64_t dilation, int64_t s0, int64_t s1, int64_t s2) {
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < seq; ++t) {
      const int64_t row = b * seq + t;
      const scalar_t* x_row = x + row * channels;
      for (int64_t c = 0; c < channels; ++c) {
        const scalar_t* wc = weight + c * kernel;
        float acc = 0.0f;
        for (int64_t l = 0; l < kernel; ++l) {
          const int64_t src_t = t - l * dilation;
          if (src_t < 0) {
            break;
          }
          const float xv = static_cast<float>(x_row[c - l * dilation * channels]);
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
// CPU: ragged prefill (cu_seqlens segments reset the convolution history)
// ---------------------------------------------------------------------------
template <typename scalar_t, int kAct>
void CausalConvRaggedCpu(const scalar_t* x, const scalar_t* weight, const void* cu, bool cu_is64,
                         scalar_t* out0, scalar_t* out1, scalar_t* out2, int64_t num_seqs,
                         int64_t channels, int64_t kernel, int64_t dilation, int64_t s0, int64_t s1,
                         int64_t s2) {
  for (int64_t b = 0; b < num_seqs; ++b) {
    const int64_t start = ReadHostIndex(cu, cu_is64, b);
    const int64_t end = ReadHostIndex(cu, cu_is64, b + 1);
    for (int64_t row = start; row < end; ++row) {
      const int64_t t = row - start;
      const scalar_t* x_row = x + row * channels;
      for (int64_t c = 0; c < channels; ++c) {
        const scalar_t* wc = weight + c * kernel;
        float acc = 0.0f;
        for (int64_t l = 0; l < kernel; ++l) {
          const int64_t src_t = t - l * dilation;
          if (src_t < 0) {
            break;
          }
          const float xv = static_cast<float>(x_row[c - l * dilation * channels]);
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
// CUDA: padded prefill, one block per (batch, token) row
// ---------------------------------------------------------------------------
template <typename scalar_t, int kAct, int kThreads>
__global__ void CausalConvKernel(const scalar_t* __restrict__ x,
                                 const scalar_t* __restrict__ weight,
                                 scalar_t* __restrict__ out0, scalar_t* __restrict__ out1,
                                 scalar_t* __restrict__ out2, int64_t rows, int64_t seq,
                                 int64_t channels, int64_t kernel, int64_t dilation, int64_t s0,
                                 int64_t s1, int64_t s2) {
  const int tid = threadIdx.x;
  // blockIdx.x is the token row and blockIdx.y a kThreads-wide channel chunk
  // so small batches still spread the channel work across SMs.
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int64_t chunk_start = static_cast<int64_t>(blockIdx.y) * kThreads;
  const int64_t chunk_end = (chunk_start + kThreads) < channels ? (chunk_start + kThreads)
                                                                 : channels;
  const int64_t t = row % seq;
  const scalar_t* x_row = x + row * channels;
  for (int64_t c = chunk_start + tid; c < chunk_end; c += kThreads) {
    const scalar_t* wc = weight + c * kernel;
    float acc = 0.0f;
    for (int64_t l = 0; l < kernel; ++l) {
      const int64_t src_t = t - l * dilation;
      if (src_t < 0) {
        break;
      }
      const float xv = static_cast<float>(x_row[c - l * dilation * channels]);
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

// ---------------------------------------------------------------------------
// CUDA: ragged prefill, one block per token row; the owning sequence is found
// by binary search over cu_seqlens so no host sync is needed.
// ---------------------------------------------------------------------------
template <typename scalar_t, int kAct, int kThreads>
__global__ void CausalConvRaggedKernel(const scalar_t* __restrict__ x,
                                       const scalar_t* __restrict__ weight,
                                       const void* __restrict__ cu, bool cu_is64,
                                       int64_t num_seqs, scalar_t* __restrict__ out0,
                                       scalar_t* __restrict__ out1, scalar_t* __restrict__ out2,
                                       int64_t rows, int64_t channels, int64_t kernel,
                                       int64_t dilation, int64_t s0, int64_t s1, int64_t s2) {
  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    // Find the sequence b with cu[b] <= row < cu[b + 1].
    int64_t lo = 0;
    int64_t hi = num_seqs;
    while (lo < hi) {
      const int64_t mid = (lo + hi) >> 1;
      if (LoadDeviceIndex(cu, cu_is64, mid + 1) <= row) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    if (lo >= num_seqs) {
      continue;  // row >= cu_seqlens[-1]
    }
    const int64_t t = row - LoadDeviceIndex(cu, cu_is64, lo);
    const scalar_t* x_row = x + row * channels;
    for (int64_t c = tid; c < channels; c += kThreads) {
      const scalar_t* wc = weight + c * kernel;
      float acc = 0.0f;
      for (int64_t l = 0; l < kernel; ++l) {
        const int64_t src_t = t - l * dilation;
        if (src_t < 0) {
          break;
        }
        const float xv = static_cast<float>(x_row[c - l * dilation * channels]);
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
                             int64_t channels, int64_t kernel, int64_t dilation, int64_t s0,
                             int64_t s1, int64_t s2, cudaStream_t stream) {
  if (rows <= 0 || channels <= 0) {
    return;
  }
  const int64_t threads_needed =
      channels <= 32 ? 32 : (channels <= 64 ? 64 : (channels <= 128 ? 128 : 256));
  const int64_t chunks = (channels + threads_needed - 1) / threads_needed;
  const dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>(chunks));
  if (channels <= 32) {
    CausalConvKernel<scalar_t, kAct, 32><<<grid, 32, 0, stream>>>(
        x, weight, out0, out1, out2, rows, seq, channels, kernel, dilation, s0, s1, s2);
  } else if (channels <= 64) {
    CausalConvKernel<scalar_t, kAct, 64><<<grid, 64, 0, stream>>>(
        x, weight, out0, out1, out2, rows, seq, channels, kernel, dilation, s0, s1, s2);
  } else if (channels <= 128) {
    CausalConvKernel<scalar_t, kAct, 128><<<grid, 128, 0, stream>>>(
        x, weight, out0, out1, out2, rows, seq, channels, kernel, dilation, s0, s1, s2);
  } else {
    CausalConvKernel<scalar_t, kAct, 256><<<grid, 256, 0, stream>>>(
        x, weight, out0, out1, out2, rows, seq, channels, kernel, dilation, s0, s1, s2);
  }
}

template <typename scalar_t, int kAct>
void LaunchCausalConvRaggedActCuda(const scalar_t* x, const scalar_t* weight, const void* cu,
                                   bool cu_is64, int64_t num_seqs, scalar_t* out0,
                                   scalar_t* out1, scalar_t* out2, int64_t rows, int64_t channels,
                                   int64_t kernel, int64_t dilation, int64_t s0, int64_t s1,
                                   int64_t s2, cudaStream_t stream) {
  constexpr int64_t kMaxBlocks = 65535;
  const unsigned int blocks = static_cast<unsigned int>(rows < kMaxBlocks ? rows : kMaxBlocks);
  if (channels <= 32) {
    CausalConvRaggedKernel<scalar_t, kAct, 32><<<blocks, 32, 0, stream>>>(
        x, weight, cu, cu_is64, num_seqs, out0, out1, out2, rows, channels, kernel, dilation, s0,
        s1, s2);
  } else if (channels <= 64) {
    CausalConvRaggedKernel<scalar_t, kAct, 64><<<blocks, 64, 0, stream>>>(
        x, weight, cu, cu_is64, num_seqs, out0, out1, out2, rows, channels, kernel, dilation, s0,
        s1, s2);
  } else if (channels <= 128) {
    CausalConvRaggedKernel<scalar_t, kAct, 128><<<blocks, 128, 0, stream>>>(
        x, weight, cu, cu_is64, num_seqs, out0, out1, out2, rows, channels, kernel, dilation, s0,
        s1, s2);
  } else {
    CausalConvRaggedKernel<scalar_t, kAct, 256><<<blocks, 256, 0, stream>>>(
        x, weight, cu, cu_is64, num_seqs, out0, out1, out2, rows, channels, kernel, dilation, s0,
        s1, s2);
  }
}

template <typename scalar_t>
void DispatchCausalConvCuda(const scalar_t* x, const scalar_t* weight, scalar_t* out0,
                            scalar_t* out1, scalar_t* out2, int64_t rows, int64_t seq,
                            int64_t channels, int64_t kernel, int64_t dilation, int64_t s0,
                            int64_t s1, int64_t s2, int act, cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    switch (act) {
      case kActSilu:
        LaunchCausalConvActCuda<scalar_t, kActSilu>(x, weight, out0, out1, out2, rows, seq,
                                                    channels, kernel, dilation, s0, s1, s2, stream);
        break;
      case kActGelu:
        LaunchCausalConvActCuda<scalar_t, kActGelu>(x, weight, out0, out1, out2, rows, seq,
                                                    channels, kernel, dilation, s0, s1, s2, stream);
        break;
      default:
        LaunchCausalConvActCuda<scalar_t, kActGeluTanh>(x, weight, out0, out1, out2, rows, seq,
                                                        channels, kernel, dilation, s0, s1, s2,
                                                        stream);
        break;
    }
  }
}

template <typename scalar_t>
void DispatchCausalConvRaggedCuda(const scalar_t* x, const scalar_t* weight, const void* cu,
                                  bool cu_is64, int64_t num_seqs, scalar_t* out0,
                                  scalar_t* out1, scalar_t* out2, int64_t rows, int64_t channels,
                                  int64_t kernel, int64_t dilation, int64_t s0, int64_t s1,
                                  int64_t s2, int act, cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    switch (act) {
      case kActSilu:
        LaunchCausalConvRaggedActCuda<scalar_t, kActSilu>(
            x, weight, cu, cu_is64, num_seqs, out0, out1, out2, rows, channels, kernel, dilation,
            s0, s1, s2, stream);
        break;
      case kActGelu:
        LaunchCausalConvRaggedActCuda<scalar_t, kActGelu>(
            x, weight, cu, cu_is64, num_seqs, out0, out1, out2, rows, channels, kernel, dilation,
            s0, s1, s2, stream);
        break;
      default:
        LaunchCausalConvRaggedActCuda<scalar_t, kActGeluTanh>(
            x, weight, cu, cu_is64, num_seqs, out0, out1, out2, rows, channels, kernel, dilation,
            s0, s1, s2, stream);
        break;
    }
  }
}

template <typename scalar_t>
void DispatchCausalConvCpu(const scalar_t* x, const scalar_t* weight, scalar_t* out0,
                           scalar_t* out1, scalar_t* out2, int64_t batch, int64_t seq,
                           int64_t channels, int64_t kernel, int64_t dilation, int64_t s0,
                           int64_t s1, int64_t s2, int act) {
  switch (act) {
    case kActSilu:
      CausalConvCpu<scalar_t, kActSilu>(x, weight, out0, out1, out2, batch, seq, channels, kernel,
                                        dilation, s0, s1, s2);
      break;
    case kActGelu:
      CausalConvCpu<scalar_t, kActGelu>(x, weight, out0, out1, out2, batch, seq, channels, kernel,
                                        dilation, s0, s1, s2);
      break;
    default:
      CausalConvCpu<scalar_t, kActGeluTanh>(x, weight, out0, out1, out2, batch, seq, channels,
                                            kernel, dilation, s0, s1, s2);
      break;
  }
}

template <typename scalar_t>
void DispatchCausalConvRaggedCpu(const scalar_t* x, const scalar_t* weight, const void* cu,
                                 bool cu_is64, scalar_t* out0, scalar_t* out1, scalar_t* out2,
                                 int64_t num_seqs, int64_t channels, int64_t kernel,
                                 int64_t dilation, int64_t s0, int64_t s1, int64_t s2, int act) {
  switch (act) {
    case kActSilu:
      CausalConvRaggedCpu<scalar_t, kActSilu>(x, weight, cu, cu_is64, out0, out1, out2, num_seqs,
                                              channels, kernel, dilation, s0, s1, s2);
      break;
    case kActGelu:
      CausalConvRaggedCpu<scalar_t, kActGelu>(x, weight, cu, cu_is64, out0, out1, out2, num_seqs,
                                              channels, kernel, dilation, s0, s1, s2);
      break;
    default:
      CausalConvRaggedCpu<scalar_t, kActGeluTanh>(x, weight, cu, cu_is64, out0, out1, out2,
                                                  num_seqs, channels, kernel, dilation, s0, s1, s2);
      break;
  }
}

// ---------------------------------------------------------------------------
// CPU: decode / incremental single-token update with in-place conv state
// ---------------------------------------------------------------------------
template <typename scalar_t, int kAct>
void CausalConvDecodeCpu(const scalar_t* x, scalar_t* state, const scalar_t* weight,
                         const void* state_indices, bool idx_is64, bool has_idx,
                         scalar_t* out0, scalar_t* out1, scalar_t* out2, int64_t batch,
                         int64_t channels, int64_t kernel, int64_t dilation, int64_t num_slots,
                         int64_t s0, int64_t s1, int64_t s2) {
  const int64_t state_len = (kernel - 1) * dilation;
  for (int64_t b = 0; b < batch; ++b) {
    const int64_t slot = has_idx ? ReadHostIndex(state_indices, idx_is64, b) : b;
    TORCH_CHECK(slot >= 0 && slot < num_slots, "tinyops.causal_conv_decode: state index ", slot,
                " out of range [0, ", num_slots, ")");
    const scalar_t* x_row = x + b * channels;
    for (int64_t c = 0; c < channels; ++c) {
      const scalar_t* wc = weight + c * kernel;
      float acc = 0.0f;
      scalar_t* st = state_len > 0 ? state + (slot * channels + c) * state_len : nullptr;
      for (int64_t l = 0; l < kernel - 1; ++l) {
        acc += static_cast<float>(wc[l]) * static_cast<float>(st[l * dilation]);
      }
      acc += static_cast<float>(wc[kernel - 1]) * static_cast<float>(x_row[c]);
      const scalar_t val = static_cast<scalar_t>(ActFloat<kAct>(acc));
      if (state_len > 0) {
        for (int64_t j = 0; j + 1 < state_len; ++j) {
          st[j] = st[j + 1];
        }
        st[state_len - 1] = x_row[c];
      }
      if (c < s0) {
        out0[b * s0 + c] = val;
      } else if (c < s0 + s1) {
        out1[b * s1 + (c - s0)] = val;
      } else {
        out2[b * s2 + (c - s0 - s1)] = val;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: decode / incremental single-token update with in-place conv state
// ---------------------------------------------------------------------------
template <typename scalar_t, int kAct, int kThreads>
__global__ void CausalConvDecodeKernel(const scalar_t* __restrict__ x,
                                       scalar_t* __restrict__ state,
                                       const scalar_t* __restrict__ weight,
                                       const void* __restrict__ state_indices, bool idx_is64,
                                       scalar_t* __restrict__ out0, scalar_t* __restrict__ out1,
                                       scalar_t* __restrict__ out2, int64_t batch,
                                       int64_t channels, int64_t kernel, int64_t dilation,
                                       int64_t s0, int64_t s1, int64_t s2) {
  const int tid = threadIdx.x;
  const int64_t state_len = (kernel - 1) * dilation;
  // One block per (batch, channel chunk): decode has batch = 1, so the grid
  // must spread the channels over SMs instead of running on a single block.
  const int64_t num_chunks = (channels + kThreads - 1) / kThreads;
  const int64_t total_work = batch * num_chunks;
  for (int64_t wi = blockIdx.x; wi < total_work; wi += gridDim.x) {
    const int64_t b = wi / num_chunks;
    const int64_t chunk = wi - b * num_chunks;
    const int64_t slot =
        (state_indices != nullptr) ? LoadDeviceIndex(state_indices, idx_is64, b) : b;
    const scalar_t* x_row = x + b * channels;
    const int64_t c_end = (chunk + 1) * kThreads < channels ? (chunk + 1) * kThreads : channels;
    for (int64_t c = chunk * kThreads + tid; c < c_end; c += kThreads) {
      const scalar_t* wc = weight + c * kernel;
      float acc = 0.0f;
      scalar_t* st = state_len > 0 ? state + (slot * channels + c) * state_len : nullptr;
      for (int64_t l = 0; l < kernel - 1; ++l) {
        acc += static_cast<float>(wc[l]) * static_cast<float>(st[l * dilation]);
      }
      const scalar_t xv = x_row[c];
      acc += static_cast<float>(wc[kernel - 1]) * static_cast<float>(xv);
      const scalar_t val = static_cast<scalar_t>(ActFloat<kAct>(acc));
      if (state_len > 0) {
        for (int64_t j = 0; j + 1 < state_len; ++j) {
          st[j] = st[j + 1];
        }
        st[state_len - 1] = xv;
      }
      if (c < s0) {
        out0[b * s0 + c] = val;
      } else if (c < s0 + s1) {
        out1[b * s1 + (c - s0)] = val;
      } else {
        out2[b * s2 + (c - s0 - s1)] = val;
      }
    }
  }
}

template <typename scalar_t, int kAct>
void LaunchCausalConvDecodeActCuda(const scalar_t* x, scalar_t* state, const scalar_t* weight,
                                   const void* state_indices, bool idx_is64, scalar_t* out0,
                                   scalar_t* out1, scalar_t* out2, int64_t batch, int64_t channels,
                                   int64_t kernel, int64_t dilation, int64_t s0, int64_t s1,
                                   int64_t s2, cudaStream_t stream) {
  constexpr int64_t kMaxBlocks = 65535;
  const int64_t threads_needed = channels <= 32 ? 32 : (channels <= 64 ? 64 : (channels <= 128 ? 128 : 256));
  const int64_t chunks = (channels + threads_needed - 1) / threads_needed;
  const int64_t work = batch * chunks;
  const unsigned int blocks = static_cast<unsigned int>(work < kMaxBlocks ? work : kMaxBlocks);
  if (channels <= 32) {
    CausalConvDecodeKernel<scalar_t, kAct, 32><<<blocks, 32, 0, stream>>>(
        x, state, weight, state_indices, idx_is64, out0, out1, out2, batch, channels, kernel,
        dilation, s0, s1, s2);
  } else if (channels <= 64) {
    CausalConvDecodeKernel<scalar_t, kAct, 64><<<blocks, 64, 0, stream>>>(
        x, state, weight, state_indices, idx_is64, out0, out1, out2, batch, channels, kernel,
        dilation, s0, s1, s2);
  } else if (channels <= 128) {
    CausalConvDecodeKernel<scalar_t, kAct, 128><<<blocks, 128, 0, stream>>>(
        x, state, weight, state_indices, idx_is64, out0, out1, out2, batch, channels, kernel,
        dilation, s0, s1, s2);
  } else {
    CausalConvDecodeKernel<scalar_t, kAct, 256><<<blocks, 256, 0, stream>>>(
        x, state, weight, state_indices, idx_is64, out0, out1, out2, batch, channels, kernel,
        dilation, s0, s1, s2);
  }
}

template <typename scalar_t>
void DispatchCausalConvDecodeCuda(const scalar_t* x, scalar_t* state, const scalar_t* weight,
                                  const void* state_indices, bool idx_is64, scalar_t* out0,
                                  scalar_t* out1, scalar_t* out2, int64_t batch, int64_t channels,
                                  int64_t kernel, int64_t dilation, int64_t s0, int64_t s1,
                                  int64_t s2, int act, cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    switch (act) {
      case kActSilu:
        LaunchCausalConvDecodeActCuda<scalar_t, kActSilu>(
            x, state, weight, state_indices, idx_is64, out0, out1, out2, batch, channels, kernel,
            dilation, s0, s1, s2, stream);
        break;
      case kActGelu:
        LaunchCausalConvDecodeActCuda<scalar_t, kActGelu>(
            x, state, weight, state_indices, idx_is64, out0, out1, out2, batch, channels, kernel,
            dilation, s0, s1, s2, stream);
        break;
      default:
        LaunchCausalConvDecodeActCuda<scalar_t, kActGeluTanh>(
            x, state, weight, state_indices, idx_is64, out0, out1, out2, batch, channels, kernel,
            dilation, s0, s1, s2, stream);
        break;
    }
  }
}

template <typename scalar_t>
void DispatchCausalConvDecodeCpu(const scalar_t* x, scalar_t* state, const scalar_t* weight,
                                 const void* state_indices, bool idx_is64, bool has_idx,
                                 scalar_t* out0, scalar_t* out1, scalar_t* out2, int64_t batch,
                                 int64_t channels, int64_t kernel, int64_t dilation,
                                 int64_t num_slots, int64_t s0, int64_t s1, int64_t s2, int act) {
  switch (act) {
    case kActSilu:
      CausalConvDecodeCpu<scalar_t, kActSilu>(x, state, weight, state_indices, idx_is64, has_idx,
                                              out0, out1, out2, batch, channels, kernel, dilation,
                                              num_slots, s0, s1, s2);
      break;
    case kActGelu:
      CausalConvDecodeCpu<scalar_t, kActGelu>(x, state, weight, state_indices, idx_is64, has_idx,
                                              out0, out1, out2, batch, channels, kernel, dilation,
                                              num_slots, s0, s1, s2);
      break;
    default:
      CausalConvDecodeCpu<scalar_t, kActGeluTanh>(x, state, weight, state_indices, idx_is64,
                                                  has_idx, out0, out1, out2, batch, channels,
                                                  kernel, dilation, num_slots, s0, s1, s2);
      break;
  }
}

void ValidateCausalConvWeight(const torch::Tensor& x, const torch::Tensor& weight,
                              const std::vector<int64_t>& split_sizes, const char* op_name,
                              int64_t channels, int64_t& kernel, int64_t& s0, int64_t& s1,
                              int64_t& s2) {
  TORCH_CHECK(weight.is_contiguous(), "tinyops.", op_name, ": weight must be contiguous");
  TORCH_CHECK(weight.device() == x.device(), "tinyops.", op_name,
              ": weight must be on the same device as x");
  TORCH_CHECK(weight.scalar_type() == x.scalar_type(), "tinyops.", op_name,
              ": weight must have the same dtype as x");
  TORCH_CHECK(weight.dim() == 3, "tinyops.", op_name,
              ": weight must be 3-D (channels, 1, kernel), got ", weight.sizes());
  TORCH_CHECK(weight.size(0) == channels, "tinyops.", op_name, ": weight channels ", weight.size(0),
              " does not match x channels ", channels);
  TORCH_CHECK(weight.size(1) == 1, "tinyops.", op_name,
              ": depthwise weight groups dimension must be 1, got ", weight.size(1));
  kernel = weight.size(2);
  TORCH_CHECK(kernel > 0, "tinyops.", op_name, ": kernel size must be > 0");
  TORCH_CHECK(split_sizes.size() == 3, "tinyops.", op_name,
              ": split_sizes must have 3 entries, got ", split_sizes.size());
  TORCH_CHECK(split_sizes[0] >= 0 && split_sizes[1] >= 0 && split_sizes[2] >= 0, "tinyops.", op_name,
              ": split_sizes entries must be non-negative");
  TORCH_CHECK(split_sizes[0] + split_sizes[1] + split_sizes[2] == channels, "tinyops.", op_name,
              ": split_sizes must sum to channels ", channels, ", got ", split_sizes[0], " + ",
              split_sizes[1], " + ", split_sizes[2]);
  s0 = split_sizes[0];
  s1 = split_sizes[1];
  s2 = split_sizes[2];
}

}  // namespace

std::vector<torch::Tensor> CausalConv(const torch::Tensor& x, const torch::Tensor& weight,
                                      const std::vector<int64_t>& split_sizes,
                                      const std::string& activation,
                                      const std::optional<torch::Tensor>& cu_seqlens,
                                      int64_t dilation) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.causal_conv: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.causal_conv: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.causal_conv: x must be contiguous");

  const bool ragged = cu_seqlens.has_value();
  int64_t batch = 0;
  int64_t seq = 0;
  int64_t channels = 0;
  int64_t rows = 0;
  if (ragged) {
    const torch::Tensor& cu = *cu_seqlens;
    TORCH_CHECK(x.dim() == 2, "tinyops.causal_conv: x must be 2-D (total_tokens, channels) when "
                              "cu_seqlens is provided, got ", x.sizes());
    TORCH_CHECK(cu.device() == x.device(),
                "tinyops.causal_conv: cu_seqlens must be on the same device as x");
    TORCH_CHECK(cu.scalar_type() == at::kInt || cu.scalar_type() == at::kLong,
                "tinyops.causal_conv: cu_seqlens must be int32 or int64, got ", cu.scalar_type());
    TORCH_CHECK(cu.is_contiguous(), "tinyops.causal_conv: cu_seqlens must be contiguous");
    TORCH_CHECK(cu.dim() == 1 && cu.numel() >= 2, "tinyops.causal_conv: cu_seqlens must be 1-D "
                                                   "(batch + 1,) with batch >= 1, got ",
                cu.sizes());
    batch = cu.numel() - 1;
    rows = x.size(0);
    channels = x.size(1);
  } else {
    TORCH_CHECK(x.dim() == 3, "tinyops.causal_conv: x must be 3-D (batch, seq, channels), got ",
                x.sizes());
    batch = x.size(0);
    seq = x.size(1);
    channels = x.size(2);
    rows = batch * seq;
  }
  TORCH_CHECK(channels > 0, "tinyops.causal_conv: channels must be > 0");

  int64_t kernel = 0;
  int64_t s0 = 0;
  int64_t s1 = 0;
  int64_t s2 = 0;
  ValidateCausalConvWeight(x, weight, split_sizes, "causal_conv", channels, kernel, s0, s1, s2);
  TORCH_CHECK(dilation > 0, "tinyops.causal_conv: dilation must be > 0, got ", dilation);
  const int act = ParseCausalConvActivation(activation, "causal_conv");

  const auto options = x.options();
  std::vector<torch::Tensor> outputs;
  if (ragged) {
    outputs = {
        torch::empty({rows, s0}, options),
        torch::empty({rows, s1}, options),
        torch::empty({rows, s2}, options),
    };
  } else {
    outputs = {
        torch::empty({batch, seq, s0}, options),
        torch::empty({batch, seq, s1}, options),
        torch::empty({batch, seq, s2}, options),
    };
  }
  if (rows == 0) {
    return outputs;
  }

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (ragged) {
      const torch::Tensor& cu = *cu_seqlens;
      const bool cu_is64 = cu.scalar_type() == at::kLong;
      const void* cu_ptr = cu.data_ptr();
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                      "causal_conv_cuda", [&] {
                                        DispatchCausalConvRaggedCuda<scalar_t>(
                                            x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                            cu_ptr, cu_is64, batch,
                                            outputs[0].data_ptr<scalar_t>(),
                                            outputs[1].data_ptr<scalar_t>(),
                                            outputs[2].data_ptr<scalar_t>(), rows, channels,
                                            kernel, dilation, s0, s1, s2, act, stream);
                                      });
    } else {
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                      "causal_conv_cuda", [&] {
                                        DispatchCausalConvCuda<scalar_t>(
                                            x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                            outputs[0].data_ptr<scalar_t>(),
                                            outputs[1].data_ptr<scalar_t>(),
                                            outputs[2].data_ptr<scalar_t>(), rows, seq, channels,
                                            kernel, dilation, s0, s1, s2, act, stream);
                                      });
    }
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return outputs;
  }

  if (ragged) {
    const torch::Tensor& cu = *cu_seqlens;
    const bool cu_is64 = cu.scalar_type() == at::kLong;
    const void* cu_ptr = cu.data_ptr();
    TORCH_CHECK(ReadHostIndex(cu_ptr, cu_is64, 0) == 0,
                "tinyops.causal_conv: cu_seqlens[0] must be 0, got ",
                ReadHostIndex(cu_ptr, cu_is64, 0));
    for (int64_t b = 1; b <= batch; ++b) {
      TORCH_CHECK(ReadHostIndex(cu_ptr, cu_is64, b) >= ReadHostIndex(cu_ptr, cu_is64, b - 1),
                  "tinyops.causal_conv: cu_seqlens must be non-decreasing");
    }
    TORCH_CHECK(ReadHostIndex(cu_ptr, cu_is64, batch) == rows,
                "tinyops.causal_conv: cu_seqlens[-1] must equal total tokens ", rows, ", got ",
                ReadHostIndex(cu_ptr, cu_is64, batch));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                    "causal_conv_cpu", [&] {
                                      DispatchCausalConvRaggedCpu<scalar_t>(
                                          x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                          cu_ptr, cu_is64, outputs[0].data_ptr<scalar_t>(),
                                          outputs[1].data_ptr<scalar_t>(),
                                          outputs[2].data_ptr<scalar_t>(), batch, channels, kernel,
                                          dilation, s0, s1, s2, act);
                                    });
    return outputs;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "causal_conv_cpu",
                                  [&] {
                                    DispatchCausalConvCpu<scalar_t>(
                                        x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
                                        outputs[0].data_ptr<scalar_t>(),
                                        outputs[1].data_ptr<scalar_t>(),
                                        outputs[2].data_ptr<scalar_t>(), batch, seq, channels,
                                        kernel, dilation, s0, s1, s2, act);
                                  });
  return outputs;
}

std::vector<torch::Tensor> CausalConvDecode(const torch::Tensor& x,
                                            const torch::Tensor& conv_state,
                                            const torch::Tensor& weight,
                                            const std::vector<int64_t>& split_sizes,
                                            const std::string& activation,
                                            const std::optional<torch::Tensor>& state_indices,
                                            int64_t dilation) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.causal_conv_decode: expected a CPU or CUDA tensor, got device ",
              x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.causal_conv_decode: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.causal_conv_decode: x must be contiguous");
  bool is_3d = false;
  if (x.dim() == 3) {
    TORCH_CHECK(x.size(1) == 1, "tinyops.causal_conv_decode: x must be (batch, channels) or "
                                "(batch, 1, channels), got ", x.sizes());
    is_3d = true;
  } else {
    TORCH_CHECK(x.dim() == 2, "tinyops.causal_conv_decode: x must be (batch, channels) or "
                              "(batch, 1, channels), got ", x.sizes());
  }
  const int64_t batch = x.size(0);
  const int64_t channels = x.size(is_3d ? 2 : 1);
  TORCH_CHECK(channels > 0, "tinyops.causal_conv_decode: channels must be > 0");

  int64_t kernel = 0;
  int64_t s0 = 0;
  int64_t s1 = 0;
  int64_t s2 = 0;
  ValidateCausalConvWeight(x, weight, split_sizes, "causal_conv_decode", channels, kernel, s0, s1,
                           s2);
  TORCH_CHECK(dilation > 0, "tinyops.causal_conv_decode: dilation must be > 0, got ", dilation);
  const int act = ParseCausalConvActivation(activation, "causal_conv_decode");

  TORCH_CHECK(conv_state.is_contiguous(),
              "tinyops.causal_conv_decode: conv_state must be contiguous");
  TORCH_CHECK(conv_state.device() == x.device(),
              "tinyops.causal_conv_decode: conv_state must be on the same device as x");
  TORCH_CHECK(conv_state.scalar_type() == x.scalar_type(),
              "tinyops.causal_conv_decode: conv_state must have the same dtype as x");
  TORCH_CHECK(conv_state.dim() == 3, "tinyops.causal_conv_decode: conv_state must be 3-D "
                                     "(num_slots, channels, (kernel - 1) * dilation), got ",
              conv_state.sizes());
  TORCH_CHECK(conv_state.size(1) == channels, "tinyops.causal_conv_decode: conv_state channels ",
              conv_state.size(1), " does not match x channels ", channels);
  const int64_t state_len = (kernel - 1) * dilation;
  TORCH_CHECK(conv_state.size(2) == state_len,
              "tinyops.causal_conv_decode: conv_state state length ", conv_state.size(2),
              " does not match (kernel - 1) * dilation = ", state_len);
  const int64_t num_slots = conv_state.size(0);

  const bool has_idx = state_indices.has_value();
  bool idx_is64 = false;
  const void* idx_ptr = nullptr;
  if (has_idx) {
    const torch::Tensor& idx = *state_indices;
    TORCH_CHECK(idx.device() == x.device(),
                "tinyops.causal_conv_decode: state_indices must be on the same device as x");
    TORCH_CHECK(idx.scalar_type() == at::kInt || idx.scalar_type() == at::kLong,
                "tinyops.causal_conv_decode: state_indices must be int32 or int64, got ",
                idx.scalar_type());
    TORCH_CHECK(idx.is_contiguous(),
                "tinyops.causal_conv_decode: state_indices must be contiguous");
    TORCH_CHECK(idx.dim() == 1 && idx.size(0) == batch,
                "tinyops.causal_conv_decode: state_indices must be 1-D (batch,) with batch=",
                batch, ", got ", idx.sizes());
    idx_is64 = idx.scalar_type() == at::kLong;
    idx_ptr = idx.data_ptr();
  } else {
    TORCH_CHECK(num_slots >= batch, "tinyops.causal_conv_decode: conv_state has ", num_slots,
                " slots but batch is ", batch, " and no state_indices were provided");
  }

  const auto options = x.options();
  std::vector<torch::Tensor> outputs;
  if (is_3d) {
    outputs = {
        torch::empty({batch, 1, s0}, options),
        torch::empty({batch, 1, s1}, options),
        torch::empty({batch, 1, s2}, options),
    };
  } else {
    outputs = {
        torch::empty({batch, s0}, options),
        torch::empty({batch, s1}, options),
        torch::empty({batch, s2}, options),
    };
  }
  if (batch == 0) {
    return outputs;
  }

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                    "causal_conv_decode_cuda", [&] {
                                      DispatchCausalConvDecodeCuda<scalar_t>(
                                          x.data_ptr<scalar_t>(),
                                          conv_state.data_ptr<scalar_t>(),
                                          weight.data_ptr<scalar_t>(), idx_ptr, idx_is64,
                                          outputs[0].data_ptr<scalar_t>(),
                                          outputs[1].data_ptr<scalar_t>(),
                                          outputs[2].data_ptr<scalar_t>(), batch, channels, kernel,
                                          dilation, s0, s1, s2, act, stream);
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return outputs;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                  "causal_conv_decode_cpu", [&] {
                                    DispatchCausalConvDecodeCpu<scalar_t>(
                                        x.data_ptr<scalar_t>(), conv_state.data_ptr<scalar_t>(),
                                        weight.data_ptr<scalar_t>(), idx_ptr, idx_is64, has_idx,
                                        outputs[0].data_ptr<scalar_t>(),
                                        outputs[1].data_ptr<scalar_t>(),
                                        outputs[2].data_ptr<scalar_t>(), batch, channels, kernel,
                                        dilation, num_slots, s0, s1, s2, act);
                                  });
  return outputs;
}

}  // namespace tinyops
