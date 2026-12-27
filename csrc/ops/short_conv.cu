/*!
 * \file tinyops/ops/short_conv.cu
 * \brief Qwen4 PLE short-convolution helpers (depthwise causal conv with
 * dilation and a sliding state pool):
 *
 *   short_conv_state(state, state_indices, x) -> conv_input
 *     Builds [selected state, x] of shape (B, C, state_len + 1) and advances
 *     every real slot (slot != 0) in place: state[slot] = conv_input[..., 1:].
 *
 *   short_conv_varlen(x, weight, state, state_indices, query_start_loc,
 *                     req_indices, token_offsets, dilation, activation,
 *                     track_indices=None, track_offsets=None) -> out
 *     Packed varlen depthwise conv over (T, C) tokens with per-request state
 *     read from state[state_indices[req]] and in-place writeback of the last
 *     state_len inputs of each request (slot 0 is never written; optional
 *     radix "track" slots reuse the same old state of the main slot).
 *
 *   short_conv_verify(x, residual, weight, state, state_indices, valid,
 *                     width, dilation, activation, intermediate=None,
 *                     intermediate_state_indices=None) -> out
 *     MTP draft verification: conv over B requests x width steps (state
 *     history + x), silu/residual/valid masking, plus optional per-step
 *     intermediate state windows written to a (rows, width, C, state_len)
 *     cache for later rollback/commit. The main state is not modified.
 *
 * Semantics mirror sglang's kernels/ops/mamba/qwen4_short_conv.py. Low-precision
 * dtypes keep the same rounding boundaries: state values are rounded to the
 * activation dtype on read, conv results are rounded before the activation,
 * and the activation result is rounded before adding the residual.
 */
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <ATen/Dispatch.h>
#include <cuda_runtime.h>

#include "tinyops/activation.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

constexpr int64_t kMaxShortConvStateLen = 16;
constexpr int kShortConvThreads = 256;

int ParseShortConvActivation(const std::string& activation, const char* op_name) {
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

// Read a state value and round it to the activation dtype (x dtype), matching
// sglang's ``state_value.to(x.dtype)``.
template <typename state_t, typename scalar_t>
__host__ __device__ __forceinline__ float StateToFloat(state_t v) {
  return static_cast<float>(static_cast<scalar_t>(static_cast<float>(v)));
}

// ---------------------------------------------------------------------------
// short_conv_state
// ---------------------------------------------------------------------------
template <typename scalar_t>
void ShortConvStateCpu(scalar_t* state, const void* indices, bool idx_is64,
                       const scalar_t* x, scalar_t* conv_input, int64_t batch, int64_t channels,
                       int64_t state_len, int64_t num_slots) {
  for (int64_t b = 0; b < batch; ++b) {
    const int64_t slot = ReadHostIndex(indices, idx_is64, b);
    TORCH_CHECK(slot >= 0 && slot < num_slots, "tinyops.short_conv_state: state index ", slot,
                " out of range [0, ", num_slots, ")");
    for (int64_t c = 0; c < channels; ++c) {
      scalar_t* st = state + (slot * channels + c) * state_len;
      scalar_t* ci = conv_input + (b * channels + c) * (state_len + 1);
      for (int64_t j = 0; j < state_len; ++j) {
        ci[j] = st[j];
      }
      const scalar_t xv = x[b * channels + c];
      ci[state_len] = xv;
      if (slot != 0) {
        for (int64_t j = 0; j + 1 < state_len; ++j) {
          st[j] = ci[j + 1];
        }
        st[state_len - 1] = xv;
      }
    }
  }
}

template <typename scalar_t>
__global__ void ShortConvStateKernel(scalar_t* __restrict__ state,
                                     const void* __restrict__ state_indices, bool idx_is64,
                                     const scalar_t* __restrict__ x,
                                     scalar_t* __restrict__ conv_input, int64_t batch,
                                     int64_t channels, int64_t state_len) {
  const int64_t c = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  for (int64_t b = blockIdx.x; b < batch; b += gridDim.x) {
    const int64_t slot = LoadDeviceIndex(state_indices, idx_is64, b);
    scalar_t* st = state + (slot * channels + c) * state_len;
    scalar_t* ci = conv_input + (b * channels + c) * (state_len + 1);
    for (int64_t j = 0; j < state_len; ++j) {
      ci[j] = st[j];
    }
    const scalar_t xv = x[b * channels + c];
    ci[state_len] = xv;
    if (slot != 0) {
      for (int64_t j = 0; j + 1 < state_len; ++j) {
        st[j] = ci[j + 1];
      }
      st[state_len - 1] = xv;
    }
  }
}

// ---------------------------------------------------------------------------
// short_conv_varlen
// ---------------------------------------------------------------------------
template <typename scalar_t, typename state_t, int kAct>
void ShortConvVarlenCpu(const scalar_t* x, const scalar_t* weight, state_t* state,
                        const void* state_indices, bool si64, const void* cu, bool cu64,
                        const void* req_idx, bool ri64, const void* tok_off, bool to64,
                        const void* track_idx, bool ti64, const void* track_off, bool tro64,
                        bool has_track, scalar_t* out, int64_t tokens, int64_t channels,
                        int64_t kernel, int64_t dilation, int64_t state_len) {
  for (int64_t t = 0; t < tokens; ++t) {
    const int64_t req = ReadHostIndex(req_idx, ri64, t);
    const int64_t off = ReadHostIndex(tok_off, to64, t);
    const int64_t seq_start = ReadHostIndex(cu, cu64, req);
    const int64_t slot = ReadHostIndex(state_indices, si64, req);
    for (int64_t c = 0; c < channels; ++c) {
      const scalar_t* wc = weight + c * kernel;
      float acc = 0.0f;
      for (int64_t j = 0; j < kernel; ++j) {
        const int64_t source_col = off - (kernel - 1 - j) * dilation;
        float v;
        if (source_col >= 0) {
          v = static_cast<float>(x[(seq_start + source_col) * channels + c]);
        } else {
          const state_t sv = state[(slot * channels + c) * state_len + (state_len + source_col)];
          v = StateToFloat<state_t, scalar_t>(sv);
        }
        acc += v * static_cast<float>(wc[j]);
      }
      const float conv_r = static_cast<float>(static_cast<scalar_t>(acc));
      out[t * channels + c] = static_cast<scalar_t>(ActFloat<kAct>(conv_r));
    }
  }
}

template <typename scalar_t, typename state_t>
void ShortConvVarlenWritebackCpu(const scalar_t* x, state_t* state, const void* state_indices,
                                 bool si64, const void* cu, bool cu64, const void* track_idx,
                                 bool ti64, const void* track_off, bool tro64, bool has_track,
                                 int64_t requests, int64_t channels, int64_t state_len) {
  for (int64_t r = 0; r < requests; ++r) {
    const int64_t seq_start = ReadHostIndex(cu, cu64, r);
    const int64_t length = ReadHostIndex(cu, cu64, r + 1) - seq_start;
    if (length <= 0) {
      continue;
    }
    const int64_t slot = ReadHostIndex(state_indices, si64, r);
    for (int64_t c = 0; c < channels; ++c) {
      const state_t* st = state + (slot * channels + c) * state_len;
      scalar_t old[kMaxShortConvStateLen];
      for (int64_t j = 0; j < state_len; ++j) {
        old[j] = static_cast<scalar_t>(static_cast<float>(st[j]));
      }
      if (slot != 0) {
        state_t* dst = state + (slot * channels + c) * state_len;
        for (int64_t out_col = 0; out_col < state_len; ++out_col) {
          const int64_t source_col = length - state_len + out_col;
          const scalar_t value = source_col >= 0
                                     ? x[(seq_start + source_col) * channels + c]
                                     : old[state_len + source_col];
          dst[out_col] = static_cast<state_t>(value);
        }
      }
      if (has_track) {
        const int64_t track_slot = ReadHostIndex(track_idx, ti64, r);
        const int64_t track_offset = ReadHostIndex(track_off, tro64, r);
        if (track_slot != 0) {
          state_t* dst = state + (track_slot * channels + c) * state_len;
          for (int64_t out_col = 0; out_col < state_len; ++out_col) {
            const int64_t source_col = track_offset - state_len + out_col;
            const scalar_t value = source_col >= 0
                                       ? x[(seq_start + source_col) * channels + c]
                                       : old[state_len + source_col];
            dst[out_col] = static_cast<state_t>(value);
          }
        }
      }
    }
  }
}

template <typename scalar_t, typename state_t, int kAct>
__global__ void ShortConvVarlenKernel(const scalar_t* __restrict__ x,
                                      const scalar_t* __restrict__ weight,
                                      const state_t* __restrict__ state,
                                      const void* __restrict__ state_indices, bool si64,
                                      const void* __restrict__ cu, bool cu64,
                                      const void* __restrict__ req_idx, bool ri64,
                                      const void* __restrict__ tok_off, bool to64,
                                      scalar_t* __restrict__ out, int64_t tokens, int64_t channels,
                                      int64_t kernel, int64_t dilation, int64_t state_len) {
  const int64_t c = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const scalar_t* wc = weight + c * kernel;
  for (int64_t t = blockIdx.x; t < tokens; t += gridDim.x) {
    const int64_t req = LoadDeviceIndex(req_idx, ri64, t);
    const int64_t off = LoadDeviceIndex(tok_off, to64, t);
    const int64_t seq_start = LoadDeviceIndex(cu, cu64, req);
    const int64_t slot = LoadDeviceIndex(state_indices, si64, req);
    float acc = 0.0f;
    for (int64_t j = 0; j < kernel; ++j) {
      const int64_t source_col = off - (kernel - 1 - j) * dilation;
      float v;
      if (source_col >= 0) {
        v = static_cast<float>(x[(seq_start + source_col) * channels + c]);
      } else {
        const state_t sv = state[(slot * channels + c) * state_len + (state_len + source_col)];
        v = StateToFloat<state_t, scalar_t>(sv);
      }
      acc += v * static_cast<float>(wc[j]);
    }
    const float conv_r = static_cast<float>(static_cast<scalar_t>(acc));
    out[t * channels + c] = static_cast<scalar_t>(ActFloat<kAct>(conv_r));
  }
}

template <typename scalar_t, typename state_t>
__global__ void ShortConvVarlenWritebackKernel(const scalar_t* __restrict__ x,
                                               state_t* __restrict__ state,
                                               const void* __restrict__ state_indices, bool si64,
                                               const void* __restrict__ cu, bool cu64,
                                               const void* __restrict__ track_idx, bool ti64,
                                               const void* __restrict__ track_off, bool tro64,
                                               bool has_track, int64_t requests, int64_t channels,
                                               int64_t state_len) {
  const int64_t c = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  for (int64_t r = blockIdx.x; r < requests; r += gridDim.x) {
    const int64_t seq_start = LoadDeviceIndex(cu, cu64, r);
    const int64_t length = LoadDeviceIndex(cu, cu64, r + 1) - seq_start;
    if (length <= 0) {
      continue;
    }
    const int64_t slot = LoadDeviceIndex(state_indices, si64, r);
    const state_t* st = state + (slot * channels + c) * state_len;
    scalar_t old[kMaxShortConvStateLen];
    for (int64_t j = 0; j < state_len; ++j) {
      old[j] = static_cast<scalar_t>(static_cast<float>(st[j]));
    }
    if (slot != 0) {
      state_t* dst = state + (slot * channels + c) * state_len;
      for (int64_t out_col = 0; out_col < state_len; ++out_col) {
        const int64_t source_col = length - state_len + out_col;
        const scalar_t value = source_col >= 0 ? x[(seq_start + source_col) * channels + c]
                                               : old[state_len + source_col];
        dst[out_col] = static_cast<state_t>(value);
      }
    }
    if (has_track) {
      const int64_t track_slot = LoadDeviceIndex(track_idx, ti64, r);
      const int64_t track_offset = LoadDeviceIndex(track_off, tro64, r);
      if (track_slot != 0) {
        state_t* dst = state + (track_slot * channels + c) * state_len;
        for (int64_t out_col = 0; out_col < state_len; ++out_col) {
          const int64_t source_col = track_offset - state_len + out_col;
          const scalar_t value = source_col >= 0 ? x[(seq_start + source_col) * channels + c]
                                                 : old[state_len + source_col];
          dst[out_col] = static_cast<state_t>(value);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// short_conv_verify
// ---------------------------------------------------------------------------
template <typename scalar_t, typename state_t, int kAct>
void ShortConvVerifyConvCpu(const scalar_t* x, const scalar_t* residual, const scalar_t* weight,
                            const state_t* state, const void* state_indices, bool si64,
                            const bool* valid, scalar_t* out, int64_t tokens, int64_t channels,
                            int64_t kernel, int64_t dilation, int64_t state_len,
                            int64_t width) {
  for (int64_t t = 0; t < tokens; ++t) {
    const int64_t req = t / width;
    const int64_t step = t % width;
    const int64_t slot = ReadHostIndex(state_indices, si64, req);
    for (int64_t c = 0; c < channels; ++c) {
      if (!valid[t]) {
        out[t * channels + c] = static_cast<scalar_t>(0);
        continue;
      }
      const scalar_t* wc = weight + c * kernel;
      float acc = 0.0f;
      for (int64_t j = 0; j < kernel; ++j) {
        const int64_t col = step + j * dilation;
        float v;
        if (col < state_len) {
          v = StateToFloat<state_t, scalar_t>(state[(slot * channels + c) * state_len + col]);
        } else {
          v = static_cast<float>(x[(req * width + (col - state_len)) * channels + c]);
        }
        acc += v * static_cast<float>(wc[j]);
      }
      const float conv_r = static_cast<float>(static_cast<scalar_t>(acc));
      const float activated = RoundToDtype<scalar_t>(ActFloat<kAct>(conv_r));
      out[t * channels + c] =
          static_cast<scalar_t>(activated + static_cast<float>(residual[t * channels + c]));
    }
  }
}

template <typename scalar_t, typename state_t, typename inter_t>
void ShortConvVerifyIntermediateCpu(const scalar_t* x, const state_t* state,
                                    const void* state_indices, bool si64,
                                    const void* inter_indices, bool ii64, bool has_inter_indices,
                                    const bool* valid, inter_t* intermediate, int64_t requests,
                                    int64_t channels, int64_t width, int64_t state_len,
                                    int64_t cache_width) {
  for (int64_t r = 0; r < requests; ++r) {
    const int64_t slot = ReadHostIndex(state_indices, si64, r);
    const int64_t cache_row = has_inter_indices ? ReadHostIndex(inter_indices, ii64, r) : r;
    for (int64_t step = 0; step < width; ++step) {
      const bool v = valid[r * width + step];
      for (int64_t c = 0; c < channels; ++c) {
        for (int64_t state_col = 0; state_col < state_len; ++state_col) {
          inter_t value = static_cast<inter_t>(0);
          if (v) {
            const int64_t col = step + 1 + state_col;
            float xv;
            if (col < state_len) {
              xv = StateToFloat<state_t, scalar_t>(
                  state[(slot * channels + c) * state_len + col]);
            } else {
              xv = static_cast<float>(x[(r * width + (col - state_len)) * channels + c]);
            }
            value = static_cast<inter_t>(static_cast<scalar_t>(xv));
          }
          intermediate[((cache_row * cache_width + step) * channels + c) * state_len +
                       state_col] = value;
        }
      }
    }
  }
}

template <typename scalar_t, typename state_t, int kAct>
__global__ void ShortConvVerifyConvKernel(const scalar_t* __restrict__ x,
                                          const scalar_t* __restrict__ residual,
                                          const scalar_t* __restrict__ weight,
                                          const state_t* __restrict__ state,
                                          const void* __restrict__ state_indices, bool si64,
                                          const bool* __restrict__ valid,
                                          scalar_t* __restrict__ out, int64_t tokens,
                                          int64_t channels, int64_t kernel, int64_t dilation,
                                          int64_t state_len, int64_t width) {
  const int64_t c = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const scalar_t* wc = weight + c * kernel;
  for (int64_t t = blockIdx.x; t < tokens; t += gridDim.x) {
    const int64_t req = t / width;
    const int64_t step = t % width;
    const int64_t slot = LoadDeviceIndex(state_indices, si64, req);
    if (!valid[t]) {
      out[t * channels + c] = static_cast<scalar_t>(0);
      continue;
    }
    float acc = 0.0f;
    for (int64_t j = 0; j < kernel; ++j) {
      const int64_t col = step + j * dilation;
      float v;
      if (col < state_len) {
        const state_t sv = state[(slot * channels + c) * state_len + col];
        v = StateToFloat<state_t, scalar_t>(sv);
      } else {
        v = static_cast<float>(x[(req * width + (col - state_len)) * channels + c]);
      }
      acc += v * static_cast<float>(wc[j]);
    }
    const float conv_r = static_cast<float>(static_cast<scalar_t>(acc));
    const float activated = RoundToDtype<scalar_t>(ActFloat<kAct>(conv_r));
    out[t * channels + c] =
        static_cast<scalar_t>(activated + static_cast<float>(residual[t * channels + c]));
  }
}

template <typename scalar_t, typename state_t, typename inter_t>
__global__ void ShortConvVerifyIntermediateKernel(const scalar_t* __restrict__ x,
                                                  const state_t* __restrict__ state,
                                                  const void* __restrict__ state_indices, bool si64,
                                                  const void* __restrict__ inter_indices, bool ii64,
                                                  bool has_inter_indices,
                                                  const bool* __restrict__ valid,
                                                  inter_t* __restrict__ intermediate, int64_t total,
                                                  int64_t channels, int64_t width,
                                                  int64_t state_len, int64_t cache_width) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t state_col = idx % state_len;
    int64_t tmp = idx / state_len;
    const int64_t c = tmp % channels;
    tmp /= channels;
    const int64_t step = tmp % width;
    const int64_t req = tmp / width;
    const int64_t slot = LoadDeviceIndex(state_indices, si64, req);
    const int64_t cache_row = has_inter_indices ? LoadDeviceIndex(inter_indices, ii64, req) : req;
    inter_t value = static_cast<inter_t>(0);
    if (valid[req * width + step]) {
      const int64_t col = step + 1 + state_col;
      float xv;
      if (col < state_len) {
        const state_t sv = state[(slot * channels + c) * state_len + col];
        xv = StateToFloat<state_t, scalar_t>(sv);
      } else {
        xv = static_cast<float>(x[(req * width + (col - state_len)) * channels + c]);
      }
      value = static_cast<inter_t>(static_cast<scalar_t>(xv));
    }
    intermediate[((cache_row * cache_width + step) * channels + c) * state_len + state_col] =
        value;
  }
}

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------
void CheckTensorBase(const torch::Tensor& t, const torch::Tensor& ref, const char* op,
                     const char* name) {
  TORCH_CHECK(t.is_cpu() || t.is_cuda(), "tinyops.", op, ": ", name,
              " must be a CPU or CUDA tensor, got device ", t.device());
  TORCH_CHECK(t.device() == ref.device(), "tinyops.", op, ": ", name,
              " must be on the same device as x");
  TORCH_CHECK(t.is_contiguous(), "tinyops.", op, ": ", name, " must be contiguous");
}

void CheckFloatingDtype(const torch::Tensor& t, const char* op, const char* name) {
  TORCH_CHECK(t.scalar_type() == at::kFloat || t.scalar_type() == at::kHalf ||
                  t.scalar_type() == at::kBFloat16,
              "tinyops.", op, ": ", name, " has unsupported dtype ", t.scalar_type(),
              " (expected float32, float16 or bfloat16)");
}

void CheckIndexTensor(const torch::Tensor& t, const torch::Tensor& ref, const char* op,
                      const char* name) {
  CheckTensorBase(t, ref, op, name);
  TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong, "tinyops.", op, ": ",
              name, " must be int32 or int64, got ", t.scalar_type());
  TORCH_CHECK(t.dim() == 1, "tinyops.", op, ": ", name, " must be 1-D, got ", t.sizes());
}

int64_t CheckShortConvWeight(const torch::Tensor& x, const torch::Tensor& weight, const char* op,
                             int64_t channels) {
  CheckTensorBase(weight, x, op, "weight");
  TORCH_CHECK(weight.scalar_type() == x.scalar_type(), "tinyops.", op,
              ": weight must have the same dtype as x");
  TORCH_CHECK(weight.dim() == 3, "tinyops.", op,
              ": weight must be 3-D (channels, 1, kernel), got ", weight.sizes());
  TORCH_CHECK(weight.size(0) == channels, "tinyops.", op, ": weight channels ", weight.size(0),
              " does not match x channels ", channels);
  TORCH_CHECK(weight.size(1) == 1, "tinyops.", op,
              ": depthwise weight groups dimension must be 1, got ", weight.size(1));
  TORCH_CHECK(weight.size(2) > 0, "tinyops.", op, ": kernel size must be > 0");
  return weight.size(2);
}

void CheckStateTensor(const torch::Tensor& state, const torch::Tensor& x, const char* op,
                      int64_t channels, int64_t state_len_min, int64_t state_len_max) {
  CheckTensorBase(state, x, op, "state");
  CheckFloatingDtype(state, op, "state");
  TORCH_CHECK(state.scalar_type() == x.scalar_type() || state.scalar_type() == at::kFloat,
              "tinyops.", op, ": state dtype must match x dtype or be float32, got ",
              state.scalar_type());
  TORCH_CHECK(state.dim() == 3, "tinyops.", op,
              ": state must be 3-D (num_slots, channels, state_len), got ", state.sizes());
  TORCH_CHECK(state.size(1) == channels, "tinyops.", op, ": state channels ", state.size(1),
              " does not match x channels ", channels);
  TORCH_CHECK(state.size(2) >= state_len_min && state.size(2) <= state_len_max, "tinyops.", op,
              ": state_len ", state.size(2), " must be in [", state_len_min, ", ",
              state_len_max, "]");
}

void ValidateSlotsCpu(const void* ptr, bool is64, int64_t n, int64_t num_slots, const char* op,
                      const char* name) {
  for (int64_t i = 0; i < n; ++i) {
    const int64_t v = ReadHostIndex(ptr, is64, i);
    TORCH_CHECK(v >= 0 && v < num_slots, "tinyops.", op, ": ", name, "[", i, "] = ", v,
                " out of range [0, ", num_slots, ")");
  }
}

// ---------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------
template <typename scalar_t, typename state_t, int kAct>
void LaunchVarlenCuda(const scalar_t* x, const scalar_t* weight, state_t* state,
                      const void* state_indices, bool si64, const void* cu, bool cu64,
                      const void* req_idx, bool ri64, const void* tok_off, bool to64,
                      const void* track_idx, bool ti64, const void* track_off, bool tro64,
                      bool has_track, scalar_t* out, int64_t tokens, int64_t channels,
                      int64_t kernel, int64_t dilation, int64_t state_len, int64_t requests,
                      cudaStream_t stream) {
  const unsigned int y_blocks =
      static_cast<unsigned int>(CeilDiv(channels, static_cast<int64_t>(kShortConvThreads)));
  if (tokens > 0) {
    const unsigned int x_blocks =
        static_cast<unsigned int>(tokens < 65535 ? tokens : 65535);
    dim3 grid(x_blocks, y_blocks);
    ShortConvVarlenKernel<scalar_t, state_t, kAct><<<grid, kShortConvThreads, 0, stream>>>(
        x, weight, state, state_indices, si64, cu, cu64, req_idx, ri64, tok_off, to64, out, tokens,
        channels, kernel, dilation, state_len);
  }
  if (requests > 0) {
    const unsigned int x_blocks =
        static_cast<unsigned int>(requests < 65535 ? requests : 65535);
    dim3 grid(x_blocks, y_blocks);
    ShortConvVarlenWritebackKernel<scalar_t, state_t><<<grid, kShortConvThreads, 0, stream>>>(
        x, state, state_indices, si64, cu, cu64, track_idx, ti64, track_off, tro64, has_track,
        requests, channels, state_len);
  }
}

template <typename scalar_t, typename state_t, int kAct>
void LaunchVerifyConvCuda(const scalar_t* x, const scalar_t* residual, const scalar_t* weight,
                          const state_t* state, const void* state_indices, bool si64,
                          const bool* valid, scalar_t* out, int64_t tokens, int64_t channels,
                          int64_t kernel, int64_t dilation, int64_t state_len, int64_t width,
                          cudaStream_t stream) {
  const unsigned int x_blocks =
      static_cast<unsigned int>(tokens < 65535 ? tokens : 65535);
  const unsigned int y_blocks =
      static_cast<unsigned int>(CeilDiv(channels, static_cast<int64_t>(kShortConvThreads)));
  dim3 grid(x_blocks, y_blocks);
  ShortConvVerifyConvKernel<scalar_t, state_t, kAct><<<grid, kShortConvThreads, 0, stream>>>(
      x, residual, weight, state, state_indices, si64, valid, out, tokens, channels, kernel,
      dilation, state_len, width);
}

template <typename scalar_t, typename state_t>
void LaunchVerifyIntermediateCuda(const scalar_t* x, const state_t* state,
                                  const void* state_indices, bool si64,
                                  const void* inter_indices, bool ii64, bool has_inter_indices,
                                  const bool* valid, void* intermediate, bool inter_is_float,
                                  int64_t requests, int64_t channels, int64_t width,
                                  int64_t state_len, int64_t cache_width, cudaStream_t stream) {
  const int64_t total = requests * width * channels * state_len;
  if (total == 0) {
    return;
  }
  const unsigned int blocks = NumBlocks(total);
  if (inter_is_float) {
    ShortConvVerifyIntermediateKernel<scalar_t, state_t, float><<<blocks, kShortConvThreads, 0,
                                                                   stream>>>(
        x, state, state_indices, si64, inter_indices, ii64, has_inter_indices, valid,
        static_cast<float*>(intermediate), total, channels, width, state_len, cache_width);
  } else {
    ShortConvVerifyIntermediateKernel<scalar_t, state_t, scalar_t><<<blocks, kShortConvThreads, 0,
                                                                      stream>>>(
        x, state, state_indices, si64, inter_indices, ii64, has_inter_indices, valid,
        static_cast<scalar_t*>(intermediate), total, channels, width, state_len, cache_width);
  }
}

// ---------------------------------------------------------------------------
// CPU / CUDA dispatch by (x dtype, state dtype, activation)
// ---------------------------------------------------------------------------
template <typename scalar_t, int kAct>
void DispatchVarlenCpu(const scalar_t* x, const scalar_t* weight, void* state, bool state_is_float,
                       const void* si, bool si64, const void* cu, bool cu64, const void* req,
                       bool ri64, const void* off, bool to64, const void* ti, bool ti64,
                       const void* tro, bool tro64, bool has_track, scalar_t* out,
                       int64_t tokens, int64_t channels, int64_t kernel, int64_t dilation,
                       int64_t state_len, int64_t requests) {
  if (state_is_float) {
    auto* st = static_cast<float*>(state);
    ShortConvVarlenCpu<scalar_t, float, kAct>(x, weight, st, si, si64, cu, cu64, req, ri64, off,
                                              to64, ti, ti64, tro, tro64, has_track, out, tokens,
                                              channels, kernel, dilation, state_len);
    ShortConvVarlenWritebackCpu<scalar_t, float>(x, st, si, si64, cu, cu64, ti, ti64, tro, tro64,
                                                 has_track, requests, channels, state_len);
  } else {
    auto* st = static_cast<scalar_t*>(state);
    ShortConvVarlenCpu<scalar_t, scalar_t, kAct>(x, weight, st, si, si64, cu, cu64, req, ri64, off,
                                                 to64, ti, ti64, tro, tro64, has_track, out, tokens,
                                                 channels, kernel, dilation, state_len);
    ShortConvVarlenWritebackCpu<scalar_t, scalar_t>(x, st, si, si64, cu, cu64, ti, ti64, tro, tro64,
                                                    has_track, requests, channels, state_len);
  }
}

template <typename scalar_t, int kAct>
void DispatchVarlenCuda(const scalar_t* x, const scalar_t* weight, void* state,
                        bool state_is_float, const void* si, bool si64, const void* cu,
                        bool cu64, const void* req, bool ri64, const void* off, bool to64,
                        const void* ti, bool ti64, const void* tro, bool tro64, bool has_track,
                        scalar_t* out, int64_t tokens, int64_t channels, int64_t kernel,
                        int64_t dilation, int64_t state_len, int64_t requests,
                        cudaStream_t stream) {
  if (state_is_float) {
    LaunchVarlenCuda<scalar_t, float, kAct>(
        x, weight, static_cast<float*>(state), si, si64, cu, cu64, req, ri64, off, to64, ti, ti64,
        tro, tro64, has_track, out, tokens, channels, kernel, dilation, state_len, requests,
        stream);
  } else {
    LaunchVarlenCuda<scalar_t, scalar_t, kAct>(
        x, weight, static_cast<scalar_t*>(state), si, si64, cu, cu64, req, ri64, off, to64, ti,
        ti64, tro, tro64, has_track, out, tokens, channels, kernel, dilation, state_len, requests,
        stream);
  }
}

template <typename scalar_t, int kAct>
void DispatchVerifyCpu(const scalar_t* x, const scalar_t* residual, const scalar_t* weight,
                       void* state, bool state_is_float, const void* si, bool si64,
                       const bool* valid, scalar_t* out, int64_t tokens, int64_t channels,
                       int64_t kernel, int64_t dilation, int64_t state_len, int64_t width,
                       void* intermediate, bool has_intermediate, bool inter_is_float,
                       const void* inter_idx, bool ii64, bool has_inter_idx, int64_t requests,
                       int64_t cache_width) {
  auto run_conv = [&](auto* st) {
    ShortConvVerifyConvCpu<scalar_t, std::remove_pointer_t<decltype(st)>, kAct>(
        x, residual, weight, st, si, si64, valid, out, tokens, channels, kernel, dilation,
        state_len, width);
  };
  if (state_is_float) {
    run_conv(static_cast<float*>(state));
  } else {
    run_conv(static_cast<scalar_t*>(state));
  }
  if (!has_intermediate || state_len == 0) {
    return;
  }
  auto run_inter = [&](auto* st) {
    using state_t = std::remove_pointer_t<decltype(st)>;
    if (inter_is_float) {
      ShortConvVerifyIntermediateCpu<scalar_t, state_t, float>(
          x, st, si, si64, inter_idx, ii64, has_inter_idx, valid,
          static_cast<float*>(intermediate), requests, channels, width, state_len, cache_width);
    } else {
      ShortConvVerifyIntermediateCpu<scalar_t, state_t, scalar_t>(
          x, st, si, si64, inter_idx, ii64, has_inter_idx, valid,
          static_cast<scalar_t*>(intermediate), requests, channels, width, state_len, cache_width);
    }
  };
  if (state_is_float) {
    run_inter(static_cast<float*>(state));
  } else {
    run_inter(static_cast<scalar_t*>(state));
  }
}

template <typename scalar_t, int kAct>
void DispatchVerifyCuda(const scalar_t* x, const scalar_t* residual, const scalar_t* weight,
                        void* state, bool state_is_float, const void* si, bool si64,
                        const bool* valid, scalar_t* out, int64_t tokens, int64_t channels,
                        int64_t kernel, int64_t dilation, int64_t state_len, int64_t width,
                        void* intermediate, bool has_intermediate, bool inter_is_float,
                        const void* inter_idx, bool ii64, bool has_inter_idx, int64_t requests,
                        int64_t cache_width, cudaStream_t stream) {
  auto run_conv = [&](auto* st) {
    LaunchVerifyConvCuda<scalar_t, std::remove_pointer_t<decltype(st)>, kAct>(
        x, residual, weight, st, si, si64, valid, out, tokens, channels, kernel, dilation,
        state_len, width, stream);
  };
  if (state_is_float) {
    run_conv(static_cast<float*>(state));
  } else {
    run_conv(static_cast<scalar_t*>(state));
  }
  if (!has_intermediate || state_len == 0) {
    return;
  }
  auto run_inter = [&](auto* st) {
    LaunchVerifyIntermediateCuda<scalar_t, std::remove_pointer_t<decltype(st)>>(
        x, st, si, si64, inter_idx, ii64, has_inter_idx, valid, intermediate, inter_is_float,
        requests, channels, width, state_len, cache_width, stream);
  };
  if (state_is_float) {
    run_inter(static_cast<float*>(state));
  } else {
    run_inter(static_cast<scalar_t*>(state));
  }
}

}  // namespace

// ===========================================================================
// Public API
// ===========================================================================
torch::Tensor ShortConvState(const torch::Tensor& state, const torch::Tensor& state_indices,
                             const torch::Tensor& x) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.short_conv_state: x must be a CPU or CUDA tensor, got device ",
              x.device());
  CheckFloatingDtype(x, "short_conv_state", "x");
  TORCH_CHECK(x.is_contiguous(), "tinyops.short_conv_state: x must be contiguous");
  TORCH_CHECK(x.dim() == 2, "tinyops.short_conv_state: x must be 2-D (batch, channels), got ",
              x.sizes());
  const int64_t batch = x.size(0);
  const int64_t channels = x.size(1);
  TORCH_CHECK(channels > 0, "tinyops.short_conv_state: channels must be > 0");

  CheckTensorBase(state, x, "short_conv_state", "state");
  CheckFloatingDtype(state, "short_conv_state", "state");
  TORCH_CHECK(state.scalar_type() == x.scalar_type(),
              "tinyops.short_conv_state: state must have the same dtype as x");
  TORCH_CHECK(state.dim() == 3, "tinyops.short_conv_state: state must be 3-D "
                                "(num_slots, channels, state_len), got ",
              state.sizes());
  TORCH_CHECK(state.size(1) == channels, "tinyops.short_conv_state: state channels ",
              state.size(1), " does not match x channels ", channels);
  const int64_t state_len = state.size(2);
  TORCH_CHECK(state_len >= 1 && state_len <= kMaxShortConvStateLen,
              "tinyops.short_conv_state: state_len must be in [1, ", kMaxShortConvStateLen,
              "], got ", state_len);
  const int64_t num_slots = state.size(0);

  CheckIndexTensor(state_indices, x, "short_conv_state", "state_indices");
  TORCH_CHECK(state_indices.size(0) == batch,
              "tinyops.short_conv_state: state_indices length ", state_indices.size(0),
              " must equal batch ", batch);

  torch::Tensor conv_input = torch::empty({batch, channels, state_len + 1}, x.options());
  if (batch == 0) {
    return conv_input;
  }
  const bool idx_is64 = state_indices.scalar_type() == at::kLong;
  const void* idx_ptr = state_indices.data_ptr();
  if (x.is_cpu()) {
    ValidateSlotsCpu(idx_ptr, idx_is64, batch, num_slots, "short_conv_state", "state_indices");
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                    "short_conv_state_cpu", [&] {
                                      ShortConvStateCpu<scalar_t>(
                                          state.data_ptr<scalar_t>(), idx_ptr, idx_is64,
                                          x.data_ptr<scalar_t>(),
                                          conv_input.data_ptr<scalar_t>(), batch, channels,
                                          state_len, num_slots);
                                    });
    return conv_input;
  }

  const c10::cuda::CUDAGuard device_guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const unsigned int x_blocks = static_cast<unsigned int>(batch < 65535 ? batch : 65535);
  const unsigned int y_blocks =
      static_cast<unsigned int>(CeilDiv(channels, static_cast<int64_t>(kShortConvThreads)));
  dim3 grid(x_blocks, y_blocks);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, x.scalar_type(), "short_conv_state_cuda", [&] {
        ShortConvStateKernel<scalar_t><<<grid, kShortConvThreads, 0, stream>>>(
            state.data_ptr<scalar_t>(), idx_ptr, idx_is64, x.data_ptr<scalar_t>(),
            conv_input.data_ptr<scalar_t>(), batch, channels, state_len);
      });
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  return conv_input;
}

torch::Tensor ShortConvVarlen(const torch::Tensor& x, const torch::Tensor& weight,
                              const torch::Tensor& state, const torch::Tensor& state_indices,
                              const torch::Tensor& query_start_loc, const torch::Tensor& req_indices,
                              const torch::Tensor& token_offsets, int64_t dilation,
                              const std::string& activation,
                              const std::optional<torch::Tensor>& track_indices,
                              const std::optional<torch::Tensor>& track_offsets) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.short_conv_varlen: x must be a CPU or CUDA tensor, got device ",
              x.device());
  CheckFloatingDtype(x, "short_conv_varlen", "x");
  TORCH_CHECK(x.is_contiguous(), "tinyops.short_conv_varlen: x must be contiguous");
  TORCH_CHECK(x.dim() == 2, "tinyops.short_conv_varlen: x must be 2-D (tokens, channels), got ",
              x.sizes());
  const int64_t tokens = x.size(0);
  const int64_t channels = x.size(1);
  TORCH_CHECK(channels > 0, "tinyops.short_conv_varlen: channels must be > 0");
  TORCH_CHECK(dilation > 0, "tinyops.short_conv_varlen: dilation must be > 0, got ", dilation);

  const int64_t kernel = CheckShortConvWeight(x, weight, "short_conv_varlen", channels);
  const int64_t state_len = (kernel - 1) * dilation;
  TORCH_CHECK(state_len >= 1 && state_len <= kMaxShortConvStateLen,
              "tinyops.short_conv_varlen: (kernel - 1) * dilation = ", state_len,
              " must be in [1, ", kMaxShortConvStateLen, "]");
  CheckStateTensor(state, x, "short_conv_varlen", channels, state_len, state_len);
  const int64_t num_slots = state.size(0);

  CheckIndexTensor(state_indices, x, "short_conv_varlen", "state_indices");
  const int64_t requests = state_indices.size(0);
  CheckIndexTensor(query_start_loc, x, "short_conv_varlen", "query_start_loc");
  TORCH_CHECK(query_start_loc.size(0) == requests + 1,
              "tinyops.short_conv_varlen: query_start_loc must have requests + 1 = ",
              requests + 1, " entries, got ", query_start_loc.size(0));
  CheckIndexTensor(req_indices, x, "short_conv_varlen", "req_indices");
  TORCH_CHECK(req_indices.size(0) == tokens,
              "tinyops.short_conv_varlen: req_indices must have tokens = ", tokens,
              " entries, got ", req_indices.size(0));
  CheckIndexTensor(token_offsets, x, "short_conv_varlen", "token_offsets");
  TORCH_CHECK(token_offsets.size(0) == tokens,
              "tinyops.short_conv_varlen: token_offsets must have tokens = ", tokens,
              " entries, got ", token_offsets.size(0));

  const bool has_track = track_indices.has_value() || track_offsets.has_value();
  if (has_track) {
    TORCH_CHECK(track_indices.has_value() && track_offsets.has_value(),
                "tinyops.short_conv_varlen: track_indices and track_offsets must be provided "
                "together");
    CheckIndexTensor(*track_indices, x, "short_conv_varlen", "track_indices");
    CheckIndexTensor(*track_offsets, x, "short_conv_varlen", "track_offsets");
    TORCH_CHECK(track_indices->size(0) == requests,
                "tinyops.short_conv_varlen: track_indices must have requests = ", requests,
                " entries, got ", track_indices->size(0));
    TORCH_CHECK(track_offsets->size(0) == requests,
                "tinyops.short_conv_varlen: track_offsets must have requests = ", requests,
                " entries, got ", track_offsets->size(0));
  }
  const int act = ParseShortConvActivation(activation, "short_conv_varlen");

  const bool si64 = state_indices.scalar_type() == at::kLong;
  const void* si_ptr = state_indices.data_ptr();
  const bool cu64 = query_start_loc.scalar_type() == at::kLong;
  const void* cu_ptr = query_start_loc.data_ptr();
  const bool ri64 = req_indices.scalar_type() == at::kLong;
  const void* ri_ptr = req_indices.data_ptr();
  const bool to64 = token_offsets.scalar_type() == at::kLong;
  const void* to_ptr = token_offsets.data_ptr();
  const void* ti_ptr = has_track ? track_indices->data_ptr() : nullptr;
  const bool ti64 = has_track && track_indices->scalar_type() == at::kLong;
  const void* tro_ptr = has_track ? track_offsets->data_ptr() : nullptr;
  const bool tro64 = has_track && track_offsets->scalar_type() == at::kLong;

  if (x.is_cpu()) {
    TORCH_CHECK(ReadHostIndex(cu_ptr, cu64, 0) == 0,
                "tinyops.short_conv_varlen: query_start_loc[0] must be 0, got ",
                ReadHostIndex(cu_ptr, cu64, 0));
    for (int64_t r = 1; r <= requests; ++r) {
      TORCH_CHECK(ReadHostIndex(cu_ptr, cu64, r) >= ReadHostIndex(cu_ptr, cu64, r - 1),
                  "tinyops.short_conv_varlen: query_start_loc must be non-decreasing");
    }
    TORCH_CHECK(ReadHostIndex(cu_ptr, cu64, requests) == tokens,
                "tinyops.short_conv_varlen: query_start_loc[-1] must equal tokens ", tokens,
                ", got ", ReadHostIndex(cu_ptr, cu64, requests));
    ValidateSlotsCpu(si_ptr, si64, requests, num_slots, "short_conv_varlen", "state_indices");
    if (has_track) {
      ValidateSlotsCpu(ti_ptr, ti64, requests, num_slots, "short_conv_varlen", "track_indices");
    }
    for (int64_t t = 0; t < tokens; ++t) {
      const int64_t req = ReadHostIndex(ri_ptr, ri64, t);
      TORCH_CHECK(req >= 0 && req < requests, "tinyops.short_conv_varlen: req_indices[", t,
                  "] = ", req, " out of range [0, ", requests, ")");
      const int64_t length =
          ReadHostIndex(cu_ptr, cu64, req + 1) - ReadHostIndex(cu_ptr, cu64, req);
      const int64_t off = ReadHostIndex(to_ptr, to64, t);
      TORCH_CHECK(off >= 0 && off < length, "tinyops.short_conv_varlen: token_offsets[", t,
                  "] = ", off, " out of range [0, ", length, ") for request ", req);
    }
  }

  torch::Tensor out = torch::empty_like(x);
  if (tokens == 0 && requests == 0) {
    return out;
  }
  const bool state_is_float = state.scalar_type() == at::kFloat;

  if (x.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "short_conv_varlen_cpu", [&] {
          auto dispatch_act = [&](auto tag) {
            constexpr int kAct = decltype(tag)::value;
            DispatchVarlenCpu<scalar_t, kAct>(
                x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(), state.data_ptr(), state_is_float,
                si_ptr, si64, cu_ptr, cu64, ri_ptr, ri64, to_ptr, to64, ti_ptr, ti64, tro_ptr,
                tro64, has_track, out.data_ptr<scalar_t>(), tokens, channels, kernel, dilation,
                state_len, requests);
          };
          if (act == kActSilu) {
            dispatch_act(std::integral_constant<int, kActSilu>{});
          } else if (act == kActGelu) {
            dispatch_act(std::integral_constant<int, kActGelu>{});
          } else {
            dispatch_act(std::integral_constant<int, kActGeluTanh>{});
          }
        });
    return out;
  }

  const c10::cuda::CUDAGuard device_guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, x.scalar_type(), "short_conv_varlen_cuda", [&] {
        auto dispatch_act = [&](auto tag) {
          constexpr int kAct = decltype(tag)::value;
          DispatchVarlenCuda<scalar_t, kAct>(
              x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(), state.data_ptr(),
              state_is_float, si_ptr, si64, cu_ptr, cu64, ri_ptr, ri64, to_ptr, to64, ti_ptr,
              ti64, tro_ptr, tro64, has_track, out.data_ptr<scalar_t>(), tokens, channels, kernel,
              dilation, state_len, requests, stream);
        };
        if (act == kActSilu) {
          dispatch_act(std::integral_constant<int, kActSilu>{});
        } else if (act == kActGelu) {
          dispatch_act(std::integral_constant<int, kActGelu>{});
        } else {
          dispatch_act(std::integral_constant<int, kActGeluTanh>{});
        }
      });
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  return out;
}

torch::Tensor ShortConvVerify(const torch::Tensor& x, const torch::Tensor& residual,
                              const torch::Tensor& weight, const torch::Tensor& state,
                              const torch::Tensor& state_indices, const torch::Tensor& valid,
                              int64_t width, int64_t dilation, const std::string& activation,
                              const std::optional<torch::Tensor>& intermediate,
                              const std::optional<torch::Tensor>& intermediate_state_indices) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.short_conv_verify: x must be a CPU or CUDA tensor, got device ",
              x.device());
  CheckFloatingDtype(x, "short_conv_verify", "x");
  TORCH_CHECK(x.is_contiguous(), "tinyops.short_conv_verify: x must be contiguous");
  TORCH_CHECK(x.dim() == 2, "tinyops.short_conv_verify: x must be 2-D (tokens, channels), got ",
              x.sizes());
  const int64_t tokens = x.size(0);
  const int64_t channels = x.size(1);
  TORCH_CHECK(channels > 0, "tinyops.short_conv_verify: channels must be > 0");
  TORCH_CHECK(width > 0 && width <= 32,
              "tinyops.short_conv_verify: width must be in [1, 32], got ", width);
  TORCH_CHECK(dilation > 0, "tinyops.short_conv_verify: dilation must be > 0, got ", dilation);

  CheckTensorBase(residual, x, "short_conv_verify", "residual");
  TORCH_CHECK(residual.scalar_type() == x.scalar_type(),
              "tinyops.short_conv_verify: residual must have the same dtype as x");
  TORCH_CHECK(residual.sizes() == x.sizes(),
              "tinyops.short_conv_verify: residual shape ", residual.sizes(),
              " must match x shape ", x.sizes());
  const int64_t kernel = CheckShortConvWeight(x, weight, "short_conv_verify", channels);
  const int64_t state_len = (kernel - 1) * dilation;
  TORCH_CHECK(state_len >= 0 && state_len <= kMaxShortConvStateLen,
              "tinyops.short_conv_verify: (kernel - 1) * dilation = ", state_len,
              " must be in [0, ", kMaxShortConvStateLen, "]");
  CheckStateTensor(state, x, "short_conv_verify", channels, state_len, state_len);
  const int64_t num_slots = state.size(0);

  CheckIndexTensor(state_indices, x, "short_conv_verify", "state_indices");
  const int64_t requests = state_indices.size(0);
  TORCH_CHECK(tokens == requests * width, "tinyops.short_conv_verify: tokens (", tokens,
              ") must equal requests * width (", requests, " * ", width, ")");

  CheckTensorBase(valid, x, "short_conv_verify", "valid");
  TORCH_CHECK(valid.scalar_type() == at::kBool,
              "tinyops.short_conv_verify: valid must be bool, got ", valid.scalar_type());
  TORCH_CHECK(valid.dim() == 1 && valid.size(0) == tokens,
              "tinyops.short_conv_verify: valid must be 1-D (tokens = ", tokens, "), got ",
              valid.sizes());

  const bool has_inter = intermediate.has_value();
  const bool has_inter_idx = intermediate_state_indices.has_value();
  int64_t cache_width = 0;
  if (has_inter) {
    const torch::Tensor& inter = *intermediate;
    CheckTensorBase(inter, x, "short_conv_verify", "intermediate");
    CheckFloatingDtype(inter, "short_conv_verify", "intermediate");
    TORCH_CHECK(inter.scalar_type() == x.scalar_type() || inter.scalar_type() == at::kFloat,
                "tinyops.short_conv_verify: intermediate dtype must match x dtype or be float32, "
                "got ", inter.scalar_type());
    TORCH_CHECK(inter.dim() == 4, "tinyops.short_conv_verify: intermediate must be 4-D "
                                  "(rows, width, channels, state_len), got ",
                inter.sizes());
    TORCH_CHECK(inter.size(0) >= requests, "tinyops.short_conv_verify: intermediate rows ",
                inter.size(0), " must be >= requests ", requests);
    TORCH_CHECK(inter.size(1) >= width, "tinyops.short_conv_verify: intermediate width ",
                inter.size(1), " must be >= width ", width);
    TORCH_CHECK(inter.size(2) == channels && inter.size(3) == state_len,
                "tinyops.short_conv_verify: intermediate trailing shape ",
                inter.sizes().slice(2), " must equal (channels, state_len) = (", channels, ", ",
                state_len, ")");
    cache_width = inter.size(1);
  }
  if (has_inter_idx) {
    TORCH_CHECK(has_inter,
                "tinyops.short_conv_verify: intermediate_state_indices requires intermediate");
    CheckIndexTensor(*intermediate_state_indices, x, "short_conv_verify",
                     "intermediate_state_indices");
    TORCH_CHECK(intermediate_state_indices->size(0) == requests,
                "tinyops.short_conv_verify: intermediate_state_indices must have requests = ",
                requests, " entries, got ", intermediate_state_indices->size(0));
  }
  const int act = ParseShortConvActivation(activation, "short_conv_verify");

  const bool si64 = state_indices.scalar_type() == at::kLong;
  const void* si_ptr = state_indices.data_ptr();
  const bool* valid_ptr = valid.data_ptr<bool>();
  const void* ii_ptr = has_inter_idx ? intermediate_state_indices->data_ptr() : nullptr;
  const bool ii64 = has_inter_idx && intermediate_state_indices->scalar_type() == at::kLong;
  const bool state_is_float = state.scalar_type() == at::kFloat;
  const bool inter_is_float = has_inter && intermediate->scalar_type() == at::kFloat;
  void* inter_ptr = has_inter ? intermediate->data_ptr() : nullptr;

  if (x.is_cpu()) {
    ValidateSlotsCpu(si_ptr, si64, requests, num_slots, "short_conv_verify", "state_indices");
    if (has_inter_idx) {
      ValidateSlotsCpu(ii_ptr, ii64, requests, intermediate->size(0), "short_conv_verify",
                       "intermediate_state_indices");
    }
  }

  torch::Tensor out = torch::empty_like(x);
  if (tokens == 0) {
    return out;
  }

  if (x.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, x.scalar_type(), "short_conv_verify_cpu", [&] {
          auto dispatch_act = [&](auto tag) {
            constexpr int kAct = decltype(tag)::value;
            DispatchVerifyCpu<scalar_t, kAct>(
                x.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
                weight.data_ptr<scalar_t>(), state.data_ptr(), state_is_float, si_ptr, si64,
                valid_ptr, out.data_ptr<scalar_t>(), tokens, channels, kernel, dilation, state_len,
                width, inter_ptr, has_inter, inter_is_float, ii_ptr, ii64, has_inter_idx, requests,
                cache_width);
          };
          if (act == kActSilu) {
            dispatch_act(std::integral_constant<int, kActSilu>{});
          } else if (act == kActGelu) {
            dispatch_act(std::integral_constant<int, kActGelu>{});
          } else {
            dispatch_act(std::integral_constant<int, kActGeluTanh>{});
          }
        });
    return out;
  }

  const c10::cuda::CUDAGuard device_guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, x.scalar_type(), "short_conv_verify_cuda", [&] {
        auto dispatch_act = [&](auto tag) {
          constexpr int kAct = decltype(tag)::value;
          DispatchVerifyCuda<scalar_t, kAct>(
              x.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
              weight.data_ptr<scalar_t>(), state.data_ptr(), state_is_float, si_ptr, si64,
              valid_ptr, out.data_ptr<scalar_t>(), tokens, channels, kernel, dilation, state_len,
              width, inter_ptr, has_inter, inter_is_float, ii_ptr, ii64, has_inter_idx, requests,
              cache_width, stream);
        };
        if (act == kActSilu) {
          dispatch_act(std::integral_constant<int, kActSilu>{});
        } else if (act == kActGelu) {
          dispatch_act(std::integral_constant<int, kActGelu>{});
        } else {
          dispatch_act(std::integral_constant<int, kActGeluTanh>{});
        }
      });
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  return out;
}

}  // namespace tinyops
