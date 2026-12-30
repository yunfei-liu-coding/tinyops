/*!
 * \file tinyops/ops/attention_gdn.cu
 * \brief Gated DeltaNet (GDN) attention core (Qwen3.5 linear attention).
 *
 * Per value head hv (key head hk = hv / group_size), with state S of shape
 * (D_v, D_k) in fp32 and per-token decay / update gates
 *   g_t    = -exp(a_log[hv]) * softplus(a_t + dt_bias[hv])
 *   alpha  = exp(g_t),  beta = sigmoid(b_t)
 * the gated delta rule recurrence is
 *   S <- alpha * S
 *   delta = beta * (v_t - S @ k_t)
 *   S <- S + delta @ k_t^T
 *   o_t = scale * (S @ q_t)
 * where q_t / k_t are optionally L2-normalized per head in fp32
 * (``use_qk_l2norm``). The same kernel serves prefill (padded or ragged) and
 * decode (single token, optional state pool via ``state_indices``).
 */
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include <ATen/Dispatch.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

constexpr int kWarpsPerBlock = 8;
constexpr int kWarpSize = 32;
constexpr int kChunkSize = 32;
constexpr int kChunkThreads = 256;

struct GdnMeta {
  int64_t batch;
  int64_t seq_len;      // padded tokens per sequence (unused for ragged)
  int64_t num_tokens;   // total token count across the batch
  int64_t num_k_heads;
  int64_t num_v_heads;
  int64_t head_dim;
  int64_t group_size;
  int64_t num_slots;    // state rows (batch size, or pool size in pool mode)
  float scale;
  float l2norm_eps;
  int use_qk_l2norm;
  int has_initial_state;
  int has_output_state;
  int has_cu_seqlens;
  int has_state_indices;
  int has_output_state_indices;
  int cu_is_i64;
  int indices_is_i64;
  int out_indices_is_i64;
  int dt_bias_code;  // 0 = float32, 1 = float16, 2 = bfloat16
};

__host__ __device__ __forceinline__ float GdnSoftplus(float x) {
#ifdef __CUDA_ARCH__
  return x > 20.0f ? x : log1pf(expf(x));
#else
  return x > 20.0f ? x : std::log1p(std::exp(x));
#endif
}

__device__ __forceinline__ float WarpSumAll(float value) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

__device__ __forceinline__ int64_t LoadIndex(const void* ptr, int64_t idx, int is_i64) {
  return is_i64 ? static_cast<const int64_t*>(ptr)[idx]
                : static_cast<const int32_t*>(ptr)[idx];
}

__device__ __forceinline__ float LoadScalarF32(const void* ptr, int64_t idx, int code) {
  if (code == 0) {
    return static_cast<const float*>(ptr)[idx];
  }
  if (code == 1) {
    return __half2float(static_cast<const __half*>(ptr)[idx]);
  }
  return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
}

// One block = (batch * num_v_heads) x one tile of kWarpsPerBlock value rows.
// Each warp owns a single value row: its K-dim state slice lives in registers
// for the whole token loop, so the state is read from HBM once and written
// once per sequence.
template <typename T, int ITERS>
__global__ void GdnRecurrentKernel(const T* __restrict__ q, const T* __restrict__ k,
                                   const T* __restrict__ v, const T* __restrict__ a_ptr,
                                   const T* __restrict__ b_ptr, const float* __restrict__ a_log,
                                   const void* __restrict__ dt_bias,
                                   const float* __restrict__ initial_state,
                                   float* __restrict__ output_state, T* __restrict__ out,
                                   const void* __restrict__ cu_seqlens,
                                   const void* __restrict__ state_indices,
                                   const void* __restrict__ output_state_indices, GdnMeta meta) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int64_t hv = static_cast<int64_t>(blockIdx.x) % meta.num_v_heads;
  const int64_t batch = static_cast<int64_t>(blockIdx.x) / meta.num_v_heads;
  const int64_t v_idx = static_cast<int64_t>(blockIdx.y) * kWarpsPerBlock + warp;
  if (batch >= meta.batch || v_idx >= meta.head_dim) {
    return;
  }

  const int64_t D = meta.head_dim;
  const int64_t HV = meta.num_v_heads;
  const int64_t H = meta.num_k_heads;
  const int64_t hk = hv / meta.group_size;

  int64_t seq_start;
  int64_t seq_end;
  if (meta.has_cu_seqlens) {
    seq_start = LoadIndex(cu_seqlens, batch, meta.cu_is_i64);
    seq_end = LoadIndex(cu_seqlens, batch + 1, meta.cu_is_i64);
  } else {
    seq_start = batch * meta.seq_len;
    seq_end = seq_start + meta.seq_len;
  }
  seq_start = seq_start < 0 ? 0 : seq_start;
  seq_end = seq_end > meta.num_tokens ? meta.num_tokens : seq_end;
  seq_end = seq_end < seq_start ? seq_start : seq_end;

  int64_t in_slot = batch;
  int64_t out_slot = batch;
  if (meta.has_state_indices) {
    in_slot = LoadIndex(state_indices, batch, meta.indices_is_i64);
    out_slot = meta.has_output_state_indices
                   ? LoadIndex(output_state_indices, batch, meta.out_indices_is_i64)
                   : in_slot;
  }
  const bool in_active = in_slot >= 0 && in_slot < meta.num_slots;
  const bool out_active = out_slot >= 0 && out_slot < meta.num_slots;
  if (meta.has_state_indices && !in_active) {
    if (lane == 0) {
      const T zero = static_cast<T>(0.0f);
      for (int64_t t = seq_start; t < seq_end; ++t) {
        out[(t * HV + hv) * D + v_idx] = zero;
      }
    }
    return;
  }

  float s[ITERS];
#pragma unroll
  for (int r = 0; r < ITERS; ++r) {
    s[r] = 0.0f;
  }
  if (meta.has_initial_state) {
    const float* row = initial_state + ((in_slot * HV + hv) * D + v_idx) * D;
#pragma unroll
    for (int r = 0; r < ITERS; ++r) {
      const int64_t c = static_cast<int64_t>(lane) + r * kWarpSize;
      if (c < D) {
        s[r] = row[c];
      }
    }
  }

  const float neg_exp_a = -expf(a_log[hv]);
  const float dt_bias_val = LoadScalarF32(dt_bias, hv, meta.dt_bias_code);

  for (int64_t t = seq_start; t < seq_end; ++t) {
    const int64_t qk_base = (t * H + hk) * D;
    float q_reg[ITERS];
    float k_reg[ITERS];
    float q_sq = 0.0f;
    float k_sq = 0.0f;
#pragma unroll
    for (int r = 0; r < ITERS; ++r) {
      const int64_t c = static_cast<int64_t>(lane) + r * kWarpSize;
      if (c < D) {
        const float qv = static_cast<float>(q[qk_base + c]);
        const float kv = static_cast<float>(k[qk_base + c]);
        q_reg[r] = qv;
        k_reg[r] = kv;
        q_sq += qv * qv;
        k_sq += kv * kv;
      } else {
        q_reg[r] = 0.0f;
        k_reg[r] = 0.0f;
      }
    }
    if (meta.use_qk_l2norm) {
      const float q_inv = rsqrtf(WarpSumAll(q_sq) + meta.l2norm_eps);
      const float k_inv = rsqrtf(WarpSumAll(k_sq) + meta.l2norm_eps);
#pragma unroll
      for (int r = 0; r < ITERS; ++r) {
        q_reg[r] *= q_inv;
        k_reg[r] *= k_inv;
      }
    }

    const int64_t gv = t * HV + hv;
    const float av = static_cast<float>(a_ptr[gv]);
    const float bv = static_cast<float>(b_ptr[gv]);
    const float alpha = expf(neg_exp_a * GdnSoftplus(av + dt_bias_val));
    const float beta = 1.0f / (1.0f + expf(-bv));
    const float vv = static_cast<float>(v[gv * D + v_idx]);

    float dot_sk = 0.0f;
#pragma unroll
    for (int r = 0; r < ITERS; ++r) {
      s[r] *= alpha;
      dot_sk += s[r] * k_reg[r];
    }
    const float memory = WarpSumAll(dot_sk);
    const float delta = (vv - memory) * beta;

    float dot_sq = 0.0f;
#pragma unroll
    for (int r = 0; r < ITERS; ++r) {
      s[r] += delta * k_reg[r];
      dot_sq += s[r] * q_reg[r];
    }
    const float out_val = WarpSumAll(dot_sq) * meta.scale;
    if (lane == 0) {
      out[gv * D + v_idx] = static_cast<T>(out_val);
    }
  }

  if (meta.has_output_state && out_active) {
    float* row = output_state + ((out_slot * HV + hv) * D + v_idx) * D;
#pragma unroll
    for (int r = 0; r < ITERS; ++r) {
      const int64_t c = static_cast<int64_t>(lane) + r * kWarpSize;
      if (c < D) {
        row[c] = s[r];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Prefill precompute + streamlined recurrent kernel
//
// The fused kernel above recomputes the gates (softplus + exp) and the q/k L2
// normalization in every value-row warp for every token. For prefill (many
// tokens) that redundant transcendental work dominates. The two tiny kernels
// below compute per-token gates and normalized fp32 q/k once, and the
// streamlined recurrent kernel then only streams q/k and performs the
// delta-rule rank-1 update.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void GdnGatePrecomputeKernel(const T* __restrict__ a_ptr,
                                        const T* __restrict__ b_ptr,
                                        const float* __restrict__ a_log,
                                        const void* __restrict__ dt_bias, GdnMeta meta,
                                        float* __restrict__ alpha_out,
                                        float* __restrict__ beta_out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = meta.num_tokens * meta.num_v_heads;
  if (idx >= total) {
    return;
  }
  const int64_t hv = idx % meta.num_v_heads;
  const float neg_exp_a = -expf(a_log[hv]);
  const float dt_bias_val = LoadScalarF32(dt_bias, hv, meta.dt_bias_code);
  const float av = static_cast<float>(a_ptr[idx]);
  const float bv = static_cast<float>(b_ptr[idx]);
  alpha_out[idx] = expf(neg_exp_a * GdnSoftplus(av + dt_bias_val));
  beta_out[idx] = 1.0f / (1.0f + expf(-bv));
}

// One warp per (token, k head) row, lane-strided layout matching the recurrent
// kernel so the sum-of-squares reduction order (and result) is identical.
template <typename T, int ITERS>
__global__ void GdnQkNormKernel(const T* __restrict__ q, const T* __restrict__ k,
                                int64_t num_tokens, int64_t num_k_heads, int64_t head_dim,
                                float l2norm_eps, int use_l2norm, float* __restrict__ qn,
                                float* __restrict__ kn) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + warp;
  if (row >= num_tokens * num_k_heads) {
    return;
  }
  const int64_t base = row * head_dim;
  float q_reg[ITERS];
  float k_reg[ITERS];
  float q_sq = 0.0f;
  float k_sq = 0.0f;
#pragma unroll
  for (int r = 0; r < ITERS; ++r) {
    const int64_t c = static_cast<int64_t>(lane) + r * kWarpSize;
    if (c < head_dim) {
      const float qv = static_cast<float>(q[base + c]);
      const float kv = static_cast<float>(k[base + c]);
      q_reg[r] = qv;
      k_reg[r] = kv;
      q_sq += qv * qv;
      k_sq += kv * kv;
    } else {
      q_reg[r] = 0.0f;
      k_reg[r] = 0.0f;
    }
  }
  if (use_l2norm) {
    const float q_inv = rsqrtf(WarpSumAll(q_sq) + l2norm_eps);
    const float k_inv = rsqrtf(WarpSumAll(k_sq) + l2norm_eps);
#pragma unroll
    for (int r = 0; r < ITERS; ++r) {
      q_reg[r] *= q_inv;
      k_reg[r] *= k_inv;
    }
  }
#pragma unroll
  for (int r = 0; r < ITERS; ++r) {
    const int64_t c = static_cast<int64_t>(lane) + r * kWarpSize;
    if (c < head_dim) {
      qn[base + c] = q_reg[r];
      kn[base + c] = k_reg[r];
    }
  }
}

template <typename T, int ITERS, bool kVec4, int kRows>
__global__ void GdnRecurrentPrecomputedKernel(
    const float* __restrict__ qn, const float* __restrict__ kn, const T* __restrict__ v,
    const float* __restrict__ alpha_ptr, const float* __restrict__ beta_ptr,
    const float* __restrict__ initial_state, float* __restrict__ output_state,
    T* __restrict__ out, const void* __restrict__ cu_seqlens,
    const void* __restrict__ state_indices, const void* __restrict__ output_state_indices,
    GdnMeta meta) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int64_t hv = static_cast<int64_t>(blockIdx.x) % meta.num_v_heads;
  const int64_t batch = static_cast<int64_t>(blockIdx.x) / meta.num_v_heads;
  const int64_t v_base =
      (static_cast<int64_t>(blockIdx.y) * kWarpsPerBlock + warp) * kRows;
  if (batch >= meta.batch || v_base >= meta.head_dim) {
    return;
  }

  const int64_t D = meta.head_dim;
  const int64_t HV = meta.num_v_heads;
  const int64_t H = meta.num_k_heads;
  const int64_t hk = hv / meta.group_size;

  int64_t seq_start;
  int64_t seq_end;
  if (meta.has_cu_seqlens) {
    seq_start = LoadIndex(cu_seqlens, batch, meta.cu_is_i64);
    seq_end = LoadIndex(cu_seqlens, batch + 1, meta.cu_is_i64);
  } else {
    seq_start = batch * meta.seq_len;
    seq_end = seq_start + meta.seq_len;
  }
  seq_start = seq_start < 0 ? 0 : seq_start;
  seq_end = seq_end > meta.num_tokens ? meta.num_tokens : seq_end;
  seq_end = seq_end < seq_start ? seq_start : seq_end;

  int64_t in_slot = batch;
  int64_t out_slot = batch;
  if (meta.has_state_indices) {
    in_slot = LoadIndex(state_indices, batch, meta.indices_is_i64);
    out_slot = meta.has_output_state_indices
                   ? LoadIndex(output_state_indices, batch, meta.out_indices_is_i64)
                   : in_slot;
  }
  const bool out_active = out_slot >= 0 && out_slot < meta.num_slots;

  float s[kRows][ITERS];
#pragma unroll
  for (int ri = 0; ri < kRows; ++ri) {
#pragma unroll
    for (int r = 0; r < ITERS; ++r) {
      s[ri][r] = 0.0f;
    }
  }
  if (meta.has_initial_state) {
#pragma unroll
    for (int ri = 0; ri < kRows; ++ri) {
      const int64_t v_idx = v_base + ri;
      if (v_idx < D) {
        const float* row = initial_state + ((in_slot * HV + hv) * D + v_idx) * D;
        if constexpr (kVec4) {
          const float4 sv =
              *reinterpret_cast<const float4*>(row + static_cast<int64_t>(lane) * 4);
          s[ri][0] = sv.x;
          s[ri][1] = sv.y;
          s[ri][2] = sv.z;
          s[ri][3] = sv.w;
        } else {
#pragma unroll
          for (int r = 0; r < ITERS; ++r) {
            const int64_t c = static_cast<int64_t>(lane) + r * kWarpSize;
            if (c < D) {
              s[ri][r] = row[c];
            }
          }
        }
      }
    }
  }

  for (int64_t t = seq_start; t < seq_end; ++t) {
    const int64_t qk_base = (t * H + hk) * D;
    float q_reg[ITERS];
    float k_reg[ITERS];
    if constexpr (kVec4) {
      const float4 qv = *reinterpret_cast<const float4*>(qn + qk_base + lane * 4);
      const float4 kv = *reinterpret_cast<const float4*>(kn + qk_base + lane * 4);
      q_reg[0] = qv.x;
      q_reg[1] = qv.y;
      q_reg[2] = qv.z;
      q_reg[3] = qv.w;
      k_reg[0] = kv.x;
      k_reg[1] = kv.y;
      k_reg[2] = kv.z;
      k_reg[3] = kv.w;
    } else {
#pragma unroll
      for (int r = 0; r < ITERS; ++r) {
        const int64_t c = static_cast<int64_t>(lane) + r * kWarpSize;
        if (c < D) {
          q_reg[r] = qn[qk_base + c];
          k_reg[r] = kn[qk_base + c];
        } else {
          q_reg[r] = 0.0f;
          k_reg[r] = 0.0f;
        }
      }
    }

    const int64_t gv = t * HV + hv;
    const float alpha = alpha_ptr[gv];
    const float beta = beta_ptr[gv];
    float dot_sk[kRows];
#pragma unroll
    for (int ri = 0; ri < kRows; ++ri) {
      dot_sk[ri] = 0.0f;
#pragma unroll
      for (int r = 0; r < ITERS; ++r) {
        s[ri][r] *= alpha;
        dot_sk[ri] += s[ri][r] * k_reg[r];
      }
      dot_sk[ri] = WarpSumAll(dot_sk[ri]);
    }

    float delta[kRows];
#pragma unroll
    for (int ri = 0; ri < kRows; ++ri) {
      const int64_t v_idx = v_base + ri;
      const float vv =
          (v_idx < D) ? static_cast<float>(v[gv * D + v_idx]) : 0.0f;
      delta[ri] = (vv - dot_sk[ri]) * beta;
    }

    float dot_sq[kRows];
#pragma unroll
    for (int ri = 0; ri < kRows; ++ri) {
      dot_sq[ri] = 0.0f;
#pragma unroll
      for (int r = 0; r < ITERS; ++r) {
        s[ri][r] += delta[ri] * k_reg[r];
        dot_sq[ri] += s[ri][r] * q_reg[r];
      }
      dot_sq[ri] = WarpSumAll(dot_sq[ri]) * meta.scale;
    }
    if (lane == 0) {
#pragma unroll
      for (int ri = 0; ri < kRows; ++ri) {
        const int64_t v_idx = v_base + ri;
        if (v_idx < D) {
          out[gv * D + v_idx] = static_cast<T>(dot_sq[ri]);
        }
      }
    }
  }

  if (meta.has_output_state && out_active) {
#pragma unroll
    for (int ri = 0; ri < kRows; ++ri) {
      const int64_t v_idx = v_base + ri;
      if (v_idx < D) {
        float* row = output_state + ((out_slot * HV + hv) * D + v_idx) * D;
        if constexpr (kVec4) {
          *reinterpret_cast<float4*>(row + static_cast<int64_t>(lane) * 4) =
              make_float4(s[ri][0], s[ri][1], s[ri][2], s[ri][3]);
        } else {
#pragma unroll
          for (int r = 0; r < ITERS; ++r) {
            const int64_t c = static_cast<int64_t>(lane) + r * kWarpSize;
            if (c < D) {
              row[c] = s[ri][r];
            }
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Chunked prefill kernel (WY representation, chunk = kChunkSize)
//
// Within a chunk, with inclusive decay gcum_i = sum_{l<=i} g_l, gamma_i =
// exp(gcum_i) and strict lower L[i,j] = beta_i * (k_i . k_j), the gated delta
// rule is rewritten as two triangular solves
//   (I + L) W = beta * K
//   Uhat_i = beta_i * v_i - sum_{j<i} L[i,j] exp(gcum_i - gcum_j) Uhat_j
// and the chunk output / state update become dense matrix products:
//   B[v,j] = sum_k S[v,k] W[j,k]
//   o_i    = scale * (gamma_i * (S q_i - sum_{j<=i} (q_i . k_j) B[:,j])
//                     + sum_{j<=i} (q_i . k_j) exp(gcum_i - gcum_j) Uhat_j)
//   S_new  = gamma_last * S
//            + sum_j (exp(gcum_last - gcum_j) Uhat_j - gamma_last B[:,j]) k_j^T
// Only exp(non-positive) ratios appear, so the formulation stays stable when
// the decay is strong. One block handles one (batch, value head); the state
// lives in a fp32 workspace (read/written once per chunk) and shared memory
// holds the chunk K/Q/W/Uhat tiles plus the small C x C matrices.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void GdnChunkedPrefillKernel(
    const float* __restrict__ qn, const float* __restrict__ kn, const T* __restrict__ v,
    const T* __restrict__ a_ptr, const T* __restrict__ b_ptr, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, const float* __restrict__ initial_state,
    float* __restrict__ output_state, T* __restrict__ out, float* __restrict__ state_work,
    const void* __restrict__ cu_seqlens, GdnMeta meta) {
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t hv = static_cast<int64_t>(blockIdx.x) % meta.num_v_heads;
  const int64_t batch = static_cast<int64_t>(blockIdx.x) / meta.num_v_heads;
  const int64_t D = meta.head_dim;
  const int64_t HV = meta.num_v_heads;
  const int64_t H = meta.num_k_heads;
  const int64_t hk = hv / meta.group_size;
  constexpr int C = kChunkSize;
  constexpr int VT = 32;
  const int Di = static_cast<int>(D);
  const int Dp = Di + 1;
  const int Cp = C + 1;
  constexpr int VTp = VT + 1;
  const int v_base = static_cast<int>(blockIdx.y) * VT;
  const int v_count = (Di - v_base) < VT ? (Di - v_base) : VT;

  extern __shared__ float smem[];
  float* Ks = smem;                 // [C][Dp]
  float* Qs = Ks + C * Dp;          // [C][Dp]
  float* Ws = Qs + C * Dp;          // [C][Dp]
  float* Ls = Ws + C * Dp;          // [C][Cp]  strict-lower L, then G
  float* Es = Ls + C * Cp;          // [C][Cp]  exp(g_i - g_j), then G * exp(g_i - g_j)
  float* Us = Es + C * Cp;          // [C][VTp] Uhat for this value tile
  float* Bs = Us + C * VTp;         // [VT][Cp]
  float* Ss = Bs + VT * Cp;         // [VT][Dp] state rows for this value tile
  float* gcum_s = Ss + VT * Dp;     // [C]
  float* gamma_s = gcum_s + C;      // [C]
  float* beta_s = gamma_s + C;      // [C]
  float* decay_s = beta_s + C;      // [C] exp(g_last - g_j)

  const float* init_base = initial_state + (batch * HV + hv) * D * D;
  for (int idx = tid; idx < v_count * Di; idx += kChunkThreads) {
    const int vt = idx / Di;
    const int kk = idx % Di;
    const int vi = v_base + vt;
    Ss[vt * Dp + kk] = meta.has_initial_state ? init_base[vi * Di + kk] : 0.0f;
  }

  int64_t seq_start;
  int64_t seq_end;
  if (meta.has_cu_seqlens) {
    seq_start = LoadIndex(cu_seqlens, batch, meta.cu_is_i64);
    seq_end = LoadIndex(cu_seqlens, batch + 1, meta.cu_is_i64);
  } else {
    seq_start = batch * meta.seq_len;
    seq_end = seq_start + meta.seq_len;
  }
  seq_start = seq_start < 0 ? 0 : seq_start;
  seq_end = seq_end > meta.num_tokens ? meta.num_tokens : seq_end;
  seq_end = seq_end < seq_start ? seq_start : seq_end;

  const float neg_exp_a = -expf(a_log[hv]);
  const float dt_bias_val = LoadScalarF32(dt_bias, hv, meta.dt_bias_code);

  for (int64_t chunk_start = seq_start; chunk_start < seq_end; chunk_start += C) {
    const int n = static_cast<int>(
        (seq_end - chunk_start) < C ? (seq_end - chunk_start) : C);

    for (int idx = tid; idx < n * Di; idx += kChunkThreads) {
      const int i = idx / Di;
      const int d = idx % Di;
      const int64_t t = chunk_start + i;
      const int64_t base = (t * H + hk) * D + d;
      Ks[i * Dp + d] = kn[base];
      Qs[i * Dp + d] = qn[base];
    }
    if (tid == 0) {
      float gsum = 0.0f;
      for (int i = 0; i < n; ++i) {
        const int64_t t = chunk_start + i;
        const int64_t gv = t * HV + hv;
        const float av = static_cast<float>(a_ptr[gv]);
        const float bv = static_cast<float>(b_ptr[gv]);
        gsum += neg_exp_a * GdnSoftplus(av + dt_bias_val);
        gcum_s[i] = gsum;
        gamma_s[i] = expf(gsum);
        beta_s[i] = 1.0f / (1.0f + expf(-bv));
      }
      const float g_last = gcum_s[n - 1];
      for (int j = 0; j < n; ++j) {
        decay_s[j] = expf(g_last - gcum_s[j]);
      }
    }
    __syncthreads();

    // Strict-lower L[i,j] = beta_i * (k_i . k_j) and decay E[i,j].
    for (int base = tid; base < n * n; base += 4 * kChunkThreads) {
      int ii[4], jj[4];
      bool valid[4];
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int idx = base + t * kChunkThreads;
        valid[t] = idx < n * n;
        if (valid[t]) {
          ii[t] = idx / n;
          jj[t] = idx % n;
        }
      }
      for (int d = 0; d < Di; ++d) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (valid[t] && jj[t] < ii[t]) {
            acc[t] += Ks[ii[t] * Dp + d] * Ks[jj[t] * Dp + d];
          }
        }
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (!valid[t]) {
          continue;
        }
        const int i = ii[t];
        const int j = jj[t];
        float l = 0.0f;
        float e = 0.0f;
        if (j < i) {
          l = beta_s[i] * acc[t];
          e = expf(gcum_s[i] - gcum_s[j]);
        } else if (j == i) {
          e = 1.0f;
        }
        Ls[i * Cp + j] = l;
        Es[i * Cp + j] = e;
      }
    }
    __syncthreads();

    // Solve (I + L) W = beta * K for the full key dim and
    // (I + L) Uhat = beta * V for this value tile. Each dimension is an
    // independent triangular recurrence, so one thread owns one d/vt across
    // all rows with no synchronization inside the i loop.
    if (tid < Di) {
      const int d = tid;
      for (int i = 0; i < n; ++i) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int j = 0;
        for (; j + 3 < i; j += 4) {
          s0 += Ls[i * Cp + j] * Ws[j * Dp + d];
          s1 += Ls[i * Cp + j + 1] * Ws[(j + 1) * Dp + d];
          s2 += Ls[i * Cp + j + 2] * Ws[(j + 2) * Dp + d];
          s3 += Ls[i * Cp + j + 3] * Ws[(j + 3) * Dp + d];
        }
        for (; j < i; ++j) {
          s0 += Ls[i * Cp + j] * Ws[j * Dp + d];
        }
        Ws[i * Dp + d] = beta_s[i] * Ks[i * Dp + d] - ((s0 + s1) + (s2 + s3));
      }
    } else if (tid < Di + VT) {
      const int vt = tid - Di;
      if (vt < v_count) {
        const int vi = v_base + vt;
        for (int i = 0; i < n; ++i) {
          const int64_t gv = (chunk_start + i) * HV + hv;
          float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
          int j = 0;
          for (; j + 3 < i; j += 4) {
            s0 += Ls[i * Cp + j] * Es[i * Cp + j] * Us[j * VTp + vt];
            s1 += Ls[i * Cp + j + 1] * Es[i * Cp + j + 1] * Us[(j + 1) * VTp + vt];
            s2 += Ls[i * Cp + j + 2] * Es[i * Cp + j + 2] * Us[(j + 2) * VTp + vt];
            s3 += Ls[i * Cp + j + 3] * Es[i * Cp + j + 3] * Us[(j + 3) * VTp + vt];
          }
          for (; j < i; ++j) {
            s0 += Ls[i * Cp + j] * Es[i * Cp + j] * Us[j * VTp + vt];
          }
          const float rhs = beta_s[i] * static_cast<float>(v[gv * D + vi]);
          Us[i * VTp + vt] = rhs - ((s0 + s1) + (s2 + s3));
        }
      }
    }
    __syncthreads();

    // G[i,j] = q_i . k_j (j <= i); overwrite Es with G * E.
    for (int base = tid; base < n * n; base += 4 * kChunkThreads) {
      int ii[4], jj[4];
      bool valid[4];
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int idx = base + t * kChunkThreads;
        valid[t] = idx < n * n;
        if (valid[t]) {
          ii[t] = idx / n;
          jj[t] = idx % n;
        }
      }
      for (int d = 0; d < Di; ++d) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (valid[t] && jj[t] <= ii[t]) {
            acc[t] += Qs[ii[t] * Dp + d] * Ks[jj[t] * Dp + d];
          }
        }
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (!valid[t]) {
          continue;
        }
        const int i = ii[t];
        const int j = jj[t];
        if (j <= i) {
          Ls[i * Cp + j] = acc[t];
          Es[i * Cp + j] = acc[t] * Es[i * Cp + j];
        } else {
          Ls[i * Cp + j] = 0.0f;
          Es[i * Cp + j] = 0.0f;
        }
      }
    }

    // B[vt,j] = S[vt,:] . W[j,:] (4 outputs per thread, 4-way ILP).
    for (int base = tid; base < n * v_count; base += 4 * kChunkThreads) {
      int jv[4], vtv[4];
      bool valid[4];
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int idx = base + t * kChunkThreads;
        valid[t] = idx < n * v_count;
        if (valid[t]) {
          jv[t] = idx / v_count;
          vtv[t] = idx % v_count;
        }
      }
      for (int k = 0; k < Di; ++k) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (valid[t]) {
            acc[t] += Ss[vtv[t] * Dp + k] * Ws[jv[t] * Dp + k];
          }
        }
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (valid[t]) {
          Bs[vtv[t] * Cp + jv[t]] = acc[t];
        }
      }
    }
    __syncthreads();

    // Output for this value tile.
    for (int base = tid; base < n * v_count; base += 4 * kChunkThreads) {
      int iv[4], vtv[4];
      bool valid[4];
      float dotq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float sub[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float add[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      int max_i = 0;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int idx = base + t * kChunkThreads;
        valid[t] = idx < n * v_count;
        if (valid[t]) {
          iv[t] = idx / v_count;
          vtv[t] = idx % v_count;
          if (iv[t] > max_i) {
            max_i = iv[t];
          }
        }
      }
      for (int k = 0; k < Di; ++k) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (valid[t]) {
            dotq[t] += Ss[vtv[t] * Dp + k] * Qs[iv[t] * Dp + k];
          }
        }
      }
      for (int j = 0; j <= max_i; ++j) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (valid[t] && j <= iv[t]) {
            const int i = iv[t];
            const int vt = vtv[t];
            sub[t] += Ls[i * Cp + j] * Bs[vt * Cp + j];
            add[t] += Es[i * Cp + j] * Us[j * VTp + vt];
          }
        }
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (valid[t]) {
          const int i = iv[t];
          const int vt = vtv[t];
          const float val = meta.scale * (gamma_s[i] * (dotq[t] - sub[t]) + add[t]);
          const int64_t tt = chunk_start + i;
          out[(tt * HV + hv) * D + v_base + vt] = static_cast<T>(val);
        }
      }
    }
    __syncthreads();

    // Update the value-tile rows of the recurrent state.
    const float gamma_last = gamma_s[n - 1];
    for (int base = tid; base < v_count * Di; base += 4 * kChunkThreads) {
      int vtv[4], kkv[4];
      bool valid[4];
      float val[4];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int idx = base + t * kChunkThreads;
        valid[t] = idx < v_count * Di;
        if (valid[t]) {
          vtv[t] = idx / Di;
          kkv[t] = idx % Di;
          val[t] = gamma_last * Ss[vtv[t] * Dp + kkv[t]];
        }
      }
      for (int j = 0; j < n; ++j) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (valid[t]) {
            const int vt = vtv[t];
            const float coef = Us[j * VTp + vt] * decay_s[j] - gamma_last * Bs[vt * Cp + j];
            val[t] += coef * Ks[j * Dp + kkv[t]];
          }
        }
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (valid[t]) {
          Ss[vtv[t] * Dp + kkv[t]] = val[t];
        }
      }
    }
    __syncthreads();
  }

  if (meta.has_output_state) {
    float* dst = output_state + (batch * HV + hv) * D * D;
    for (int idx = tid; idx < v_count * Di; idx += kChunkThreads) {
      const int vt = idx / Di;
      const int kk = idx % Di;
      const int vi = v_base + vt;
      dst[vi * Di + kk] = Ss[vt * Dp + kk];
    }
  }
}

template <typename scalar_t, int ITERS>
void LaunchGdnKernel(const scalar_t* q, const scalar_t* k, const scalar_t* v,
                     const scalar_t* a_ptr, const scalar_t* b_ptr, const float* a_log,
                     const void* dt_bias, const float* initial_state, float* output_state,
                     scalar_t* out, const void* cu_seqlens, const void* state_indices,
                     const void* output_state_indices, const GdnMeta& meta,
                     cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned int>(meta.batch * meta.num_v_heads),
                  static_cast<unsigned int>(CeilDiv(meta.head_dim, kWarpsPerBlock)));
  GdnRecurrentKernel<scalar_t, ITERS><<<grid, kWarpsPerBlock * kWarpSize, 0, stream>>>(
      q, k, v, a_ptr, b_ptr, a_log, dt_bias, initial_state, output_state, out, cu_seqlens,
      state_indices, output_state_indices, meta);
}

template <typename scalar_t, int ITERS, bool kVec4, int kRows>
void LaunchGdnPrecomputed(const scalar_t* q, const scalar_t* k, const scalar_t* v,
                          const scalar_t* a_ptr, const scalar_t* b_ptr, const float* a_log,
                          const void* dt_bias, const float* initial_state, float* output_state,
                          scalar_t* out, const void* cu_seqlens, const void* state_indices,
                          const void* output_state_indices, const GdnMeta& meta, float* qn,
                          float* kn, float* alpha, float* beta, cudaStream_t stream) {
  const int64_t gate_total = meta.num_tokens * meta.num_v_heads;
  GdnGatePrecomputeKernel<scalar_t>
      <<<NumBlocks(gate_total), kThreadsPerBlock, 0, stream>>>(a_ptr, b_ptr, a_log, dt_bias, meta,
                                                               alpha, beta);
  constexpr int kNormWarps = 4;
  const int64_t norm_rows = meta.num_tokens * meta.num_k_heads;
  GdnQkNormKernel<scalar_t, ITERS>
      <<<static_cast<unsigned int>(CeilDiv(norm_rows, kNormWarps)), kNormWarps * kWarpSize, 0,
         stream>>>(q, k, meta.num_tokens, meta.num_k_heads, meta.head_dim, meta.l2norm_eps,
                   meta.use_qk_l2norm, qn, kn);
  const dim3 grid(static_cast<unsigned int>(meta.batch * meta.num_v_heads),
                  static_cast<unsigned int>(CeilDiv(meta.head_dim, kWarpsPerBlock * kRows)));
  GdnRecurrentPrecomputedKernel<scalar_t, ITERS, kVec4, kRows>
      <<<grid, kWarpsPerBlock * kWarpSize, 0, stream>>>(
          qn, kn, v, alpha, beta, initial_state, output_state, out, cu_seqlens, state_indices,
          output_state_indices, meta);
}

template <typename scalar_t, int ITERS>
void LaunchGdnChunked(const scalar_t* q, const scalar_t* k, const scalar_t* v,
                      const scalar_t* a_ptr, const scalar_t* b_ptr, const float* a_log,
                      const void* dt_bias, const float* initial_state, float* output_state,
                      scalar_t* out, const void* cu_seqlens, float* state_work, float* qn,
                      float* kn, const GdnMeta& meta, cudaStream_t stream) {
  constexpr int kNormWarps = 4;
  const int64_t norm_rows = meta.num_tokens * meta.num_k_heads;
  GdnQkNormKernel<scalar_t, ITERS>
      <<<static_cast<unsigned int>(CeilDiv(norm_rows, kNormWarps)), kNormWarps * kWarpSize, 0,
         stream>>>(q, k, meta.num_tokens, meta.num_k_heads, meta.head_dim, meta.l2norm_eps,
                   meta.use_qk_l2norm, qn, kn);
  constexpr int kVT = 32;
  const int64_t D = meta.head_dim;
  const int64_t Dp = D + 1;
  const int64_t Cp = kChunkSize + 1;
  const int64_t VTp = kVT + 1;
  const int64_t smem_floats =
      3 * kChunkSize * Dp + 2 * kChunkSize * Cp + kChunkSize * VTp + kVT * Cp + kVT * Dp +
      4 * kChunkSize;
  const int64_t smem_bytes = smem_floats * static_cast<int64_t>(sizeof(float));
  if (smem_bytes > 48 * 1024) {
    cudaFuncSetAttribute(GdnChunkedPrefillKernel<scalar_t>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem_bytes));
  }
  const dim3 grid(static_cast<unsigned int>(meta.batch * meta.num_v_heads),
                  static_cast<unsigned int>(CeilDiv(D, kVT)));
  GdnChunkedPrefillKernel<scalar_t>
      <<<grid, kChunkThreads, static_cast<size_t>(smem_bytes), stream>>>(
          qn, kn, v, a_ptr, b_ptr, a_log, dt_bias, initial_state, output_state, out, state_work,
          cu_seqlens, meta);
}

template <typename scalar_t>
void DispatchGdnCuda(const scalar_t* q, const scalar_t* k, const scalar_t* v,
                     const scalar_t* a_ptr, const scalar_t* b_ptr, const float* a_log,
                     const void* dt_bias, const float* initial_state, float* output_state,
                     scalar_t* out, const void* cu_seqlens, const void* state_indices,
                     const void* output_state_indices, const GdnMeta& meta, float* qn,
                     float* kn, float* alpha, float* beta, float* state_work,
                     cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    const int64_t D = meta.head_dim;
    const bool precompute = qn != nullptr;
    const bool use_chunked =
        precompute && state_work != nullptr && D <= 128 &&
        std::getenv("TINYOPS_GDN_CHUNKED_PREFILL") != nullptr;
    if (use_chunked) {
      if (D <= kWarpSize) {
        LaunchGdnChunked<scalar_t, 1>(q, k, v, a_ptr, b_ptr, a_log, dt_bias, initial_state,
                                      output_state, out, cu_seqlens, state_work, qn, kn, meta,
                                      stream);
      } else if (D <= 2 * kWarpSize) {
        LaunchGdnChunked<scalar_t, 2>(q, k, v, a_ptr, b_ptr, a_log, dt_bias, initial_state,
                                      output_state, out, cu_seqlens, state_work, qn, kn, meta,
                                      stream);
      } else {
        LaunchGdnChunked<scalar_t, 4>(q, k, v, a_ptr, b_ptr, a_log, dt_bias, initial_state,
                                      output_state, out, cu_seqlens, state_work, qn, kn, meta,
                                      stream);
      }
    } else if (precompute && D == 128) {
      LaunchGdnPrecomputed<scalar_t, 4, true, 1>(q, k, v, a_ptr, b_ptr, a_log, dt_bias,
                                                 initial_state, output_state, out, cu_seqlens,
                                                 state_indices, output_state_indices, meta, qn, kn,
                                                 alpha, beta, stream);
    } else if (precompute) {
      if (D <= kWarpSize) {
        LaunchGdnPrecomputed<scalar_t, 1, false, 1>(q, k, v, a_ptr, b_ptr, a_log, dt_bias,
                                                    initial_state, output_state, out, cu_seqlens,
                                                    state_indices, output_state_indices, meta, qn,
                                                    kn, alpha, beta, stream);
      } else if (D <= 2 * kWarpSize) {
        LaunchGdnPrecomputed<scalar_t, 2, false, 1>(q, k, v, a_ptr, b_ptr, a_log, dt_bias,
                                                    initial_state, output_state, out, cu_seqlens,
                                                    state_indices, output_state_indices, meta, qn,
                                                    kn, alpha, beta, stream);
      } else if (D <= 4 * kWarpSize) {
        LaunchGdnPrecomputed<scalar_t, 4, false, 1>(q, k, v, a_ptr, b_ptr, a_log, dt_bias,
                                                    initial_state, output_state, out, cu_seqlens,
                                                    state_indices, output_state_indices, meta, qn,
                                                    kn, alpha, beta, stream);
      } else {
        LaunchGdnPrecomputed<scalar_t, 8, false, 1>(q, k, v, a_ptr, b_ptr, a_log, dt_bias,
                                                    initial_state, output_state, out, cu_seqlens,
                                                    state_indices, output_state_indices, meta, qn,
                                                    kn, alpha, beta, stream);
      }
    } else if (D <= kWarpSize) {
      LaunchGdnKernel<scalar_t, 1>(q, k, v, a_ptr, b_ptr, a_log, dt_bias, initial_state,
                                   output_state, out, cu_seqlens, state_indices,
                                   output_state_indices, meta, stream);
    } else if (D <= 2 * kWarpSize) {
      LaunchGdnKernel<scalar_t, 2>(q, k, v, a_ptr, b_ptr, a_log, dt_bias, initial_state,
                                   output_state, out, cu_seqlens, state_indices,
                                   output_state_indices, meta, stream);
    } else if (D <= 4 * kWarpSize) {
      LaunchGdnKernel<scalar_t, 4>(q, k, v, a_ptr, b_ptr, a_log, dt_bias, initial_state,
                                   output_state, out, cu_seqlens, state_indices,
                                   output_state_indices, meta, stream);
    } else {
      LaunchGdnKernel<scalar_t, 8>(q, k, v, a_ptr, b_ptr, a_log, dt_bias, initial_state,
                                   output_state, out, cu_seqlens, state_indices,
                                   output_state_indices, meta, stream);
    }
  }
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
inline int64_t HostIndex(const torch::Tensor& tensor, int64_t idx) {
  if (tensor.scalar_type() == at::kLong) {
    return tensor.data_ptr<int64_t>()[idx];
  }
  return tensor.data_ptr<int32_t>()[idx];
}

template <typename scalar_t>
void AttentionGdnCpuImpl(const scalar_t* q, const scalar_t* k, const scalar_t* v,
                         const scalar_t* a_ptr, const scalar_t* b_ptr, const float* a_log,
                         const float* dt_bias, const float* initial_state, float* output_state,
                         scalar_t* out, const torch::Tensor* cu_seqlens,
                         const torch::Tensor* state_indices,
                         const torch::Tensor* output_state_indices, const GdnMeta& meta) {
  const int64_t D = meta.head_dim;
  const int64_t HV = meta.num_v_heads;
  const int64_t H = meta.num_k_heads;
  for (int64_t batch = 0; batch < meta.batch; ++batch) {
    int64_t seq_start;
    int64_t seq_end;
    if (meta.has_cu_seqlens) {
      seq_start = HostIndex(*cu_seqlens, batch);
      seq_end = HostIndex(*cu_seqlens, batch + 1);
    } else {
      seq_start = batch * meta.seq_len;
      seq_end = seq_start + meta.seq_len;
    }
    seq_start = std::max<int64_t>(seq_start, 0);
    seq_end = std::min<int64_t>(seq_end, meta.num_tokens);
    seq_end = std::max(seq_end, seq_start);

    int64_t in_slot = batch;
    int64_t out_slot = batch;
    if (meta.has_state_indices) {
      in_slot = HostIndex(*state_indices, batch);
      out_slot = meta.has_output_state_indices ? HostIndex(*output_state_indices, batch)
                                               : in_slot;
    }
    const bool in_active = in_slot >= 0 && in_slot < meta.num_slots;
    const bool out_active = out_slot >= 0 && out_slot < meta.num_slots;
    if (meta.has_state_indices && !in_active) {
      for (int64_t t = seq_start; t < seq_end; ++t) {
        for (int64_t hv = 0; hv < HV; ++hv) {
          for (int64_t d = 0; d < D; ++d) {
            out[(t * HV + hv) * D + d] = static_cast<scalar_t>(0.0f);
          }
        }
      }
      continue;
    }

    for (int64_t hv = 0; hv < HV; ++hv) {
      const int64_t hk = hv / meta.group_size;
      std::vector<float> state(static_cast<size_t>(D * D), 0.0f);
      if (meta.has_initial_state) {
        const float* src = initial_state + (in_slot * HV + hv) * D * D;
        std::copy(src, src + D * D, state.begin());
      }
      std::vector<float> qn(static_cast<size_t>(D));
      std::vector<float> kn(static_cast<size_t>(D));
      const float neg_exp_a = -std::exp(a_log[hv]);
      for (int64_t t = seq_start; t < seq_end; ++t) {
        const int64_t qk_base = (t * H + hk) * D;
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (int64_t d = 0; d < D; ++d) {
          const float qv = static_cast<float>(q[qk_base + d]);
          const float kv = static_cast<float>(k[qk_base + d]);
          qn[d] = qv;
          kn[d] = kv;
          q_sq += qv * qv;
          k_sq += kv * kv;
        }
        if (meta.use_qk_l2norm) {
          const float q_inv = 1.0f / std::sqrt(q_sq + meta.l2norm_eps);
          const float k_inv = 1.0f / std::sqrt(k_sq + meta.l2norm_eps);
          for (int64_t d = 0; d < D; ++d) {
            qn[d] *= q_inv;
            kn[d] *= k_inv;
          }
        }
        const int64_t gv = t * HV + hv;
        const float av = static_cast<float>(a_ptr[gv]);
        const float bv = static_cast<float>(b_ptr[gv]);
        const float alpha = std::exp(neg_exp_a * GdnSoftplus(av + dt_bias[hv]));
        const float beta = 1.0f / (1.0f + std::exp(-bv));
        for (int64_t vi = 0; vi < D; ++vi) {
          float* hrow = state.data() + vi * D;
          const float vv = static_cast<float>(v[gv * D + vi]);
          float memory = 0.0f;
          for (int64_t d = 0; d < D; ++d) {
            hrow[d] *= alpha;
            memory += hrow[d] * kn[d];
          }
          const float delta = (vv - memory) * beta;
          float o_dot = 0.0f;
          for (int64_t d = 0; d < D; ++d) {
            hrow[d] += delta * kn[d];
            o_dot += hrow[d] * qn[d];
          }
          out[gv * D + vi] = static_cast<scalar_t>(o_dot * meta.scale);
        }
      }
      if (meta.has_output_state && out_active) {
        float* dst = output_state + (out_slot * HV + hv) * D * D;
        std::copy(state.begin(), state.end(), dst);
      }
    }
  }
}

}  // namespace

std::vector<torch::Tensor> AttentionGdn(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& a_log,
    const torch::Tensor& dt_bias, double scale, bool use_qk_l2norm, double l2norm_eps,
    const std::optional<torch::Tensor>& initial_state_opt,
    const std::optional<torch::Tensor>& output_state_opt,
    const std::optional<torch::Tensor>& cu_seqlens_opt,
    const std::optional<torch::Tensor>& state_indices_opt,
    const std::optional<torch::Tensor>& output_state_indices_opt) {
  TORCH_CHECK(q.is_cpu() || q.is_cuda(),
              "tinyops.attention_gdn: expected a CPU or CUDA tensor, got device ", q.device());
  TORCH_CHECK(q.dim() == 3 || q.dim() == 4,
              "tinyops.attention_gdn: q must be 3-D (ragged) or 4-D (padded), got ", q.sizes());
  TORCH_CHECK(k.sizes() == q.sizes(), "tinyops.attention_gdn: k must have the same shape as q, got ",
              k.sizes(), " vs ", q.sizes());
  TORCH_CHECK(v.dim() == q.dim(), "tinyops.attention_gdn: v must have the same rank as q, got ",
              v.sizes());
  for (int64_t i = 0; i + 2 < q.dim(); ++i) {
    TORCH_CHECK(v.size(i) == q.size(i), "tinyops.attention_gdn: v leading dim ", i, " is ",
                v.size(i), " but q is ", q.size(i));
  }
  const int64_t num_k_heads = q.size(-2);
  const int64_t head_dim = q.size(-1);
  const int64_t num_v_heads = v.size(-2);
  TORCH_CHECK(head_dim > 0 && num_k_heads > 0 && num_v_heads > 0,
              "tinyops.attention_gdn: head_dim and head counts must be > 0");
  TORCH_CHECK(v.size(-1) == head_dim, "tinyops.attention_gdn: v head dim ", v.size(-1),
              " must match q head dim ", head_dim);
  TORCH_CHECK(head_dim <= 256, "tinyops.attention_gdn: head_dim must be <= 256, got ", head_dim);
  TORCH_CHECK(num_v_heads % num_k_heads == 0, "tinyops.attention_gdn: num_value_heads ",
              num_v_heads, " must be a multiple of num_key_heads ", num_k_heads);

  auto is_half_like = [](at::ScalarType t) {
    return t == at::kFloat || t == at::kHalf || t == at::kBFloat16;
  };
  TORCH_CHECK(is_half_like(q.scalar_type()), "tinyops.attention_gdn: unsupported dtype ",
              q.scalar_type(), " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type() &&
                  a.scalar_type() == q.scalar_type() && b.scalar_type() == q.scalar_type(),
              "tinyops.attention_gdn: q, k, v, a and b must share the same dtype");
  TORCH_CHECK(a_log.scalar_type() == at::kFloat,
              "tinyops.attention_gdn: a_log must be float32, got ", a_log.scalar_type());
  TORCH_CHECK(is_half_like(dt_bias.scalar_type()),
              "tinyops.attention_gdn: dt_bias must be float32, float16 or bfloat16, got ",
              dt_bias.scalar_type());

  const torch::Tensor* inputs[] = {&q, &k, &v, &a, &b, &a_log, &dt_bias};
  const char* input_names[] = {"q", "k", "v", "a", "b", "a_log", "dt_bias"};
  for (int i = 0; i < 7; ++i) {
    TORCH_CHECK(inputs[i]->device() == q.device(), "tinyops.attention_gdn: ", input_names[i],
                " must be on the same device as q");
    TORCH_CHECK(inputs[i]->is_contiguous(), "tinyops.attention_gdn: ", input_names[i],
                " must be contiguous");
  }

  std::vector<int64_t> gate_shape(q.sizes().begin(), q.sizes().end() - 2);
  gate_shape.push_back(num_v_heads);
  TORCH_CHECK(a.sizes() == gate_shape && b.sizes() == gate_shape,
              "tinyops.attention_gdn: a and b must have shape ", gate_shape, ", got a=", a.sizes(),
              " b=", b.sizes());
  TORCH_CHECK(a_log.dim() == 1 && a_log.size(0) == num_v_heads,
              "tinyops.attention_gdn: a_log must have shape (", num_v_heads, ",), got ",
              a_log.sizes());
  TORCH_CHECK(dt_bias.dim() == 1 && dt_bias.size(0) == num_v_heads,
              "tinyops.attention_gdn: dt_bias must have shape (", num_v_heads, ",), got ",
              dt_bias.sizes());

  const bool ragged = q.dim() == 3;
  TORCH_CHECK(ragged == cu_seqlens_opt.has_value(),
              "tinyops.attention_gdn: 3-D (ragged) inputs require cu_seqlens and 4-D (padded) "
              "inputs must not pass cu_seqlens");
  int64_t batch = 0;
  int64_t num_tokens = 0;
  if (ragged) {
    const torch::Tensor& cu = *cu_seqlens_opt;
    TORCH_CHECK(cu.dim() == 1 && cu.size(0) >= 1,
                "tinyops.attention_gdn: cu_seqlens must be a 1-D tensor with at least one "
                "element, got ", cu.sizes());
    TORCH_CHECK(cu.scalar_type() == at::kInt || cu.scalar_type() == at::kLong,
                "tinyops.attention_gdn: cu_seqlens must be int32 or int64, got ",
                cu.scalar_type());
    TORCH_CHECK(cu.is_contiguous(), "tinyops.attention_gdn: cu_seqlens must be contiguous");
    TORCH_CHECK(cu.device() == q.device(),
                "tinyops.attention_gdn: cu_seqlens must be on the same device as q");
    batch = cu.size(0) - 1;
    num_tokens = q.size(0);
  } else {
    batch = q.size(0);
    num_tokens = batch * q.size(1);
  }

  const bool has_indices = state_indices_opt.has_value();
  TORCH_CHECK(!output_state_indices_opt.has_value() || has_indices,
              "tinyops.attention_gdn: output_state_indices requires state_indices");
  TORCH_CHECK(!has_indices || (q.dim() == 4 && q.size(1) == 1),
              "tinyops.attention_gdn: state_indices is only supported for decode with q shape "
              "(B, 1, H, D)");
  int64_t num_slots = batch;
  if (has_indices) {
    const torch::Tensor& idx = *state_indices_opt;
    TORCH_CHECK(idx.dim() == 1 && idx.size(0) == batch,
                "tinyops.attention_gdn: state_indices must have shape (", batch, ",), got ",
                idx.sizes());
    TORCH_CHECK(idx.scalar_type() == at::kInt || idx.scalar_type() == at::kLong,
                "tinyops.attention_gdn: state_indices must be int32 or int64, got ",
                idx.scalar_type());
    TORCH_CHECK(idx.is_contiguous(), "tinyops.attention_gdn: state_indices must be contiguous");
    TORCH_CHECK(idx.device() == q.device(),
                "tinyops.attention_gdn: state_indices must be on the same device as q");
    TORCH_CHECK(!output_state_opt.has_value(),
                "tinyops.attention_gdn: state_indices updates the pool in place; output_state "
                "must be None");
    if (output_state_indices_opt.has_value()) {
      const torch::Tensor& oidx = *output_state_indices_opt;
      TORCH_CHECK(oidx.dim() == 1 && oidx.size(0) == batch,
                  "tinyops.attention_gdn: output_state_indices must have shape (", batch, "), got ",
                  oidx.sizes());
      TORCH_CHECK(oidx.scalar_type() == at::kInt || oidx.scalar_type() == at::kLong,
                  "tinyops.attention_gdn: output_state_indices must be int32 or int64, got ",
                  oidx.scalar_type());
      TORCH_CHECK(oidx.is_contiguous(),
                  "tinyops.attention_gdn: output_state_indices must be contiguous");
      TORCH_CHECK(oidx.device() == q.device(),
                  "tinyops.attention_gdn: output_state_indices must be on the same device as q");
    }
    TORCH_CHECK(initial_state_opt.has_value(),
                "tinyops.attention_gdn: state_indices requires initial_state (state pool)");
    num_slots = initial_state_opt->size(0);
  }

  auto check_state = [&](const torch::Tensor& state, const char* name, bool pool_mode) {
    TORCH_CHECK(state.scalar_type() == at::kFloat, "tinyops.attention_gdn: ", name,
                " must be float32, got ", state.scalar_type());
    TORCH_CHECK(state.device() == q.device(), "tinyops.attention_gdn: ", name,
                " must be on the same device as q");
    TORCH_CHECK(state.is_contiguous(), "tinyops.attention_gdn: ", name, " must be contiguous");
    TORCH_CHECK(state.dim() == 4 && state.size(1) == num_v_heads &&
                    state.size(2) == head_dim && state.size(3) == head_dim,
                "tinyops.attention_gdn: ", name, " must have shape (rows, ", num_v_heads, ", ",
                head_dim, ", ", head_dim, "), got ", state.sizes());
    if (!pool_mode) {
      TORCH_CHECK(state.size(0) == batch, "tinyops.attention_gdn: ", name, " must have ", batch,
                  " rows (one per sequence), got ", state.size(0));
    }
  };
  if (initial_state_opt.has_value()) {
    check_state(*initial_state_opt, "initial_state", has_indices);
  }
  if (output_state_opt.has_value()) {
    check_state(*output_state_opt, "output_state", false);
  }

  const bool has_initial = initial_state_opt.has_value();
  const bool has_output = output_state_opt.has_value();
  const bool write_state = has_initial || has_output;
  torch::Tensor final_state;
  if (has_output) {
    final_state = *output_state_opt;
  } else if (has_initial) {
    final_state = *initial_state_opt;
  }

  torch::Tensor out = torch::empty_like(v);
  std::vector<torch::Tensor> results;
  results.push_back(out);
  if (write_state) {
    results.push_back(final_state);
  }
  if (batch == 0) {
    return results;
  }

  GdnMeta meta{};
  meta.batch = batch;
  meta.seq_len = ragged ? 0 : q.size(1);
  meta.num_tokens = num_tokens;
  meta.num_k_heads = num_k_heads;
  meta.num_v_heads = num_v_heads;
  meta.head_dim = head_dim;
  meta.group_size = num_v_heads / num_k_heads;
  meta.num_slots = num_slots;
  meta.scale = static_cast<float>(scale);
  meta.l2norm_eps = static_cast<float>(l2norm_eps);
  meta.use_qk_l2norm = use_qk_l2norm ? 1 : 0;
  meta.has_initial_state = has_initial ? 1 : 0;
  meta.has_output_state = write_state ? 1 : 0;
  meta.has_cu_seqlens = ragged ? 1 : 0;
  meta.has_state_indices = has_indices ? 1 : 0;
  meta.has_output_state_indices = output_state_indices_opt.has_value() ? 1 : 0;
  meta.cu_is_i64 = ragged && cu_seqlens_opt->scalar_type() == at::kLong;
  meta.indices_is_i64 = has_indices && state_indices_opt->scalar_type() == at::kLong;
  meta.out_indices_is_i64 =
      output_state_indices_opt.has_value() && output_state_indices_opt->scalar_type() == at::kLong;
  meta.dt_bias_code = dt_bias.scalar_type() == at::kFloat
                          ? 0
                          : (dt_bias.scalar_type() == at::kHalf ? 1 : 2);

  const float* initial_ptr = has_initial ? initial_state_opt->data_ptr<float>() : nullptr;
  float* output_ptr = write_state ? final_state.data_ptr<float>() : nullptr;
  const void* cu_ptr = ragged ? cu_seqlens_opt->data_ptr() : nullptr;
  const void* idx_ptr = has_indices ? state_indices_opt->data_ptr() : nullptr;
  const void* oidx_ptr =
      output_state_indices_opt.has_value() ? output_state_indices_opt->data_ptr() : nullptr;

  if (q.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    // Prefill with enough tokens to amortize the extra launches: precompute
    // gates and normalized q/k once instead of per value-row warp.
    // Multi-token decode (speculative verification) has the same redundant
    // gate/norm work per value-row warp as prefill; the precomputed + float4
    // path is ~1.8x faster for T >= 2, while T == 1 is launch-bound either way.
    const bool decode_precompute = head_dim == 128 && meta.num_tokens >= 2;
    const bool use_precompute =
        !meta.has_state_indices &&
        (((meta.seq_len > 1 || meta.has_cu_seqlens) && meta.num_tokens >= 64) ||
         decode_precompute);
    torch::Tensor qn_t, kn_t, alpha_t, beta_t, state_work_t;
    float* qn_ptr = nullptr;
    float* kn_ptr = nullptr;
    float* alpha_ptr = nullptr;
    float* beta_ptr = nullptr;
    float* state_work_ptr = nullptr;
    if (use_precompute) {
      auto f32_opts = at::TensorOptions().dtype(at::kFloat).device(q.device());
      qn_t = torch::empty({num_tokens, num_k_heads, head_dim}, f32_opts);
      kn_t = torch::empty({num_tokens, num_k_heads, head_dim}, f32_opts);
      alpha_t = torch::empty({num_tokens, num_v_heads}, f32_opts);
      beta_t = torch::empty({num_tokens, num_v_heads}, f32_opts);
      qn_ptr = qn_t.data_ptr<float>();
      kn_ptr = kn_t.data_ptr<float>();
      alpha_ptr = alpha_t.data_ptr<float>();
      beta_ptr = beta_t.data_ptr<float>();
      if (head_dim <= 128 && std::getenv("TINYOPS_GDN_CHUNKED_PREFILL") != nullptr) {
        state_work_t = torch::empty({batch, num_v_heads, head_dim, head_dim}, f32_opts);
        state_work_ptr = state_work_t.data_ptr<float>();
      }
    }
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, q.scalar_type(), "attention_gdn_cuda", [&] {
          if constexpr (!std::is_same_v<scalar_t, double>) {
            DispatchGdnCuda<scalar_t>(
                q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(),
                a.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(), a_log.data_ptr<float>(),
                dt_bias.data_ptr(), initial_ptr, output_ptr, out.data_ptr<scalar_t>(), cu_ptr,
                idx_ptr, oidx_ptr, meta, qn_ptr, kn_ptr, alpha_ptr, beta_ptr, state_work_ptr,
                stream);
          }
        });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return results;
  }

  torch::Tensor dt_bias_f32 = dt_bias.to(at::kFloat).contiguous();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, q.scalar_type(), "attention_gdn_cpu", [&] {
        if constexpr (!std::is_same_v<scalar_t, double>) {
          AttentionGdnCpuImpl<scalar_t>(
              q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(),
              a.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(), a_log.data_ptr<float>(),
              dt_bias_f32.data_ptr<float>(), initial_ptr, output_ptr, out.data_ptr<scalar_t>(),
              ragged ? &(*cu_seqlens_opt) : nullptr,
              has_indices ? &(*state_indices_opt) : nullptr,
              output_state_indices_opt.has_value() ? &(*output_state_indices_opt) : nullptr,
              meta);
        }
      });
  return results;
}

}  // namespace tinyops
