/*!
 * \file tinyops/ops/attention_decode.cu
 * \brief Paged-KV GQA decode attention with split-K (FlashDecoding style).
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <ATen/Dispatch.h>

#include "tinyops/common.h"
#include "tinyops/convert.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

__device__ __forceinline__ int64_t LoadIndex(const void* p, bool is64, int64_t i) {
  if (is64) {
    return static_cast<const int64_t*>(p)[i];
  }
  return static_cast<const int32_t*>(p)[i];
}

// Lane-contiguous vector load/store: each lane owns ``kPerLane`` consecutive
// elements of a head row, so a warp covers 32 * kPerLane consecutive elements
// per vector instruction. Callers guarantee the row base is aligned to the
// vector width (``head_dim`` is a multiple of 32 * kPerLane's element size
// divisibility; see the alignment checks in LaunchAttentionDecodeForD).
template <typename T, int kPerLane>
__device__ __forceinline__ void LoadLaneVec(const T* __restrict__ ptr, float* out) {
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (kPerLane == 8) {
      const float4 a = *reinterpret_cast<const float4*>(ptr);
      const float4 b = *reinterpret_cast<const float4*>(ptr + 4);
      out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
      out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else if constexpr (kPerLane == 4) {
      const float4 a = *reinterpret_cast<const float4*>(ptr);
      out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    } else if constexpr (kPerLane == 2) {
      const float2 a = *reinterpret_cast<const float2*>(ptr);
      out[0] = a.x; out[1] = a.y;
    } else {
      out[0] = ptr[0];
    }
  } else if constexpr (std::is_same_v<T, __half>) {
    if constexpr (kPerLane == 8) {
      const uint4 v = *reinterpret_cast<const uint4*>(ptr);
      const uint32_t bits[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&bits[k]));
        out[2 * k] = f.x;
        out[2 * k + 1] = f.y;
      }
    } else if constexpr (kPerLane == 4) {
      const uint2 v = *reinterpret_cast<const uint2*>(ptr);
      const uint32_t bits[2] = {v.x, v.y};
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&bits[k]));
        out[2 * k] = f.x;
        out[2 * k + 1] = f.y;
      }
    } else if constexpr (kPerLane == 2) {
      const uint32_t bits = *reinterpret_cast<const uint32_t*>(ptr);
      const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&bits));
      out[0] = f.x;
      out[1] = f.y;
    } else {
      out[0] = __half2float(ptr[0]);
    }
  } else {
    if constexpr (kPerLane == 8) {
      const uint4 v = *reinterpret_cast<const uint4*>(ptr);
      const uint32_t bits[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits[k]));
        out[2 * k] = f.x;
        out[2 * k + 1] = f.y;
      }
    } else if constexpr (kPerLane == 4) {
      const uint2 v = *reinterpret_cast<const uint2*>(ptr);
      const uint32_t bits[2] = {v.x, v.y};
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits[k]));
        out[2 * k] = f.x;
        out[2 * k + 1] = f.y;
      }
    } else if constexpr (kPerLane == 2) {
      const uint32_t bits = *reinterpret_cast<const uint32_t*>(ptr);
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
      out[0] = f.x;
      out[1] = f.y;
    } else {
      out[0] = __bfloat162float(ptr[0]);
    }
  }
}

template <typename T, int kPerLane>
__device__ __forceinline__ void StoreLaneVec(T* __restrict__ ptr, const float* in) {
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (kPerLane == 8) {
      *reinterpret_cast<float4*>(ptr) = make_float4(in[0], in[1], in[2], in[3]);
      *reinterpret_cast<float4*>(ptr + 4) = make_float4(in[4], in[5], in[6], in[7]);
    } else if constexpr (kPerLane == 4) {
      *reinterpret_cast<float4*>(ptr) = make_float4(in[0], in[1], in[2], in[3]);
    } else if constexpr (kPerLane == 2) {
      *reinterpret_cast<float2*>(ptr) = make_float2(in[0], in[1]);
    } else {
      ptr[0] = in[0];
    }
  } else if constexpr (std::is_same_v<T, __half>) {
    if constexpr (kPerLane == 8) {
      uint32_t bits[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const __half2 h = __float22half2_rn(make_float2(in[2 * k], in[2 * k + 1]));
        bits[k] = *reinterpret_cast<const uint32_t*>(&h);
      }
      *reinterpret_cast<uint4*>(ptr) = make_uint4(bits[0], bits[1], bits[2], bits[3]);
    } else if constexpr (kPerLane == 4) {
      uint32_t bits[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const __half2 h = __float22half2_rn(make_float2(in[2 * k], in[2 * k + 1]));
        bits[k] = *reinterpret_cast<const uint32_t*>(&h);
      }
      *reinterpret_cast<uint2*>(ptr) = make_uint2(bits[0], bits[1]);
    } else if constexpr (kPerLane == 2) {
      const __half2 h = __float22half2_rn(make_float2(in[0], in[1]));
      *reinterpret_cast<uint32_t*>(ptr) = *reinterpret_cast<const uint32_t*>(&h);
    } else {
      ptr[0] = __float2half_rn(in[0]);
    }
  } else {
    if constexpr (kPerLane == 8) {
      uint32_t bits[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(in[2 * k], in[2 * k + 1]));
        bits[k] = *reinterpret_cast<const uint32_t*>(&h);
      }
      *reinterpret_cast<uint4*>(ptr) = make_uint4(bits[0], bits[1], bits[2], bits[3]);
    } else if constexpr (kPerLane == 4) {
      uint32_t bits[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(in[2 * k], in[2 * k + 1]));
        bits[k] = *reinterpret_cast<const uint32_t*>(&h);
      }
      *reinterpret_cast<uint2*>(ptr) = make_uint2(bits[0], bits[1]);
    } else if constexpr (kPerLane == 2) {
      const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(in[0], in[1]));
      *reinterpret_cast<uint32_t*>(ptr) = *reinterpret_cast<const uint32_t*>(&h);
    } else {
      ptr[0] = __float2bfloat16_rn(in[0]);
    }
  }
}

struct AttentionDecodeParams {
  int B;
  int Hq;
  int Hk;
  int group;
  int block_size;
  int max_blocks;
  int num_splits;
  bool bt_is64;
  bool sl_is64;
  bool has_new;
  float sm_scale;
  const float* sink;
};

// One CTA per (split, query head, batch). Each warp independently streams a
// subset of the KV tokens assigned to the split (online softmax), then warp 0
// merges the warp states; multiple splits write fp32 partials for the reduce
// kernel. All ranges are derived from the device seq_lens, so the same grid
// replays under CUDA Graph with varying lengths.
//
// When ``p.has_new`` is set, token ``seq_len - 1`` is read from ``k_new`` /
// ``v_new`` instead of the cache (the cache holds tokens ``[0, seq_len - 1)``).
template <typename T, int kD, int kWarps>
__global__ void __launch_bounds__(32 * kWarps) AttentionDecodeKernel(
    const T* __restrict__ q, const T* __restrict__ k_cache, const T* __restrict__ v_cache,
    const T* __restrict__ k_new, const T* __restrict__ v_new,
    const void* __restrict__ block_table, const void* __restrict__ seq_lens,
    T* __restrict__ out, float* __restrict__ partials, const AttentionDecodeParams p) {
  constexpr int kDPerLane = kD / 32;
  const int split = static_cast<int>(blockIdx.x);
  const int hq = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = hq / p.group;

  const int64_t seq_len = LoadIndex(seq_lens, p.sl_is64, b);
  const int64_t chunk = (seq_len + p.num_splits - 1) / p.num_splits;
  int64_t start = static_cast<int64_t>(split) * chunk;
  int64_t end = start + chunk;
  if (end > seq_len) end = seq_len;
  if (start > seq_len) start = seq_len;

  const T* q_row = q + (static_cast<int64_t>(b) * p.Hq + hq) * kD;
  float qv[kDPerLane];
  LoadLaneVec<T, kDPerLane>(q_row + lane * kDPerLane, qv);
#pragma unroll
  for (int i = 0; i < kDPerLane; ++i) {
    qv[i] *= p.sm_scale;
  }

  float m = -INFINITY;
  float l = 0.f;
  float o[kDPerLane];
#pragma unroll
  for (int i = 0; i < kDPerLane; ++i) {
    o[i] = 0.f;
  }

  const int64_t bt_base = static_cast<int64_t>(b) * p.max_blocks;
  int64_t cur_logical = -1;
  int64_t phys = 0;
  for (int64_t j = start + warp; j < end; j += kWarps) {
    const T* k_row;
    const T* v_row;
    if (p.has_new && j == seq_len - 1) {
      const int64_t new_off = (static_cast<int64_t>(b) * p.Hk + hkv) * kD;
      k_row = k_new + new_off;
      v_row = v_new + new_off;
    } else {
      const int64_t lb = j / p.block_size;
      if (lb != cur_logical) {
        cur_logical = lb;
        phys = LoadIndex(block_table, p.bt_is64, bt_base + lb);
      }
      const int off = static_cast<int>(j - lb * p.block_size);
      const int64_t kv_off = ((phys * p.Hk + hkv) * p.block_size + off) * kD;
      k_row = k_cache + kv_off;
      v_row = v_cache + kv_off;
    }
    float kf[kDPerLane];
    LoadLaneVec<T, kDPerLane>(k_row + lane * kDPerLane, kf);
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < kDPerLane; ++i) {
      dot += qv[i] * kf[i];
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, s);
    }
    const float m_new = fmaxf(m, dot);
    const float alpha = (m > -INFINITY) ? __expf(m - m_new) : 0.f;
    const float pval = __expf(dot - m_new);
    l = l * alpha + pval;
    float vf[kDPerLane];
    LoadLaneVec<T, kDPerLane>(v_row + lane * kDPerLane, vf);
#pragma unroll
    for (int i = 0; i < kDPerLane; ++i) {
      o[i] = o[i] * alpha + pval * vf[i];
    }
    m = m_new;
  }

  __shared__ float sM[kWarps];
  __shared__ float sL[kWarps];
  __shared__ float sO[kWarps * kD];
  if (lane == 0) {
    sM[warp] = m;
    sL[warp] = l;
  }
#pragma unroll
  for (int i = 0; i < kDPerLane; ++i) {
    sO[warp * kD + lane * kDPerLane + i] = o[i];
  }
  __syncthreads();

  if (warp == 0) {
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      M = fmaxf(M, sM[w]);
    }
    float scale_w[kWarps];
    float L = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float sw = (sM[w] > -INFINITY && M > -INFINITY) ? __expf(sM[w] - M) : 0.f;
      scale_w[w] = sw;
      L += sL[w] * sw;
    }
    // Attention sink: a virtual key with logit ``sink[hq]`` that contributes to
    // the softmax denominator but has no value. Applied once after the row's
    // keys are merged; the multi-split path applies it in the reduce kernel.
    float out_scale = 1.f;
    float out_denom = L;
    if (p.num_splits == 1 && p.sink != nullptr) {
      const float sv = p.sink[hq];
      const float M2 = fmaxf(M, sv);
      const float key_scale = (M > -INFINITY && M2 > -INFINITY) ? __expf(M - M2) : 0.f;
      const float sink_w = (sv > -INFINITY && M2 > -INFINITY) ? __expf(sv - M2) : 0.f;
      out_scale = key_scale;
      out_denom = L * key_scale + sink_w;
    }
    const int64_t key = (static_cast<int64_t>(split) * p.B + b) * p.Hq + hq;
    // Single partials buffer: per (split, b, hq) slot of kD + 2 floats holding
    // the partial output, max (at +kD) and sum (at +kD + 1).
    constexpr int kPartialStride = kD + 2;
    if (tid == 0 && p.num_splits > 1) {
      partials[key * kPartialStride + kD] = M;
      partials[key * kPartialStride + kD + 1] = L;
    }
    const int64_t out_base = (static_cast<int64_t>(b) * p.Hq + hq) * kD;
    float outv[kDPerLane];
#pragma unroll
    for (int i = 0; i < kDPerLane; ++i) {
      const int d = lane * kDPerLane + i;
      float acc = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        acc += sO[w * kD + d] * scale_w[w];
      }
      if (p.num_splits == 1) {
        outv[i] = out_denom > 0.f ? acc * out_scale / out_denom : 0.f;
      } else {
        partials[key * kPartialStride + d] = acc;
      }
    }
    if (p.num_splits == 1) {
      StoreLaneVec<T, kDPerLane>(out + out_base + lane * kDPerLane, outv);
    }
  }
}

template <typename T, int kD>
__global__ void AttentionDecodeReduceKernel(const float* __restrict__ partials,
                                            T* __restrict__ out, int num_splits, int B, int Hq,
                                            const float* __restrict__ sink) {
  constexpr int kPartialStride = kD + 2;
  const int hq = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int64_t key = static_cast<int64_t>(b) * Hq + hq;
  const int64_t stride = static_cast<int64_t>(B) * Hq;
  float M = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    M = fmaxf(M, partials[(s * stride + key) * kPartialStride + kD]);
  }
  float L = 0.f;
  for (int s = 0; s < num_splits; ++s) {
    const float ms = partials[(s * stride + key) * kPartialStride + kD];
    const float w = (ms > -INFINITY && M > -INFINITY) ? __expf(ms - M) : 0.f;
    L += partials[(s * stride + key) * kPartialStride + kD + 1] * w;
  }
  float key_scale = 1.f;
  float L_final = L;
  if (sink != nullptr) {
    const float sv = sink[hq];
    const float M2 = fmaxf(M, sv);
    const float ks = (M > -INFINITY && M2 > -INFINITY) ? __expf(M - M2) : 0.f;
    const float sink_w = (sv > -INFINITY && M2 > -INFINITY) ? __expf(sv - M2) : 0.f;
    key_scale = ks;
    L_final = L * ks + sink_w;
  }
  const int64_t out_base = key * kD;
  for (int d = static_cast<int>(threadIdx.x); d < kD; d += static_cast<int>(blockDim.x)) {
    float acc = 0.f;
    for (int s = 0; s < num_splits; ++s) {
      const float ms = partials[(s * stride + key) * kPartialStride + kD];
      const float w = (ms > -INFINITY && M > -INFINITY) ? __expf(ms - M) : 0.f;
      acc += partials[(s * stride + key) * kPartialStride + d] * w;
    }
    out[out_base + d] =
        ScalarConv<T>::FromFloat(L_final > 0.f ? acc * key_scale / L_final : 0.f);
  }
}

template <typename T, int kD>
void LaunchAttentionDecodeForD(const T* q, const T* k_cache, const T* v_cache, const T* k_new,
                               const T* v_new, const void* block_table, const void* seq_lens,
                               T* out, float* partials, const AttentionDecodeParams& p,
                               cudaStream_t stream) {
  constexpr int kWarps = 8;
  const dim3 grid(static_cast<unsigned int>(p.num_splits), static_cast<unsigned int>(p.Hq),
                  static_cast<unsigned int>(p.B));
  const dim3 block(32 * kWarps);
  AttentionDecodeKernel<T, kD, kWarps><<<grid, block, 0, stream>>>(
      q, k_cache, v_cache, k_new, v_new, block_table, seq_lens, out, partials, p);
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  if (p.num_splits > 1) {
    const dim3 rgrid(static_cast<unsigned int>(p.Hq), static_cast<unsigned int>(p.B));
    AttentionDecodeReduceKernel<T, kD><<<rgrid, 128, 0, stream>>>(
        partials, out, p.num_splits, p.B, p.Hq, p.sink);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  }
}

template <typename T>
void LaunchAttentionDecodeCuda(const T* q, const T* k_cache, const T* v_cache, const T* k_new,
                               const T* v_new, const void* block_table, const void* seq_lens,
                               T* out, float* partials, const AttentionDecodeParams& p,
                               int64_t head_dim, cudaStream_t stream) {
  switch (head_dim) {
    case 32:
      LaunchAttentionDecodeForD<T, 32>(q, k_cache, v_cache, k_new, v_new, block_table, seq_lens,
                                       out, partials, p, stream);
      break;
    case 64:
      LaunchAttentionDecodeForD<T, 64>(q, k_cache, v_cache, k_new, v_new, block_table, seq_lens,
                                       out, partials, p, stream);
      break;
    case 128:
      LaunchAttentionDecodeForD<T, 128>(q, k_cache, v_cache, k_new, v_new, block_table, seq_lens,
                                        out, partials, p, stream);
      break;
    case 256:
      LaunchAttentionDecodeForD<T, 256>(q, k_cache, v_cache, k_new, v_new, block_table, seq_lens,
                                        out, partials, p, stream);
      break;
    default:
      TORCH_CHECK(false, "attention_decode: unsupported head_dim ", head_dim,
                  " (supported: 32, 64, 128, 256)");
  }
}

int64_t ReadIndexCpu(const torch::Tensor& t, int64_t i) {
  if (t.scalar_type() == at::kInt) {
    return t.data_ptr<int32_t>()[i];
  }
  return t.data_ptr<int64_t>()[i];
}

template <typename scalar_t>
void AttentionDecodeCpu(const torch::Tensor& q, const torch::Tensor& k_cache,
                        const torch::Tensor& v_cache, const scalar_t* k_new,
                        const scalar_t* v_new, const torch::Tensor& block_table,
                        const torch::Tensor& seq_lens, torch::Tensor& out, float sm_scale,
                        const float* sink) {
  const int64_t B = q.size(0);
  const int64_t Hq = q.size(1);
  const int64_t D = q.size(2);
  const int64_t Hk = k_cache.size(1);
  const int64_t block_size = k_cache.size(2);
  const int64_t max_blocks = block_table.size(1);
  const int64_t group = Hq / Hk;
  const scalar_t* qp = q.data_ptr<scalar_t>();
  const scalar_t* kp = k_cache.data_ptr<scalar_t>();
  const scalar_t* vp = v_cache.data_ptr<scalar_t>();
  scalar_t* op = out.data_ptr<scalar_t>();
  std::vector<float> scores;
  std::vector<float> acc(static_cast<size_t>(D), 0.f);

  for (int64_t b = 0; b < B; ++b) {
    const int64_t seq_len = ReadIndexCpu(seq_lens, b);
    TORCH_CHECK(seq_len >= 0 && seq_len <= max_blocks * block_size,
                "tinyops.attention_decode: seq_len ", seq_len, " out of range [0, ",
                max_blocks * block_size, "]");
    TORCH_CHECK(k_new == nullptr || seq_len >= 1,
                "tinyops.attention_decode: seq_len must be >= 1 when k_new / v_new are given");
    for (int64_t hq = 0; hq < Hq; ++hq) {
      const int64_t hkv = hq / group;
      const scalar_t* qrow = qp + (b * Hq + hq) * D;
      scores.assign(static_cast<size_t>(seq_len), 0.f);
      float mx = -INFINITY;
      for (int64_t j = 0; j < seq_len; ++j) {
        const scalar_t* krow;
        if (k_new != nullptr && j == seq_len - 1) {
          krow = k_new + (b * Hk + hkv) * D;
        } else {
          const int64_t lb = j / block_size;
          const int64_t phys = ReadIndexCpu(block_table, b * max_blocks + lb);
          const int64_t off = j % block_size;
          krow = kp + ((phys * Hk + hkv) * block_size + off) * D;
        }
        float dot = 0.f;
        for (int64_t d = 0; d < D; ++d) {
          dot += static_cast<float>(qrow[d]) * static_cast<float>(krow[d]);
        }
        dot *= sm_scale;
        scores[static_cast<size_t>(j)] = dot;
        mx = std::max(mx, dot);
      }
      float sum = 0.f;
      for (int64_t j = 0; j < seq_len; ++j) {
        const float e = std::exp(scores[static_cast<size_t>(j)] - mx);
        scores[static_cast<size_t>(j)] = e;
        sum += e;
      }
      float key_scale = 1.f;
      float total = sum;
      if (sink != nullptr) {
        const float sv = sink[hq];
        const float m_new = std::max(mx, sv);
        key_scale = (mx > -INFINITY && m_new > -INFINITY) ? std::exp(mx - m_new) : 0.f;
        const float sink_w =
            (sv > -INFINITY && m_new > -INFINITY) ? std::exp(sv - m_new) : 0.f;
        total = sum * key_scale + sink_w;
      }
      std::fill(acc.begin(), acc.end(), 0.f);
      if (total > 0.f) {
        for (int64_t j = 0; j < seq_len; ++j) {
          const scalar_t* vrow;
          if (v_new != nullptr && j == seq_len - 1) {
            vrow = v_new + (b * Hk + hkv) * D;
          } else {
            const int64_t lb = j / block_size;
            const int64_t phys = ReadIndexCpu(block_table, b * max_blocks + lb);
            const int64_t off = j % block_size;
            vrow = vp + ((phys * Hk + hkv) * block_size + off) * D;
          }
          const float w = scores[static_cast<size_t>(j)] * key_scale / total;
          for (int64_t d = 0; d < D; ++d) {
            acc[static_cast<size_t>(d)] += w * static_cast<float>(vrow[d]);
          }
        }
      }
      scalar_t* orow = op + (b * Hq + hq) * D;
      for (int64_t d = 0; d < D; ++d) {
        orow[d] = static_cast<scalar_t>(acc[static_cast<size_t>(d)]);
      }
    }
  }
}

}  // namespace

torch::Tensor AttentionDecode(const torch::Tensor& q, const torch::Tensor& k_cache,
                              const torch::Tensor& v_cache, const torch::Tensor& block_table,
                              const torch::Tensor& seq_lens, double sm_scale,
                              const std::optional<torch::Tensor>& k_new,
                              const std::optional<torch::Tensor>& v_new,
                              const std::optional<torch::Tensor>& sink) {
  TORCH_CHECK(q.is_cpu() || q.is_cuda(),
              "tinyops.attention_decode: expected a CPU or CUDA tensor, got device ", q.device());
  TORCH_CHECK(q.dim() == 3, "tinyops.attention_decode: q must be 3-D (B, Hq, D), got ",
              q.sizes());
  const auto dtype = q.scalar_type();
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16,
              "tinyops.attention_decode: dtype must be float32, float16 or bfloat16");
  TORCH_CHECK(q.is_contiguous(), "tinyops.attention_decode: q must be contiguous");
  TORCH_CHECK(k_cache.dim() == 4 && v_cache.dim() == 4,
              "tinyops.attention_decode: k_cache / v_cache must be 4-D "
              "(num_blocks, Hk, block_size, D), got ",
              k_cache.sizes(), " and ", v_cache.sizes());
  TORCH_CHECK(k_cache.sizes() == v_cache.sizes(),
              "tinyops.attention_decode: k_cache and v_cache must have the same shape, got ",
              k_cache.sizes(), " vs ", v_cache.sizes());
  TORCH_CHECK(k_cache.scalar_type() == dtype && v_cache.scalar_type() == dtype,
              "tinyops.attention_decode: q, k_cache, v_cache must have the same dtype");
  TORCH_CHECK(k_cache.device() == q.device() && v_cache.device() == q.device(),
              "tinyops.attention_decode: q, k_cache, v_cache must be on the same device");
  TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(),
              "tinyops.attention_decode: k_cache and v_cache must be contiguous");

  const int64_t B = q.size(0);
  const int64_t Hq = q.size(1);
  const int64_t head_dim = q.size(2);
  const int64_t Hk = k_cache.size(1);
  const int64_t block_size = k_cache.size(2);
  TORCH_CHECK(head_dim == 32 || head_dim == 64 || head_dim == 128 || head_dim == 256,
              "tinyops.attention_decode: unsupported head_dim ", head_dim,
              " (supported: 32, 64, 128, 256)");
  TORCH_CHECK(k_cache.size(3) == head_dim,
              "tinyops.attention_decode: cache head_dim ", k_cache.size(3),
              " must match q head_dim ", head_dim);
  TORCH_CHECK(block_size > 0, "tinyops.attention_decode: block_size must be positive");
  TORCH_CHECK(Hk > 0 && Hq % Hk == 0,
              "tinyops.attention_decode: Hq must be a positive multiple of Hk (GQA)");
  TORCH_CHECK(block_table.device() == q.device() && seq_lens.device() == q.device(),
              "tinyops.attention_decode: block_table and seq_lens must be on the same device");
  TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) == B,
              "tinyops.attention_decode: block_table must be 2-D (B, max_blocks), got ",
              block_table.sizes());
  TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.size(0) == B,
              "tinyops.attention_decode: seq_lens must be 1-D (B,), got ", seq_lens.sizes());
  TORCH_CHECK(block_table.scalar_type() == at::kInt || block_table.scalar_type() == at::kLong,
              "tinyops.attention_decode: block_table must be int32 or int64");
  TORCH_CHECK(seq_lens.scalar_type() == at::kInt || seq_lens.scalar_type() == at::kLong,
              "tinyops.attention_decode: seq_lens must be int32 or int64");
  TORCH_CHECK(block_table.is_contiguous() && seq_lens.is_contiguous(),
              "tinyops.attention_decode: block_table and seq_lens must be contiguous");
  TORCH_CHECK(sm_scale > 0.0 && std::isfinite(sm_scale),
              "tinyops.attention_decode: sm_scale must be positive and finite");
  const bool has_new = k_new.has_value() || v_new.has_value();
  TORCH_CHECK(k_new.has_value() == v_new.has_value(),
              "tinyops.attention_decode: k_new and v_new must be given together");
  if (has_new) {
    for (const torch::Tensor* t : {&k_new.value(), &v_new.value()}) {
      TORCH_CHECK(t->dim() == 3, "tinyops.attention_decode: k_new / v_new must be 3-D (B, Hk, D), "
                  "got ", t->sizes());
      TORCH_CHECK(t->size(0) == B && t->size(1) == Hk && t->size(2) == head_dim,
                  "tinyops.attention_decode: k_new / v_new must have shape (", B, ", ", Hk, ", ",
                  head_dim, "), got ", t->sizes());
      TORCH_CHECK(t->scalar_type() == dtype,
                  "tinyops.attention_decode: k_new / v_new must have the same dtype as q");
      TORCH_CHECK(t->device() == q.device(),
                  "tinyops.attention_decode: k_new / v_new must be on the same device as q");
      TORCH_CHECK(t->is_contiguous(), "tinyops.attention_decode: k_new / v_new must be contiguous");
    }
  }
  const bool has_sink = sink.has_value() && sink->defined();
  if (has_sink) {
    TORCH_CHECK(sink->dim() == 1 && sink->size(0) == Hq,
                "tinyops.attention_decode: sink must be 1-D (Hq,), got ", sink->sizes());
    TORCH_CHECK(sink->scalar_type() == at::kFloat,
                "tinyops.attention_decode: sink must be float32, got ", sink->scalar_type());
    TORCH_CHECK(sink->device() == q.device(),
                "tinyops.attention_decode: sink must be on the same device as q");
    TORCH_CHECK(sink->is_contiguous(), "tinyops.attention_decode: sink must be contiguous");
  }

  torch::Tensor out = torch::empty_like(q);
  if (out.numel() == 0) {
    return out;
  }

  const int64_t max_blocks = block_table.size(1);
  const int64_t group = Hq / Hk;
  if (q.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "attention_decode_cpu", [&] {
      const scalar_t* kn = has_new ? k_new->data_ptr<scalar_t>() : nullptr;
      const scalar_t* vn = has_new ? v_new->data_ptr<scalar_t>() : nullptr;
      const float* sink_ptr = has_sink ? sink->data_ptr<float>() : nullptr;
      AttentionDecodeCpu<scalar_t>(q, k_cache, v_cache, kn, vn, block_table, seq_lens, out,
                                   static_cast<float>(sm_scale), sink_ptr);
    });
    return out;
  }

  TORCH_CHECK(q.is_cuda(), "tinyops.attention_decode: inputs must be on CPU or CUDA");
  c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  static int sms = 0;
  if (sms == 0) {
    int dev = 0;
    TINYOPS_CHECK_CUDA_ERROR(cudaGetDevice(&dev));
    TINYOPS_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  }

  // Split-K heuristic based on the static cache capacity (block_table width);
  // per-sequence ranges come from the device seq_lens so replay is graph-safe.
  const int64_t max_kv = max_blocks * block_size;
  const int64_t bh = B * Hq;
  int num_splits = 1;
  if (max_kv > 0 && bh > 0) {
    const int64_t want = (static_cast<int64_t>(sms) * 4 + bh - 1) / bh;
    int64_t cap = max_kv / 128;
    if (cap < 1) {
      cap = 1;
    }
    int64_t splits = std::min<int64_t>(want, cap);
    if (splits > 32) {
      splits = 32;
    }
    if (splits > 1) {
      num_splits = static_cast<int>(splits);
    }
  }

  AttentionDecodeParams params{};
  params.B = static_cast<int>(B);
  params.Hq = static_cast<int>(Hq);
  params.Hk = static_cast<int>(Hk);
  params.group = static_cast<int>(group);
  params.block_size = static_cast<int>(block_size);
  params.max_blocks = static_cast<int>(max_blocks);
  params.num_splits = num_splits;
  params.bt_is64 = block_table.scalar_type() == at::kLong;
  params.sl_is64 = seq_lens.scalar_type() == at::kLong;
  params.has_new = has_new;
  params.sm_scale = static_cast<float>(sm_scale);
  params.sink = has_sink ? sink->data_ptr<float>() : nullptr;

  torch::Tensor partials;
  float* pp = nullptr;
  if (num_splits > 1) {
    const auto f32_opts = q.options().dtype(at::kFloat);
    partials = torch::empty({num_splits, B, Hq, head_dim + 2}, f32_opts);
    pp = partials.data_ptr<float>();
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "attention_decode_cuda", [&] {
    using raw_t = typename DeviceType<scalar_t>::Type;
    const raw_t* kn =
        has_new ? reinterpret_cast<const raw_t*>(k_new->data_ptr<scalar_t>()) : nullptr;
    const raw_t* vn =
        has_new ? reinterpret_cast<const raw_t*>(v_new->data_ptr<scalar_t>()) : nullptr;
    LaunchAttentionDecodeCuda<raw_t>(
        reinterpret_cast<const raw_t*>(q.data_ptr<scalar_t>()),
        reinterpret_cast<const raw_t*>(k_cache.data_ptr<scalar_t>()),
        reinterpret_cast<const raw_t*>(v_cache.data_ptr<scalar_t>()), kn, vn,
        block_table.data_ptr(), seq_lens.data_ptr(),
        reinterpret_cast<raw_t*>(out.data_ptr<scalar_t>()), pp, params, head_dim, stream);
  });
  return out;
}

}  // namespace tinyops
