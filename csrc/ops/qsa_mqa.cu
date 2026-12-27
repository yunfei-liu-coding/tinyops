/*!
 * \file tinyops/ops/qsa_mqa.cu
 * \brief QSA indexer MQA scoring, block top-k, block-index expansion, compressed
 * key gather and prefill KV packing (mirror sglang srt/layers/attention/qsa).
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

enum ValueCode : int { kF32 = 0, kF16 = 1, kBF16 = 2, kFP8 = 3 };

__host__ __device__ __forceinline__ float LoadValue(const void* ptr, int64_t idx, int code) {
  if (code == kF32) {
    return static_cast<const float*>(ptr)[idx];
  }
  if (code == kF16) {
    return __half2float(static_cast<const __half*>(ptr)[idx]);
  }
  if (code == kBF16) {
    return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
  }
  return static_cast<float>(static_cast<const c10::Float8_e4m3fn*>(ptr)[idx]);
}

__host__ __device__ __forceinline__ void StoreValue(void* ptr, int64_t idx, int code, float v) {
  if (code == kF32) {
    static_cast<float*>(ptr)[idx] = v;
  } else if (code == kF16) {
    static_cast<__half*>(ptr)[idx] = __float2half(v);
  } else {
    static_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(v);
  }
}

__host__ __device__ __forceinline__ int64_t LoadIdx(const void* ptr, int64_t idx, bool is_i64) {
  if (is_i64) {
    return static_cast<const int64_t*>(ptr)[idx];
  }
  return static_cast<const int32_t*>(ptr)[idx];
}

__host__ __device__ __forceinline__ float WarpReduceSum(float v) {
#ifdef __CUDA_ARCH__
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
#endif
  return v;
}

__host__ __device__ __forceinline__ float RsqrtF(float x) {
#ifdef __CUDA_ARCH__
  return rsqrtf(x);
#else
  return 1.0f / std::sqrt(x);
#endif
}

int ValueCodeOf(const torch::Tensor& t, const char* name, bool allow_fp8) {
  const auto dt = t.scalar_type();
  if (dt == at::kFloat) return kF32;
  if (dt == at::kHalf) return kF16;
  if (dt == at::kBFloat16) return kBF16;
  if (allow_fp8 && dt == at::kFloat8_e4m3fn) return kFP8;
  TORCH_CHECK(false, "tinyops.", name, ": unsupported dtype ", dt);
}

void CheckIntTensor(const torch::Tensor& t, const char* name, const torch::Device& device,
                    const char* op) {
  TORCH_CHECK(t.device() == device, "tinyops.", op, ": ", name, " device mismatch");
  TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong,
              "tinyops.", op, ": ", name, " must be int32/int64, got ", t.scalar_type());
  TORCH_CHECK(t.is_contiguous(), "tinyops.", op, ": ", name, " must be contiguous");
}

float ResolveScale(double score_scale, int64_t head_dim) {
  if (score_scale > 0.0) {
    return static_cast<float>(score_scale);
  }
  return static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));
}

// ---------------------------------------------------------------------------
// MQA logits
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__ float MqaScoreRow(
    const void* q_ptr, int q_code, int64_t row, int64_t heads, int64_t dim, const void* k_row,
    int k_code) {
  float acc = 0.0f;
  for (int64_t h = 0; h < heads; ++h) {
    float dot = 0.0f;
    const int64_t q_base = (row * heads + h) * dim;
    for (int64_t d = 0; d < dim; ++d) {
      dot += LoadValue(q_ptr, q_base + d, q_code) * LoadValue(k_row, d, k_code);
    }
    acc += dot > 0.0f ? dot : 0.0f;
  }
  return acc;
}

void QsaMqaLogitsCpu(const void* q, int q_code, const void* k, int k_code, int64_t rows,
                     int64_t heads, int64_t dim, int64_t keys, const torch::Tensor& row_starts,
                     const torch::Tensor& row_ends, float inv_scale, bool relative, int64_t width,
                     float* out) {
  const bool s_i64 = row_starts.scalar_type() == at::kLong;
  const bool e_i64 = row_ends.scalar_type() == at::kLong;
  const int64_t cols = relative ? width : keys;
  const int64_t row_bytes = dim * (k_code == kF32 ? 4 : (k_code == kFP8 ? 1 : 2));
  for (int64_t r = 0; r < rows; ++r) {
    const int64_t s = LoadIdx(row_starts.data_ptr(), r, s_i64);
    const int64_t e = LoadIdx(row_ends.data_ptr(), r, e_i64);
    for (int64_t j = 0; j < cols; ++j) {
      const int64_t n = relative ? (s + j) : j;
      float v = -std::numeric_limits<float>::infinity();
      if (n >= s && n < e && n >= 0 && n < keys) {
        v = MqaScoreRow(q, q_code, r, heads, dim, static_cast<const char*>(k) + n * row_bytes,
                        k_code) *
            inv_scale;
      }
      out[r * cols + j] = v;
    }
  }
}

__global__ void QsaMqaLogitsKernel(const void* __restrict__ q, int q_code,
                                   const void* __restrict__ k, int k_code,
                                   const void* __restrict__ row_starts,
                                   const void* __restrict__ row_ends, float inv_scale,
                                   int64_t heads, int64_t dim, int64_t keys, int64_t cols,
                                   int64_t width, bool relative, bool s_i64, bool e_i64,
                                   float* __restrict__ out) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t row = blockIdx.x;
  const int64_t j = static_cast<int64_t>(blockIdx.y) * 4 + warp;
  if (j >= cols) {
    return;
  }
  const int64_t s = LoadIdx(row_starts, row, s_i64);
  const int64_t e = LoadIdx(row_ends, row, e_i64);
  const int64_t n = relative ? (s + j) : j;
  float v = -INFINITY;
  if (n >= s && n < e && n >= 0 && n < keys) {
    float acc = 0.0f;
    const int64_t k_base = n * dim;
    for (int64_t h = 0; h < heads; ++h) {
      const int64_t q_base = (row * heads + h) * dim;
      float dot = 0.0f;
      for (int64_t d = lane; d < dim; d += 32) {
        dot += LoadValue(q, q_base + d, q_code) * LoadValue(k, k_base + d, k_code);
      }
      dot = WarpReduceSum(dot);
      acc += dot > 0.0f ? dot : 0.0f;
    }
    v = acc * inv_scale;
  }
  if (lane == 0) {
    out[row * cols + j] = v;
  }
  (void)width;
}

__global__ void QsaMqaLogitsDecodeKernel(const void* __restrict__ q, int q_code,
                                         const void* __restrict__ k_cache, int k_code,
                                         const void* __restrict__ page_table,
                                         const void* __restrict__ context_lens, float inv_scale,
                                         int64_t heads, int64_t dim, int64_t page_size,
                                         int64_t num_pages, int64_t max_pages, int64_t max_len,
                                         bool p_i64, bool c_i64, float* __restrict__ out) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t b = blockIdx.x;
  const int64_t n = static_cast<int64_t>(blockIdx.y) * 4 + warp;
  if (n >= max_len) {
    return;
  }
  const int64_t ctx = LoadIdx(context_lens, b, c_i64);
  float v = -INFINITY;
  if (n < ctx && n < max_pages * page_size) {
    const int64_t page = LoadIdx(page_table, b * max_pages + n / page_size, p_i64);
    if (page >= 0 && page < num_pages) {
      const int64_t slot = page * page_size + (n % page_size);
      const int64_t k_base = slot * dim;
      float acc = 0.0f;
      for (int64_t h = 0; h < heads; ++h) {
        const int64_t q_base = (b * heads + h) * dim;
        float dot = 0.0f;
        for (int64_t d = lane; d < dim; d += 32) {
          dot += LoadValue(q, q_base + d, q_code) * LoadValue(k_cache, k_base + d, k_code);
        }
        dot = WarpReduceSum(dot);
        acc += dot > 0.0f ? dot : 0.0f;
      }
      v = acc * inv_scale;
    }
  }
  if (lane == 0) {
    out[b * max_len + n] = v;
  }
}

void QsaMqaLogitsDecodeCpu(const void* q, int q_code, const void* k_cache, int k_code,
                           const torch::Tensor& page_table, const torch::Tensor& context_lens,
                           int64_t batch, int64_t heads, int64_t dim, int64_t page_size,
                           int64_t num_pages, int64_t max_pages, int64_t max_len, float inv_scale,
                           float* out) {
  const bool p_i64 = page_table.scalar_type() == at::kLong;
  const bool c_i64 = context_lens.scalar_type() == at::kLong;
  const int64_t k_row_bytes = dim * (k_code == kF32 ? 4 : (k_code == kFP8 ? 1 : 2));
  for (int64_t b = 0; b < batch; ++b) {
    const int64_t ctx = LoadIdx(context_lens.data_ptr(), b, c_i64);
    for (int64_t n = 0; n < max_len; ++n) {
      float v = -std::numeric_limits<float>::infinity();
      if (n < ctx && n < max_pages * page_size) {
        const int64_t page = LoadIdx(page_table.data_ptr(), b * max_pages + n / page_size, p_i64);
        if (page >= 0 && page < num_pages) {
          const int64_t slot = page * page_size + (n % page_size);
          v = MqaScoreRow(q, q_code, b, heads, dim,
                          static_cast<const char*>(k_cache) + slot * k_row_bytes, k_code) *
              inv_scale;
        }
      }
      out[b * max_len + n] = v;
    }
  }
}

// ---------------------------------------------------------------------------
// Top-k
// ---------------------------------------------------------------------------
struct TopkCandidate {
  float value;
  int64_t index;
};

__host__ __device__ __forceinline__ bool BetterCandidate(float va, int64_t ia, float vb,
                                                         int64_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

void QsaTopkCpu(const float* logits, int64_t rows, int64_t width, const torch::Tensor& row_starts,
                const torch::Tensor& row_ends, int64_t topk, int32_t* out) {
  const bool s_i64 = row_starts.scalar_type() == at::kLong;
  const bool e_i64 = row_ends.scalar_type() == at::kLong;
  for (int64_t r = 0; r < rows; ++r) {
    int64_t s = LoadIdx(row_starts.data_ptr(), r, s_i64);
    int64_t e = LoadIdx(row_ends.data_ptr(), r, e_i64);
    s = std::max<int64_t>(0, std::min<int64_t>(s, width));
    e = std::max<int64_t>(s, std::min<int64_t>(e, width));
    std::vector<TopkCandidate> cand;
    cand.reserve(static_cast<size_t>(e - s));
    for (int64_t idx = s; idx < e; ++idx) {
      float v = logits[r * width + idx];
      if (v != v) v = -std::numeric_limits<float>::infinity();
      cand.push_back({v, idx});
    }
    const int64_t take = std::min<int64_t>(topk, static_cast<int64_t>(cand.size()));
    std::partial_sort(cand.begin(), cand.begin() + take, cand.end(),
                      [](const TopkCandidate& a, const TopkCandidate& b) {
                        return BetterCandidate(a.value, a.index, b.value, b.index);
                      });
    for (int64_t k = 0; k < take; ++k) {
      out[r * topk + k] = static_cast<int32_t>(cand[static_cast<size_t>(k)].index - s);
    }
  }
}

__global__ void QsaTopkKernel(const void* __restrict__ logits, int logit_code,
                              const void* __restrict__ row_starts,
                              const void* __restrict__ row_ends, int64_t rows, int64_t width,
                              int64_t topk, bool s_i64, bool e_i64, int32_t* __restrict__ out) {
  extern __shared__ unsigned char smem[];
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int threads = static_cast<int>(blockDim.x);
  const int64_t words = (width + 31) / 32;
  const int64_t words_even = (words + 1) & ~static_cast<int64_t>(1);
  uint32_t* mask = reinterpret_cast<uint32_t*>(smem);
  float* red_val = reinterpret_cast<float*>(mask + words_even);
  int64_t* red_idx = reinterpret_cast<int64_t*>(red_val + threads);
  int64_t* chosen = reinterpret_cast<int64_t*>(red_idx + threads);
  for (int64_t w = tid; w < words; w += threads) {
    mask[w] = 0u;
  }
  if (tid == 0) {
    chosen[0] = -1;
  }
  __syncthreads();

  int64_t s = LoadIdx(row_starts, row, s_i64);
  int64_t e = LoadIdx(row_ends, row, e_i64);
  s = s < 0 ? 0 : (s > width ? width : s);
  e = e < s ? s : (e > width ? width : e);

  for (int64_t k = 0; k < topk; ++k) {
    float best_v = -INFINITY;
    int64_t best_i = INT64_MAX;
    for (int64_t idx = s + tid; idx < e; idx += threads) {
      if ((mask[idx >> 5] >> (idx & 31)) & 1u) {
        continue;
      }
      float v = LoadValue(logits, row * width + idx, logit_code);
      if (v != v) v = -INFINITY;
      if (BetterCandidate(v, idx, best_v, best_i)) {
        best_v = v;
        best_i = idx;
      }
    }
    red_val[tid] = best_v;
    red_idx[tid] = best_i;
    __syncthreads();
    for (int offset = threads / 2; offset > 0; offset >>= 1) {
      if (tid < offset) {
        if (BetterCandidate(red_val[tid + offset], red_idx[tid + offset], red_val[tid],
                            red_idx[tid])) {
          red_val[tid] = red_val[tid + offset];
          red_idx[tid] = red_idx[tid + offset];
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int64_t pick = red_idx[0];
      if (pick != INT64_MAX) {
        chosen[0] = pick;
        out[row * topk + k] = static_cast<int32_t>(pick - s);
        mask[pick >> 5] |= (1u << (pick & 31));
      } else {
        chosen[0] = -1;
      }
    }
    __syncthreads();
    if (chosen[0] < 0) {
      break;
    }
  }
}

// ---------------------------------------------------------------------------
// Expand block indices
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__ void ExpandRow(
    const void* block_indices, bool b_i64, int64_t row, int64_t block_topk,
    int64_t query_position, int64_t seq_len, int64_t compress_ratio, int64_t token_topk,
    int32_t* out, int64_t final_topk) {
  int64_t w = 0;
  for (int64_t col = 0; col < token_topk; ++col) {
    const int64_t bcol = col / compress_ratio;
    if (bcol >= block_topk) {
      break;
    }
    const int64_t blk = LoadIdx(block_indices, row * block_topk + bcol, b_i64);
    if (blk < 0) {
      continue;
    }
    const int64_t t = blk * compress_ratio + (col % compress_ratio);
    if (t >= 0 && t < seq_len && w < final_topk) {
      out[w++] = static_cast<int32_t>(t);
    }
  }
  const int64_t visible = query_position + 1;
  const int64_t tail_start = (visible / compress_ratio) * compress_ratio;
  const int64_t tail_count = visible - tail_start;
  for (int64_t o = 0; o < compress_ratio - 1; ++o) {
    if (o >= tail_count) {
      break;
    }
    const int64_t t = tail_start + o;
    if (t >= 0 && t < seq_len && w < final_topk) {
      out[w++] = static_cast<int32_t>(t);
    }
  }
  for (; w < final_topk; ++w) {
    out[w] = -1;
  }
}

__global__ void ExpandQsaBlockIndicesKernel(const void* __restrict__ block_indices, bool b_i64,
                                            const void* __restrict__ query_positions,
                                            const void* __restrict__ sequence_lengths,
                                            int64_t rows, int64_t block_topk, int64_t ratio,
                                            int64_t token_topk, int64_t final_topk, bool q_i64,
                                            bool l_i64, int32_t* __restrict__ out) {
  const int64_t row = blockIdx.x;
  if (row >= rows || threadIdx.x != 0) {
    return;
  }
  const int64_t qpos = LoadIdx(query_positions, row, q_i64);
  const int64_t slen = LoadIdx(sequence_lengths, row, l_i64);
  ExpandRow(block_indices, b_i64, row, block_topk, qpos, slen, ratio, token_topk,
            out + row * final_topk, final_topk);
}

// ---------------------------------------------------------------------------
// Gather compressed keys
// ---------------------------------------------------------------------------
__global__ void GatherQsaCompressedKeysKernel(
    const uint8_t* __restrict__ compressed, uint8_t* __restrict__ out,
    const void* __restrict__ token_slot_table, const void* __restrict__ cu_blocks,
    int64_t table_stride, int64_t row_bytes, int64_t total_blocks, int64_t num_seqs,
    int64_t ratio, int64_t slots, bool s_i64, bool c_i64) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t seq = blockIdx.x;
  const int64_t j = static_cast<int64_t>(blockIdx.y) * 8 + warp;
  if (seq >= num_seqs) {
    return;
  }
  const int64_t start = LoadIdx(cu_blocks, seq, c_i64);
  const int64_t end = LoadIdx(cu_blocks, seq + 1, c_i64);
  const int64_t count = end - start;
  if (j >= count) {
    return;
  }
  const int64_t out_row = start + j;
  if (out_row >= total_blocks) {
    return;
  }
  const int64_t slot_col = j * ratio;
  if (slot_col >= table_stride) {
    return;
  }
  const int64_t slot = LoadIdx(token_slot_table, seq * table_stride + slot_col, s_i64);
  const int64_t src_row = slot / ratio;
  if (src_row < 0 || src_row >= slots) {
    return;
  }
  const uint8_t* src = compressed + src_row * row_bytes;
  uint8_t* dst = out + out_row * row_bytes;
  for (int64_t b = lane; b < row_bytes; b += 32) {
    dst[b] = src[b];
  }
}

// ---------------------------------------------------------------------------
// Pack prefill KV
// ---------------------------------------------------------------------------
__global__ void PackQsaPrefillKvKernel(const void* __restrict__ k, const void* __restrict__ v,
                                       int in_code, void* __restrict__ pk, void* __restrict__ pv,
                                       int out_code, const void* __restrict__ req_to_token,
                                       const void* __restrict__ req_indices,
                                       const void* __restrict__ cu_k, int64_t total_k,
                                       int64_t max_k, int64_t heads, int64_t dim, int64_t batch,
                                       int64_t max_tokens, int64_t max_reqs, bool r_i64,
                                       bool ri_i64, bool c_i64) {
  const int64_t b = blockIdx.x;
  if (b >= batch) {
    return;
  }
  const int64_t start = LoadIdx(cu_k, b, c_i64);
  const int64_t end = LoadIdx(cu_k, b + 1, c_i64);
  int64_t len = end - start;
  if (len < 0) len = 0;
  if (len > max_k) len = max_k;
  const int64_t req = LoadIdx(req_indices, b, ri_i64);
  const int64_t hd = heads * dim;
  const int64_t base = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.y) * blockDim.x;
  for (int64_t e = base; e < max_k * hd; e += stride) {
    const int64_t token = e / hd;
    if (token >= len || start + token >= total_k) {
      continue;
    }
    const int64_t col = e % hd;
    const int64_t src_idx = req * max_tokens + token;
    if (token >= max_tokens) {
      continue;
    }
    const int64_t slot = LoadIdx(req_to_token, src_idx, r_i64);
    if (slot < 0) {
      continue;
    }
    const int64_t src = slot * hd + col;
    const int64_t dst = (start + token) * hd + col;
    StoreValue(pk, dst, out_code, LoadValue(k, src, in_code));
    StoreValue(pv, dst, out_code, LoadValue(v, src, in_code));
  }
}

void CheckMqaInputs(const torch::Tensor& q, const torch::Tensor& k, const char* op,
                    int& q_code, int& k_code, int64_t& rows, int64_t& heads, int64_t& dim,
                    int64_t& keys) {
  TORCH_CHECK(q.is_cpu() || q.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  const auto device = q.device();
  TORCH_CHECK(k.device() == device, "tinyops.", op, ": k device mismatch");
  TORCH_CHECK(q.dim() == 3 && q.is_contiguous(), "tinyops.", op, ": q must be contiguous 3-D");
  TORCH_CHECK(k.dim() == 3 && k.size(1) == 1 && k.is_contiguous(),
              "tinyops.", op, ": k must be contiguous (keys, 1, D)");
  q_code = ValueCodeOf(q, op, true);
  k_code = ValueCodeOf(k, op, true);
  rows = q.size(0);
  heads = q.size(1);
  dim = q.size(2);
  keys = k.size(0);
  TORCH_CHECK(heads > 0 && dim > 0, "tinyops.", op, ": q heads/head_dim must be positive");
  TORCH_CHECK(k.size(2) == dim, "tinyops.", op, ": q and k head_dim must match");
}

}  // namespace

torch::Tensor QsaMqaLogits(const torch::Tensor& q, const torch::Tensor& k,
                           const torch::Tensor& row_starts, const torch::Tensor& row_ends,
                           double score_scale) {
  const char* op = "qsa_mqa_logits";
  int q_code = 0, k_code = 0;
  int64_t rows = 0, heads = 0, dim = 0, keys = 0;
  CheckMqaInputs(q, k, op, q_code, k_code, rows, heads, dim, keys);
  const auto device = q.device();
  CheckIntTensor(row_starts, "row_starts", device, op);
  CheckIntTensor(row_ends, "row_ends", device, op);
  TORCH_CHECK(row_starts.dim() == 1 && row_starts.size(0) == rows,
              "tinyops.", op, ": row_starts must be (rows,)");
  TORCH_CHECK(row_ends.dim() == 1 && row_ends.size(0) == rows,
              "tinyops.", op, ": row_ends must be (rows,)");
  auto out = torch::empty({rows, keys}, q.options().dtype(at::kFloat));
  if (rows == 0 || keys == 0) {
    return out;
  }
  const float inv_scale = ResolveScale(score_scale, dim);
  if (q.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    const dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>((keys + 3) / 4));
    QsaMqaLogitsKernel<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr(), q_code, k.data_ptr(), k_code, row_starts.data_ptr(), row_ends.data_ptr(),
        inv_scale, heads, dim, keys, keys, keys, false, row_starts.scalar_type() == at::kLong,
        row_ends.scalar_type() == at::kLong, out.data_ptr<float>());
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    QsaMqaLogitsCpu(q.data_ptr(), q_code, k.data_ptr(), k_code, rows, heads, dim, keys,
                    row_starts, row_ends, inv_scale, false, 0, out.data_ptr<float>());
  }
  return out;
}

torch::Tensor QsaMqaLogitsRelative(const torch::Tensor& q, const torch::Tensor& k,
                                   const torch::Tensor& row_starts, const torch::Tensor& row_ends,
                                   int64_t width, double score_scale) {
  const char* op = "qsa_mqa_logits_relative";
  int q_code = 0, k_code = 0;
  int64_t rows = 0, heads = 0, dim = 0, keys = 0;
  CheckMqaInputs(q, k, op, q_code, k_code, rows, heads, dim, keys);
  const auto device = q.device();
  CheckIntTensor(row_starts, "row_starts", device, op);
  CheckIntTensor(row_ends, "row_ends", device, op);
  TORCH_CHECK(row_starts.dim() == 1 && row_starts.size(0) == rows,
              "tinyops.", op, ": row_starts must be (rows,)");
  TORCH_CHECK(row_ends.dim() == 1 && row_ends.size(0) == rows,
              "tinyops.", op, ": row_ends must be (rows,)");
  TORCH_CHECK(width >= 0, "tinyops.", op, ": width must be non-negative");
  auto out = torch::empty({rows, width}, q.options().dtype(at::kFloat));
  if (rows == 0 || width == 0) {
    return out;
  }
  const float inv_scale = ResolveScale(score_scale, dim);
  if (q.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    const dim3 grid(static_cast<unsigned int>(rows),
                    static_cast<unsigned int>((width + 3) / 4));
    QsaMqaLogitsKernel<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr(), q_code, k.data_ptr(), k_code, row_starts.data_ptr(), row_ends.data_ptr(),
        inv_scale, heads, dim, keys, width, width, true, row_starts.scalar_type() == at::kLong,
        row_ends.scalar_type() == at::kLong, out.data_ptr<float>());
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    QsaMqaLogitsCpu(q.data_ptr(), q_code, k.data_ptr(), k_code, rows, heads, dim, keys,
                    row_starts, row_ends, inv_scale, true, width, out.data_ptr<float>());
  }
  return out;
}

torch::Tensor QsaMqaLogitsDecode(const torch::Tensor& q, const torch::Tensor& k_cache,
                                 const torch::Tensor& page_table, const torch::Tensor& context_lens,
                                 int64_t max_model_len, double score_scale) {
  const char* op = "qsa_mqa_logits_decode";
  TORCH_CHECK(q.is_cpu() || q.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  const auto device = q.device();
  TORCH_CHECK(k_cache.device() == device && page_table.device() == device &&
                  context_lens.device() == device,
              "tinyops.", op, ": device mismatch");
  TORCH_CHECK(q.dim() == 3 && q.is_contiguous(), "tinyops.", op, ": q must be contiguous 3-D");
  TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(2) == 1 && k_cache.is_contiguous(),
              "tinyops.", op, ": k_cache must be contiguous (pages, page_size, 1, D)");
  const int q_code = ValueCodeOf(q, op, true);
  const int k_code = ValueCodeOf(k_cache, op, true);
  const int64_t batch = q.size(0);
  const int64_t heads = q.size(1);
  const int64_t dim = q.size(2);
  const int64_t num_pages = k_cache.size(0);
  const int64_t page_size = k_cache.size(1);
  TORCH_CHECK(page_size > 0, "tinyops.", op, ": k_cache page_size must be positive");
  TORCH_CHECK(k_cache.size(3) == dim, "tinyops.", op, ": q and k_cache head_dim must match");
  CheckIntTensor(page_table, "page_table", device, op);
  CheckIntTensor(context_lens, "context_lens", device, op);
  TORCH_CHECK(page_table.dim() == 2 && page_table.size(0) == batch,
              "tinyops.", op, ": page_table must be (batch, max_pages)");
  TORCH_CHECK(context_lens.dim() == 1 && context_lens.size(0) == batch,
              "tinyops.", op, ": context_lens must be (batch,)");
  TORCH_CHECK(max_model_len >= 0, "tinyops.", op, ": max_model_len must be non-negative");
  auto out = torch::empty({batch, max_model_len}, q.options().dtype(at::kFloat));
  if (batch == 0 || max_model_len == 0) {
    return out;
  }
  const int64_t max_pages = page_table.size(1);
  const float inv_scale = ResolveScale(score_scale, dim);
  if (q.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    const dim3 grid(static_cast<unsigned int>(batch),
                    static_cast<unsigned int>((max_model_len + 3) / 4));
    QsaMqaLogitsDecodeKernel<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr(), q_code, k_cache.data_ptr(), k_code, page_table.data_ptr(),
        context_lens.data_ptr(), inv_scale, heads, dim, page_size, num_pages, max_pages,
        max_model_len, page_table.scalar_type() == at::kLong,
        context_lens.scalar_type() == at::kLong, out.data_ptr<float>());
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    QsaMqaLogitsDecodeCpu(q.data_ptr(), q_code, k_cache.data_ptr(), k_code, page_table,
                          context_lens, batch, heads, dim, page_size, num_pages, max_pages,
                          max_model_len, inv_scale, out.data_ptr<float>());
  }
  return out;
}

torch::Tensor QsaTopk(const torch::Tensor& logits, const torch::Tensor& row_starts,
                      const torch::Tensor& row_ends, int64_t topk) {
  const char* op = "qsa_topk";
  TORCH_CHECK(logits.is_cpu() || logits.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  const auto device = logits.device();
  TORCH_CHECK(logits.dim() == 2 && logits.is_contiguous(), "tinyops.", op,
              ": logits must be contiguous 2-D");
  const int code = ValueCodeOf(logits, op, false);
  CheckIntTensor(row_starts, "row_starts", device, op);
  CheckIntTensor(row_ends, "row_ends", device, op);
  const int64_t rows = logits.size(0);
  const int64_t width = logits.size(1);
  TORCH_CHECK(row_starts.dim() == 1 && row_starts.size(0) == rows,
              "tinyops.", op, ": row_starts must be (rows,)");
  TORCH_CHECK(row_ends.dim() == 1 && row_ends.size(0) == rows,
              "tinyops.", op, ": row_ends must be (rows,)");
  TORCH_CHECK(topk >= 0, "tinyops.", op, ": topk must be non-negative");
  auto out = torch::full({rows, topk}, -1, logits.options().dtype(at::kInt));
  if (rows == 0 || topk == 0) {
    return out;
  }
  if (logits.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    const int threads = 256;
    const int64_t words = (width + 31) / 32;
    const int64_t words_even = (words + 1) & ~static_cast<int64_t>(1);
    const size_t smem = static_cast<size_t>(words_even) * sizeof(uint32_t) +
                        static_cast<size_t>(threads) * sizeof(float) +
                        static_cast<size_t>(threads + 1) * sizeof(int64_t);
    TORCH_CHECK(smem <= 48 * 1024, "tinyops.", op, ": logits width too large for shared memory");
    QsaTopkKernel<<<static_cast<unsigned int>(rows), threads, smem,
                    at::cuda::getCurrentCUDAStream()>>>(
        logits.data_ptr(), code, row_starts.data_ptr(), row_ends.data_ptr(), rows, width, topk,
        row_starts.scalar_type() == at::kLong, row_ends.scalar_type() == at::kLong,
        out.data_ptr<int32_t>());
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    const int64_t row_bytes = width * (code == kF32 ? 4 : 2);
    std::vector<float> dense(static_cast<size_t>(rows * width));
    for (int64_t i = 0; i < rows * width; ++i) {
      dense[static_cast<size_t>(i)] = LoadValue(logits.data_ptr(), i, code);
    }
    (void)row_bytes;
    QsaTopkCpu(dense.data(), rows, width, row_starts, row_ends, topk, out.data_ptr<int32_t>());
  }
  return out;
}

torch::Tensor ExpandQsaBlockIndices(const torch::Tensor& block_indices,
                                    const torch::Tensor& query_positions,
                                    const torch::Tensor& sequence_lengths, int64_t compress_ratio,
                                    int64_t token_topk) {
  const char* op = "expand_qsa_block_indices";
  TORCH_CHECK(block_indices.is_cpu() || block_indices.is_cuda(), "tinyops.", op,
              ": expected CPU or CUDA tensor");
  const auto device = block_indices.device();
  CheckIntTensor(block_indices, "block_indices", device, op);
  CheckIntTensor(query_positions, "query_positions", device, op);
  CheckIntTensor(sequence_lengths, "sequence_lengths", device, op);
  TORCH_CHECK(block_indices.dim() == 2, "tinyops.", op, ": block_indices must be 2-D");
  const int64_t rows = block_indices.size(0);
  const int64_t block_topk = block_indices.size(1);
  TORCH_CHECK(compress_ratio >= 1, "tinyops.", op, ": compress_ratio must be >= 1");
  TORCH_CHECK(token_topk >= 0, "tinyops.", op, ": token_topk must be non-negative");
  const int64_t expected_blocks = (token_topk + compress_ratio - 1) / compress_ratio;
  TORCH_CHECK(block_topk == expected_blocks,
              "tinyops.", op, ": expected block_indices [rows, ", expected_blocks, "], got ",
              block_topk);
  TORCH_CHECK(query_positions.dim() == 1 && query_positions.size(0) == rows,
              "tinyops.", op, ": query_positions must be (rows,)");
  TORCH_CHECK(sequence_lengths.dim() == 1 && sequence_lengths.size(0) == rows,
              "tinyops.", op, ": sequence_lengths must be (rows,)");
  const int64_t final_topk = token_topk + compress_ratio - 1;
  auto out = torch::full({rows, final_topk}, -1, block_indices.options().dtype(at::kInt));
  if (rows == 0 || final_topk == 0) {
    return out;
  }
  if (block_indices.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    ExpandQsaBlockIndicesKernel<<<static_cast<unsigned int>(rows), 32, 0,
                                  at::cuda::getCurrentCUDAStream()>>>(
        block_indices.data_ptr(), block_indices.scalar_type() == at::kLong,
        query_positions.data_ptr(), sequence_lengths.data_ptr(), rows, block_topk,
        compress_ratio, token_topk, final_topk, query_positions.scalar_type() == at::kLong,
        sequence_lengths.scalar_type() == at::kLong, out.data_ptr<int32_t>());
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    const bool b_i64 = block_indices.scalar_type() == at::kLong;
    const bool q_i64 = query_positions.scalar_type() == at::kLong;
    const bool l_i64 = sequence_lengths.scalar_type() == at::kLong;
    for (int64_t r = 0; r < rows; ++r) {
      const int64_t qpos = LoadIdx(query_positions.data_ptr(), r, q_i64);
      const int64_t slen = LoadIdx(sequence_lengths.data_ptr(), r, l_i64);
      ExpandRow(block_indices.data_ptr(), b_i64, r, block_topk, qpos, slen, compress_ratio,
                token_topk, out.data_ptr<int32_t>() + r * final_topk, final_topk);
    }
  }
  return out;
}

torch::Tensor GatherQsaCompressedKeys(const torch::Tensor& compressed,
                                      const torch::Tensor& token_slot_table,
                                      const torch::Tensor& cu_blocks, int64_t total_blocks,
                                      int64_t max_blocks, int64_t compress_ratio) {
  const char* op = "gather_qsa_compressed_keys";
  TORCH_CHECK(compressed.is_cpu() || compressed.is_cuda(), "tinyops.", op,
              ": expected CPU or CUDA tensor");
  const auto device = compressed.device();
  TORCH_CHECK(compressed.dim() == 3 && compressed.is_contiguous(),
              "tinyops.", op, ": compressed must be contiguous 3-D (slots, heads, dim)");
  CheckIntTensor(token_slot_table, "token_slot_table", device, op);
  CheckIntTensor(cu_blocks, "cu_blocks", device, op);
  TORCH_CHECK(token_slot_table.dim() == 2, "tinyops.", op,
              ": token_slot_table must be (seqs, max_tokens)");
  TORCH_CHECK(cu_blocks.dim() == 1 && cu_blocks.size(0) >= 1,
              "tinyops.", op, ": cu_blocks must be (seqs + 1,)");
  const int64_t num_seqs = cu_blocks.size(0) - 1;
  TORCH_CHECK(token_slot_table.size(0) >= num_seqs,
              "tinyops.", op, ": token_slot_table must have at least num_seqs rows");
  TORCH_CHECK(total_blocks >= 0 && max_blocks >= 0,
              "tinyops.", op, ": total_blocks/max_blocks must be non-negative");
  TORCH_CHECK(compress_ratio >= 1, "tinyops.", op, ": compress_ratio must be >= 1");
  auto out = torch::empty({total_blocks, compressed.size(1), compressed.size(2)},
                          compressed.options());
  if (total_blocks == 0 || num_seqs == 0) {
    return out;
  }
  const int64_t row_bytes = compressed.size(1) * compressed.size(2) * compressed.element_size();
  const int64_t table_stride = token_slot_table.size(1);
  const bool s_i64 = token_slot_table.scalar_type() == at::kLong;
  const bool c_i64 = cu_blocks.scalar_type() == at::kLong;
  if (compressed.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    const dim3 grid(static_cast<unsigned int>(num_seqs),
                    static_cast<unsigned int>((max_blocks + 7) / 8));
    GatherQsaCompressedKeysKernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint8_t*>(compressed.data_ptr()),
        reinterpret_cast<uint8_t*>(out.data_ptr()), token_slot_table.data_ptr(),
        cu_blocks.data_ptr(), table_stride, row_bytes, total_blocks, num_seqs, compress_ratio,
        compressed.size(0), s_i64, c_i64);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    const uint8_t* src_base = reinterpret_cast<const uint8_t*>(compressed.data_ptr());
    uint8_t* dst_base = reinterpret_cast<uint8_t*>(out.data_ptr());
    for (int64_t seq = 0; seq < num_seqs; ++seq) {
      const int64_t start = LoadIdx(cu_blocks.data_ptr(), seq, c_i64);
      const int64_t end = LoadIdx(cu_blocks.data_ptr(), seq + 1, c_i64);
      const int64_t count = end - start;
      for (int64_t j = 0; j < count && j < max_blocks; ++j) {
        const int64_t out_row = start + j;
        if (out_row < 0 || out_row >= total_blocks) {
          continue;
        }
        const int64_t slot_col = j * compress_ratio;
        if (slot_col >= table_stride) {
          continue;
        }
        const int64_t slot = LoadIdx(token_slot_table.data_ptr(), seq * table_stride + slot_col, s_i64);
        const int64_t src_row = slot / compress_ratio;
        if (src_row < 0 || src_row >= compressed.size(0)) {
          continue;
        }
        std::memcpy(dst_base + out_row * row_bytes, src_base + src_row * row_bytes,
                    static_cast<size_t>(row_bytes));
      }
    }
  }
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> PackQsaPrefillKv(
    const torch::Tensor& k, const torch::Tensor& v, const torch::Tensor& req_to_token,
    const torch::Tensor& req_indices, const torch::Tensor& cu_k, int64_t total_k, int64_t max_k,
    const std::optional<at::ScalarType>& out_dtype_opt) {
  const char* op = "pack_qsa_prefill_kv";
  TORCH_CHECK(k.is_cpu() || k.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  const auto device = k.device();
  TORCH_CHECK(v.device() == device && req_to_token.device() == device &&
                  req_indices.device() == device && cu_k.device() == device,
              "tinyops.", op, ": device mismatch");
  TORCH_CHECK(k.dim() == 3 && k.is_contiguous(), "tinyops.", op, ": k must be contiguous 3-D");
  TORCH_CHECK(v.sizes() == k.sizes() && v.is_contiguous() && v.scalar_type() == k.scalar_type(),
              "tinyops.", op, ": v must match k's shape/dtype and be contiguous");
  const int in_code = ValueCodeOf(k, op, true);
  const at::ScalarType out_dtype = out_dtype_opt.value_or(k.scalar_type());
  int out_code = 0;
  if (out_dtype == at::kFloat) {
    out_code = kF32;
  } else if (out_dtype == at::kHalf) {
    out_code = kF16;
  } else if (out_dtype == at::kBFloat16) {
    out_code = kBF16;
  } else {
    TORCH_CHECK(false, "tinyops.", op, ": out_dtype must be float32/float16/bfloat16, got ",
                out_dtype);
  }
  CheckIntTensor(req_to_token, "req_to_token", device, op);
  CheckIntTensor(req_indices, "req_indices", device, op);
  CheckIntTensor(cu_k, "cu_k", device, op);
  TORCH_CHECK(req_to_token.dim() == 2, "tinyops.", op, ": req_to_token must be (max_reqs, max_tokens)");
  TORCH_CHECK(req_indices.dim() == 1, "tinyops.", op, ": req_indices must be (B,)");
  TORCH_CHECK(cu_k.dim() == 1 && cu_k.size(0) == req_indices.size(0) + 1,
              "tinyops.", op, ": cu_k must be (B + 1,)");
  TORCH_CHECK(total_k >= 0 && max_k >= 0, "tinyops.", op, ": total_k/max_k must be non-negative");
  auto opts = k.options().dtype(out_dtype);
  auto packed_k = torch::empty({total_k, k.size(1), k.size(2)}, opts);
  auto packed_v = torch::empty({total_k, k.size(1), k.size(2)}, opts);
  const int64_t batch = req_indices.size(0);
  if (batch == 0 || total_k == 0 || max_k == 0) {
    return {packed_k, packed_v};
  }
  const int64_t heads = k.size(1);
  const int64_t dim = k.size(2);
  const int64_t max_reqs = req_to_token.size(0);
  const int64_t max_tokens = req_to_token.size(1);
  const bool r_i64 = req_to_token.scalar_type() == at::kLong;
  const bool ri_i64 = req_indices.scalar_type() == at::kLong;
  const bool c_i64 = cu_k.scalar_type() == at::kLong;
  const int64_t hd = heads * dim;
  if (k.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    const int64_t blocks_y = std::max<int64_t>(1, (max_k * hd + 255) / 256);
    TORCH_CHECK(blocks_y <= 65535, "tinyops.", op, ": max_k * H * D too large");
    const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(blocks_y));
    PackQsaPrefillKvKernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        k.data_ptr(), v.data_ptr(), in_code, packed_k.data_ptr(), packed_v.data_ptr(), out_code,
        req_to_token.data_ptr(), req_indices.data_ptr(), cu_k.data_ptr(), total_k, max_k, heads,
        dim, batch, max_tokens, max_reqs, r_i64, ri_i64, c_i64);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    for (int64_t b = 0; b < batch; ++b) {
      const int64_t start = LoadIdx(cu_k.data_ptr(), b, c_i64);
      const int64_t end = LoadIdx(cu_k.data_ptr(), b + 1, c_i64);
      int64_t len = end - start;
      if (len < 0) len = 0;
      if (len > max_k) len = max_k;
      const int64_t req = LoadIdx(req_indices.data_ptr(), b, ri_i64);
      for (int64_t t = 0; t < len && t < max_tokens; ++t) {
        if (start + t >= total_k) {
          break;
        }
        const int64_t slot = LoadIdx(req_to_token.data_ptr(), req * max_tokens + t, r_i64);
        if (slot < 0) {
          continue;
        }
        for (int64_t col = 0; col < hd; ++col) {
          const int64_t src = slot * hd + col;
          const int64_t dst = (start + t) * hd + col;
          StoreValue(packed_k.data_ptr(), dst, out_code, LoadValue(k.data_ptr(), src, in_code));
          StoreValue(packed_v.data_ptr(), dst, out_code, LoadValue(v.data_ptr(), src, in_code));
        }
      }
    }
  }
  return {packed_k, packed_v};
}

}  // namespace tinyops
