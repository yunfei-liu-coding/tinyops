/*!
 * \file tinyops/ops/qsa_sparse_attn.cu
 * \brief Sparse GQA attention over top-k selected token indices (Qwen4 QSA).
 *
 * sparse_gqa_prefill: packed ragged sequences (cu_seqlens shared by q/k/v),
 * causal over the selected indices (row i attends min(topk, i + 1) entries).
 * sparse_gqa_decode: paged KV-pool slots via req_to_token, split-K partial
 * softmax + log-sum-exp combine. Multiple query rows per request (MTP verify)
 * are naturally supported by passing row_req_indices / seq_lens per row.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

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

__host__ __device__ __forceinline__ float ExpF(float x) {
#ifdef __CUDA_ARCH__
  return expf(x);
#else
  return std::exp(x);
#endif
}

__host__ __device__ __forceinline__ float LogF(float x) {
#ifdef __CUDA_ARCH__
  return logf(x);
#else
  return std::log(x);
#endif
}

constexpr int kMaxHeadIters = 8;  // head_dim <= 256

// ---------------------------------------------------------------------------
// Prefill
// ---------------------------------------------------------------------------
template <typename T>
void SparseGqaPrefillCpu(const T* q, const T* k, const T* v, const void* indices, bool idx_i64,
                         const void* cu_seqlens, bool cu_i64, int64_t total_q, int64_t hq,
                         int64_t hk, int64_t dim, int64_t topk, bool idx_3d, int64_t batch,
                         float scale, T* out) {
  const int64_t group = hq / hk;
  std::vector<float> qv(static_cast<size_t>(dim));
  std::vector<float> acc(static_cast<size_t>(dim));
  for (int64_t b = 0; b < batch; ++b) {
    int64_t start = LoadIdx(cu_seqlens, b, cu_i64);
    int64_t end = LoadIdx(cu_seqlens, b + 1, cu_i64);
    start = std::max<int64_t>(0, std::min<int64_t>(start, total_q));
    end = std::max<int64_t>(start, std::min<int64_t>(end, total_q));
    const int64_t len = end - start;
    for (int64_t qi = 0; qi < len; ++qi) {
      const int64_t row = start + qi;
      const int64_t row_topk = std::min<int64_t>(topk, qi + 1);
      for (int64_t h = 0; h < hq; ++h) {
        const int64_t g = h / group;
        const int64_t idx_base = idx_3d ? (row * hk + g) * topk : row * topk;
        const T* qrow = q + (row * hq + h) * dim;
        for (int64_t d = 0; d < dim; ++d) {
          qv[static_cast<size_t>(d)] = static_cast<float>(qrow[d]);
          acc[static_cast<size_t>(d)] = 0.0f;
        }
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        for (int64_t j = 0; j < row_topk; ++j) {
          const int64_t token = LoadIdx(indices, idx_base + j, idx_i64);
          if (token < 0 || token >= len) {
            continue;
          }
          const int64_t krow_idx = start + token;
          const T* krow = k + (krow_idx * hk + g) * dim;
          const T* vrow = v + (krow_idx * hk + g) * dim;
          float dot = 0.0f;
          for (int64_t d = 0; d < dim; ++d) {
            dot += qv[static_cast<size_t>(d)] * static_cast<float>(krow[d]);
          }
          const float s = dot * scale;
          const float m_new = std::max(m, s);
          const float alpha = m == -std::numeric_limits<float>::infinity() ? 0.0f : ExpF(m - m_new);
          const float p = ExpF(s - m_new);
          l = l * alpha + p;
          for (int64_t d = 0; d < dim; ++d) {
            acc[static_cast<size_t>(d)] =
                acc[static_cast<size_t>(d)] * alpha + p * static_cast<float>(vrow[d]);
          }
          m = m_new;
        }
        T* orow = out + (row * hq + h) * dim;
        if (l > 0.0f) {
          const float inv_l = 1.0f / l;
          for (int64_t d = 0; d < dim; ++d) {
            orow[d] = static_cast<T>(acc[static_cast<size_t>(d)] * inv_l);
          }
        } else {
          for (int64_t d = 0; d < dim; ++d) {
            orow[d] = static_cast<T>(0.0f);
          }
        }
      }
    }
  }
}

template <typename T>
__global__ void SparseGqaPrefillKernel(const T* __restrict__ q, const T* __restrict__ k,
                                       const T* __restrict__ v, const void* __restrict__ indices,
                                       bool idx_i64, const void* __restrict__ cu_seqlens,
                                       bool cu_i64, int64_t total_q, int64_t hq, int64_t hk,
                                       int64_t dim, int64_t topk, bool idx_3d, int64_t batch,
                                       float scale, T* __restrict__ out) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t row = blockIdx.x;
  const int64_t g = blockIdx.y;
  if (row >= total_q) {
    return;
  }
  // Locate the sequence containing this query row (cu_seqlens is monotonic).
  int64_t lo = 0;
  int64_t hi = batch;
  while (lo + 1 < hi) {
    const int64_t mid = (lo + hi) >> 1;
    const int64_t v_mid = LoadIdx(cu_seqlens, mid, cu_i64);
    if (row >= v_mid) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  int64_t seq_start = LoadIdx(cu_seqlens, lo, cu_i64);
  int64_t seq_end = LoadIdx(cu_seqlens, lo + 1, cu_i64);
  seq_start = seq_start < 0 ? 0 : (seq_start > total_q ? total_q : seq_start);
  seq_end = seq_end < seq_start ? seq_start : (seq_end > total_q ? total_q : seq_end);
  const int64_t len = seq_end - seq_start;
  const int64_t qi = row - seq_start;
  if (qi < 0 || qi >= len) {
    return;
  }
  const int64_t row_topk = topk < (qi + 1) ? topk : (qi + 1);
  const int64_t group = hq / hk;
  for (int64_t h = g * group + warp; h < (g + 1) * group; h += 4) {
    float qv[kMaxHeadIters];
    float acc[kMaxHeadIters];
#pragma unroll
    for (int r = 0; r < kMaxHeadIters; ++r) {
      const int64_t d = static_cast<int64_t>(lane) + r * 32;
      qv[r] = (d < dim) ? static_cast<float>(q[(row * hq + h) * dim + d]) : 0.0f;
      acc[r] = 0.0f;
    }
    const int64_t idx_base = idx_3d ? (row * hk + g) * topk : row * topk;
    float m = -INFINITY;
    float l = 0.0f;
    for (int64_t j = 0; j < row_topk; ++j) {
      const int64_t token = LoadIdx(indices, idx_base + j, idx_i64);
      if (token < 0 || token >= len) {
        continue;
      }
      const int64_t krow_idx = seq_start + token;
      const T* krow = k + (krow_idx * hk + g) * dim;
      const T* vrow = v + (krow_idx * hk + g) * dim;
      float dot = 0.0f;
#pragma unroll
      for (int r = 0; r < kMaxHeadIters; ++r) {
        const int64_t d = static_cast<int64_t>(lane) + r * 32;
        if (d < dim) {
          dot += qv[r] * static_cast<float>(krow[d]);
        }
      }
      dot = WarpReduceSum(dot);
      const float s = dot * scale;
      const float m_new = fmaxf(m, s);
      const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
      const float p = expf(s - m_new);
      l = l * alpha + p;
#pragma unroll
      for (int r = 0; r < kMaxHeadIters; ++r) {
        const int64_t d = static_cast<int64_t>(lane) + r * 32;
        if (d < dim) {
          acc[r] = acc[r] * alpha + p * static_cast<float>(vrow[d]);
        }
      }
      m = m_new;
    }
    const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
    T* orow = out + (row * hq + h) * dim;
#pragma unroll
    for (int r = 0; r < kMaxHeadIters; ++r) {
      const int64_t d = static_cast<int64_t>(lane) + r * 32;
      if (d < dim) {
        orow[d] = static_cast<T>(acc[r] * inv_l);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Decode / verify (split-K + combine)
// ---------------------------------------------------------------------------
template <typename T>
void SparseGqaDecodeCpu(const T* q, const T* k_cache, const T* v_cache,
                        const void* req_to_token, bool r_i64, const void* row_req_indices,
                        bool ri_i64, const void* indices, bool idx_i64, const void* seq_lens,
                        bool l_i64, int64_t rows, int64_t hq, int64_t hk, int64_t dim,
                        int64_t topk, int64_t max_tokens, int64_t slots, float scale, T* out) {
  const int64_t group = hq / hk;
  std::vector<float> acc(static_cast<size_t>(dim));
  for (int64_t row = 0; row < rows; ++row) {
    const int64_t req = LoadIdx(row_req_indices, row, ri_i64);
    const int64_t seq_len = LoadIdx(seq_lens, row, l_i64);
    const int64_t idx_base = row * topk;
    for (int64_t h = 0; h < hq; ++h) {
      const int64_t g = h / group;
      const T* qrow = q + (row * hq + h) * dim;
      for (int64_t d = 0; d < dim; ++d) {
        acc[static_cast<size_t>(d)] = 0.0f;
      }
      float m = -std::numeric_limits<float>::infinity();
      float l = 0.0f;
      for (int64_t j = 0; j < topk; ++j) {
        const int64_t pos = LoadIdx(indices, idx_base + j, idx_i64);
        if (pos < 0 || pos >= seq_len || pos >= max_tokens) {
          continue;
        }
        const int64_t slot = LoadIdx(req_to_token, req * max_tokens + pos, r_i64);
        if (slot < 0 || slot >= slots) {
          continue;
        }
        const T* krow = k_cache + (slot * hk + g) * dim;
        const T* vrow = v_cache + (slot * hk + g) * dim;
        float dot = 0.0f;
        for (int64_t d = 0; d < dim; ++d) {
          dot += static_cast<float>(qrow[d]) * static_cast<float>(krow[d]);
        }
        const float s = dot * scale;
        const float m_new = std::max(m, s);
        const float alpha = m == -std::numeric_limits<float>::infinity() ? 0.0f : ExpF(m - m_new);
        const float p = ExpF(s - m_new);
        l = l * alpha + p;
        for (int64_t d = 0; d < dim; ++d) {
          acc[static_cast<size_t>(d)] =
              acc[static_cast<size_t>(d)] * alpha + p * static_cast<float>(vrow[d]);
        }
        m = m_new;
      }
      T* orow = out + (row * hq + h) * dim;
      if (l > 0.0f) {
        const float inv_l = 1.0f / l;
        for (int64_t d = 0; d < dim; ++d) {
          orow[d] = static_cast<T>(acc[static_cast<size_t>(d)] * inv_l);
        }
      } else {
        for (int64_t d = 0; d < dim; ++d) {
          orow[d] = static_cast<T>(0.0f);
        }
      }
    }
  }
}

template <typename T>
__global__ void SparseGqaDecodeSplitKernel(
    const T* __restrict__ q, const T* __restrict__ k_cache, const T* __restrict__ v_cache,
    const void* __restrict__ req_to_token, bool r_i64, const void* __restrict__ row_req_indices,
    bool ri_i64, const void* __restrict__ indices, bool idx_i64, const void* __restrict__ seq_lens,
    bool l_i64, int64_t hq, int64_t hk, int64_t dim, int64_t topk, int64_t max_tokens,
    int64_t slots, float scale, int64_t split_len, float* __restrict__ part_out,
    float* __restrict__ part_lse) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t row = blockIdx.x;
  const int64_t g = blockIdx.y;
  const int64_t split = blockIdx.z;
  const int64_t req = LoadIdx(row_req_indices, row, ri_i64);
  const int64_t seq_len = LoadIdx(seq_lens, row, l_i64);
  const int64_t group = hq / hk;
  const int64_t idx_base = row * topk;
  const int64_t split_start = split * split_len;
  const int64_t split_end = topk < split_start + split_len ? topk : (split_start + split_len);
  const int64_t num_splits = gridDim.z;
  for (int64_t h = g * group + warp; h < (g + 1) * group; h += 4) {
    float qv[kMaxHeadIters];
    float acc[kMaxHeadIters];
#pragma unroll
    for (int r = 0; r < kMaxHeadIters; ++r) {
      const int64_t d = static_cast<int64_t>(lane) + r * 32;
      qv[r] = (d < dim) ? static_cast<float>(q[(row * hq + h) * dim + d]) : 0.0f;
      acc[r] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;
    for (int64_t j = split_start; j < split_end; ++j) {
      const int64_t pos = LoadIdx(indices, idx_base + j, idx_i64);
      if (pos < 0 || pos >= seq_len || pos >= max_tokens) {
        continue;
      }
      const int64_t slot = LoadIdx(req_to_token, req * max_tokens + pos, r_i64);
      if (slot < 0 || slot >= slots) {
        continue;
      }
      const T* krow = k_cache + (slot * hk + g) * dim;
      const T* vrow = v_cache + (slot * hk + g) * dim;
      float dot = 0.0f;
#pragma unroll
      for (int r = 0; r < kMaxHeadIters; ++r) {
        const int64_t d = static_cast<int64_t>(lane) + r * 32;
        if (d < dim) {
          dot += qv[r] * static_cast<float>(krow[d]);
        }
      }
      dot = WarpReduceSum(dot);
      const float s = dot * scale;
      const float m_new = fmaxf(m, s);
      const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
      const float p = expf(s - m_new);
      l = l * alpha + p;
#pragma unroll
      for (int r = 0; r < kMaxHeadIters; ++r) {
        const int64_t d = static_cast<int64_t>(lane) + r * 32;
        if (d < dim) {
          acc[r] = acc[r] * alpha + p * static_cast<float>(vrow[d]);
        }
      }
      m = m_new;
    }
    const bool has = l > 0.0f;
    const float inv_l = has ? (1.0f / l) : 0.0f;
    float* prow = part_out + (((row * hq + h) * num_splits + split) * dim);
#pragma unroll
    for (int r = 0; r < kMaxHeadIters; ++r) {
      const int64_t d = static_cast<int64_t>(lane) + r * 32;
      if (d < dim) {
        prow[d] = acc[r] * inv_l;
      }
    }
    if (lane == 0) {
      part_lse[(row * hq + h) * num_splits + split] = has ? (m + logf(l)) : -INFINITY;
    }
  }
}

__global__ void SparseGqaDecodeCombineKernel(const float* __restrict__ part_out,
                                             const float* __restrict__ part_lse,
                                             float* __restrict__ out, int64_t rows, int64_t hq,
                                             int64_t dim, int64_t num_splits) {
  const int64_t row = blockIdx.x;
  const int64_t h = blockIdx.y;
  if (row >= rows || h >= hq) {
    return;
  }
  const float* lse_row = part_lse + (row * hq + h) * num_splits;
  float top = -INFINITY;
  for (int64_t s = 0; s < num_splits; ++s) {
    top = fmaxf(top, lse_row[s]);
  }
  for (int64_t d = threadIdx.x; d < dim; d += blockDim.x) {
    float total = 0.0f;
    float sum = 0.0f;
    for (int64_t s = 0; s < num_splits; ++s) {
      const float lse = lse_row[s];
      if (lse == -INFINITY) {
        continue;
      }
      const float w = expf(lse - top);
      total += w;
      sum += w * part_out[(((row * hq + h) * num_splits + s) * dim) + d];
    }
    out[(row * hq + h) * dim + d] = total > 0.0f ? (sum / total) : 0.0f;
  }
}

void CheckSparseInputs(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                       const char* op, int64_t& hq, int64_t& hk, int64_t& dim) {
  TORCH_CHECK(q.is_cpu() || q.is_cuda(), "tinyops.", op, ": expected CPU or CUDA tensor");
  const auto device = q.device();
  TORCH_CHECK(k.device() == device && v.device() == device, "tinyops.", op, ": device mismatch");
  TORCH_CHECK(q.dim() == 3 && q.is_contiguous(), "tinyops.", op, ": q must be contiguous 3-D");
  TORCH_CHECK(k.dim() == 3 && k.is_contiguous(), "tinyops.", op, ": k must be contiguous 3-D");
  TORCH_CHECK(v.dim() == 3 && v.is_contiguous(), "tinyops.", op, ": v must be contiguous 3-D");
  TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(),
              "tinyops.", op, ": q/k/v must share a dtype");
  TORCH_CHECK(q.scalar_type() == at::kFloat || q.scalar_type() == at::kHalf ||
                  q.scalar_type() == at::kBFloat16,
              "tinyops.", op, ": q/k/v must be float32/float16/bfloat16, got ", q.scalar_type());
  hq = q.size(1);
  dim = q.size(2);
  hk = k.size(1);
  TORCH_CHECK(v.sizes() == k.sizes(), "tinyops.", op, ": v must match k's shape");
  TORCH_CHECK(k.size(2) == dim, "tinyops.", op, ": q and k head_dim must match");
  TORCH_CHECK(hq > 0 && hk > 0 && dim > 0 && dim <= 32 * kMaxHeadIters,
              "tinyops.", op, ": invalid head shape");
  TORCH_CHECK(hq % hk == 0, "tinyops.", op, ": query heads must be divisible by KV heads");
}

}  // namespace

torch::Tensor SparseGqaPrefill(const torch::Tensor& q, const torch::Tensor& k,
                               const torch::Tensor& v, const torch::Tensor& indices,
                               const torch::Tensor& cu_seqlens, double scale) {
  const char* op = "sparse_gqa_prefill";
  int64_t hq = 0, hk = 0, dim = 0;
  CheckSparseInputs(q, k, v, op, hq, hk, dim);
  const auto device = q.device();
  TORCH_CHECK(indices.device() == device && cu_seqlens.device() == device,
              "tinyops.", op, ": device mismatch");
  TORCH_CHECK(indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong,
              "tinyops.", op, ": indices must be int32/int64");
  TORCH_CHECK(indices.is_contiguous(), "tinyops.", op, ": indices must be contiguous");
  TORCH_CHECK(cu_seqlens.scalar_type() == at::kInt || cu_seqlens.scalar_type() == at::kLong,
              "tinyops.", op, ": cu_seqlens must be int32/int64");
  TORCH_CHECK(cu_seqlens.is_contiguous() && cu_seqlens.dim() == 1 && cu_seqlens.size(0) >= 1,
              "tinyops.", op, ": cu_seqlens must be contiguous (B + 1,)");
  const int64_t total_q = q.size(0);
  const int64_t topk = indices.size(-1);
  const bool idx_3d = indices.dim() == 3;
  TORCH_CHECK(indices.dim() == 2 || idx_3d, "tinyops.", op,
              ": indices must be (Tq, topk) or (Tq, Hk, topk)");
  TORCH_CHECK(indices.size(0) == total_q && (!idx_3d || indices.size(1) == hk),
              "tinyops.", op, ": indices shape mismatch");
  const int64_t batch = cu_seqlens.size(0) - 1;
  TORCH_CHECK(batch >= 0, "tinyops.", op, ": invalid cu_seqlens");
  auto out = torch::empty_like(q);
  if (total_q == 0 || topk == 0 || batch == 0) {
    if (total_q > 0) {
      out.zero_();
    }
    return out;
  }
  const float scale_f = scale > 0.0 ? static_cast<float>(scale)
                                    : static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim)));
  const bool idx_i64 = indices.scalar_type() == at::kLong;
  const bool cu_i64 = cu_seqlens.scalar_type() == at::kLong;
  if (q.is_cuda()) {
    const c10::cuda::CUDAGuard guard(device);
    const dim3 grid(static_cast<unsigned int>(total_q), static_cast<unsigned int>(hk));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, q.scalar_type(), "sparse_gqa_prefill", [&] {
      SparseGqaPrefillKernel<scalar_t><<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const scalar_t*>(q.data_ptr()),
          reinterpret_cast<const scalar_t*>(k.data_ptr()),
          reinterpret_cast<const scalar_t*>(v.data_ptr()), indices.data_ptr(), idx_i64,
          cu_seqlens.data_ptr(), cu_i64, total_q, hq, hk, dim, topk, idx_3d, batch, scale_f,
          reinterpret_cast<scalar_t*>(out.data_ptr()));
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, q.scalar_type(), "sparse_gqa_prefill", [&] {
      SparseGqaPrefillCpu<scalar_t>(
          reinterpret_cast<const scalar_t*>(q.data_ptr()),
          reinterpret_cast<const scalar_t*>(k.data_ptr()),
          reinterpret_cast<const scalar_t*>(v.data_ptr()), indices.data_ptr(), idx_i64,
          cu_seqlens.data_ptr(), cu_i64, total_q, hq, hk, dim, topk, idx_3d, batch, scale_f,
          reinterpret_cast<scalar_t*>(out.data_ptr()));
    });
  }
  return out;
}

torch::Tensor SparseGqaDecode(const torch::Tensor& q, const torch::Tensor& k_cache,
                              const torch::Tensor& v_cache, const torch::Tensor& req_to_token,
                              const torch::Tensor& row_req_indices, const torch::Tensor& indices,
                              const torch::Tensor& seq_lens, double scale, int64_t num_splits) {
  const char* op = "sparse_gqa_decode";
  int64_t hq = 0, hk = 0, dim = 0;
  CheckSparseInputs(q, k_cache, v_cache, op, hq, hk, dim);
  const auto device = q.device();
  TORCH_CHECK(req_to_token.device() == device && row_req_indices.device() == device &&
                  indices.device() == device && seq_lens.device() == device,
              "tinyops.", op, ": device mismatch");
  const auto check_int = [&](const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong, "tinyops.", op, ": ",
                name, " must be int32/int64");
    TORCH_CHECK(t.is_contiguous(), "tinyops.", op, ": ", name, " must be contiguous");
  };
  check_int(req_to_token, "req_to_token");
  check_int(row_req_indices, "row_req_indices");
  check_int(indices, "indices");
  check_int(seq_lens, "seq_lens");
  const int64_t rows = q.size(0);
  const int64_t topk = indices.size(1);
  TORCH_CHECK(req_to_token.dim() == 2, "tinyops.", op, ": req_to_token must be (max_reqs, max_tokens)");
  TORCH_CHECK(row_req_indices.dim() == 1 && row_req_indices.size(0) == rows,
              "tinyops.", op, ": row_req_indices must be (rows,)");
  TORCH_CHECK(indices.dim() == 2 && indices.size(0) == rows,
              "tinyops.", op, ": indices must be (rows, topk)");
  TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.size(0) == rows,
              "tinyops.", op, ": seq_lens must be (rows,)");
  TORCH_CHECK(num_splits >= 0, "tinyops.", op, ": num_splits must be non-negative");
  auto out = torch::empty_like(q);
  if (rows == 0) {
    return out;
  }
  if (topk == 0) {
    out.zero_();
    return out;
  }
  const float scale_f = scale > 0.0 ? static_cast<float>(scale)
                                    : static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim)));
  const int64_t slots = k_cache.size(0);
  const int64_t max_tokens = req_to_token.size(1);
  const bool r_i64 = req_to_token.scalar_type() == at::kLong;
  const bool ri_i64 = row_req_indices.scalar_type() == at::kLong;
  const bool idx_i64 = indices.scalar_type() == at::kLong;
  const bool l_i64 = seq_lens.scalar_type() == at::kLong;
  if (!q.is_cuda()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, q.scalar_type(), "sparse_gqa_decode", [&] {
      SparseGqaDecodeCpu<scalar_t>(
          reinterpret_cast<const scalar_t*>(q.data_ptr()),
          reinterpret_cast<const scalar_t*>(k_cache.data_ptr()),
          reinterpret_cast<const scalar_t*>(v_cache.data_ptr()), req_to_token.data_ptr(), r_i64,
          row_req_indices.data_ptr(), ri_i64, indices.data_ptr(), idx_i64, seq_lens.data_ptr(),
          l_i64, rows, hq, hk, dim, topk, max_tokens, slots, scale_f,
          reinterpret_cast<scalar_t*>(out.data_ptr()));
    });
    return out;
  }
  const c10::cuda::CUDAGuard guard(device);
  const int64_t block_n = 64;
  const int64_t num_tiles = (topk + block_n - 1) / block_n;
  int64_t splits = num_splits;
  if (splits <= 0) {
    const int64_t programs = std::max<int64_t>(rows * hk, 1);
    splits = (512 + programs - 1) / programs;
  }
  splits = std::max<int64_t>(1, std::min<int64_t>(splits, num_tiles));
  const int64_t tiles_per_split = (num_tiles + splits - 1) / splits;
  splits = (num_tiles + tiles_per_split - 1) / tiles_per_split;
  const int64_t split_len = tiles_per_split * block_n;
  auto opts = q.options().dtype(at::kFloat);
  auto part_out = torch::empty({rows, hq, splits, dim}, opts);
  auto part_lse = torch::empty({rows, hq, splits}, opts);
  const dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>(hk),
                  static_cast<unsigned int>(splits));
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, q.scalar_type(), "sparse_gqa_decode", [&] {
    SparseGqaDecodeSplitKernel<scalar_t><<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const scalar_t*>(q.data_ptr()),
        reinterpret_cast<const scalar_t*>(k_cache.data_ptr()),
        reinterpret_cast<const scalar_t*>(v_cache.data_ptr()), req_to_token.data_ptr(), r_i64,
        row_req_indices.data_ptr(), ri_i64, indices.data_ptr(), idx_i64, seq_lens.data_ptr(),
        l_i64, hq, hk, dim, topk, max_tokens, slots, scale_f, split_len,
        part_out.data_ptr<float>(), part_lse.data_ptr<float>());
  });
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  const dim3 combine_grid(static_cast<unsigned int>(rows), static_cast<unsigned int>(hq));
  const int threads = static_cast<int>(std::min<int64_t>(dim, 256));
  auto out_f32 = torch::empty({rows, hq, dim}, opts);
  SparseGqaDecodeCombineKernel<<<combine_grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      part_out.data_ptr<float>(), part_lse.data_ptr<float>(), out_f32.data_ptr<float>(), rows, hq,
      dim, splits);
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  out.copy_(out_f32.to(q.scalar_type()));
  return out;
}

}  // namespace tinyops
