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
  float sm_scale;
};

// One CTA per (split, query head, batch). Each warp independently streams a
// subset of the KV tokens assigned to the split (online softmax), then warp 0
// merges the warp states; multiple splits write fp32 partials for the reduce
// kernel. All ranges are derived from the device seq_lens, so the same grid
// replays under CUDA Graph with varying lengths.
template <typename T, int kD, int kWarps>
__global__ void __launch_bounds__(32 * kWarps) AttentionDecodeKernel(
    const T* __restrict__ q, const T* __restrict__ k_cache, const T* __restrict__ v_cache,
    const void* __restrict__ block_table, const void* __restrict__ seq_lens,
    T* __restrict__ out, float* __restrict__ partial_o, float* __restrict__ partial_m,
    float* __restrict__ partial_l, const AttentionDecodeParams p) {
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
#pragma unroll
  for (int i = 0; i < kDPerLane; ++i) {
    qv[i] = ScalarConv<T>::ToFloat(q_row[i * 32 + lane]) * p.sm_scale;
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
    const int64_t lb = j / p.block_size;
    if (lb != cur_logical) {
      cur_logical = lb;
      phys = LoadIndex(block_table, p.bt_is64, bt_base + lb);
    }
    const int off = static_cast<int>(j - lb * p.block_size);
    const int64_t kv_off = ((phys * p.Hk + hkv) * p.block_size + off) * kD;
    const T* k_row = k_cache + kv_off;
    const T* v_row = v_cache + kv_off;
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < kDPerLane; ++i) {
      dot += qv[i] * ScalarConv<T>::ToFloat(k_row[i * 32 + lane]);
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, s);
    }
    const float m_new = fmaxf(m, dot);
    const float alpha = (m > -INFINITY) ? __expf(m - m_new) : 0.f;
    const float pval = __expf(dot - m_new);
    l = l * alpha + pval;
#pragma unroll
    for (int i = 0; i < kDPerLane; ++i) {
      o[i] = o[i] * alpha + pval * ScalarConv<T>::ToFloat(v_row[i * 32 + lane]);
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
    sO[warp * kD + i * 32 + lane] = o[i];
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
    const int64_t key = (static_cast<int64_t>(split) * p.B + b) * p.Hq + hq;
    if (tid == 0 && p.num_splits > 1) {
      partial_m[key] = M;
      partial_l[key] = L;
    }
    const int64_t out_base = (static_cast<int64_t>(b) * p.Hq + hq) * kD;
#pragma unroll
    for (int i = 0; i < kDPerLane; ++i) {
      const int d = i * 32 + lane;
      float acc = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        acc += sO[w * kD + d] * scale_w[w];
      }
      if (p.num_splits == 1) {
        out[out_base + d] = ScalarConv<T>::FromFloat(L > 0.f ? acc / L : 0.f);
      } else {
        partial_o[key * kD + d] = acc;
      }
    }
  }
}

template <typename T, int kD>
__global__ void AttentionDecodeReduceKernel(const float* __restrict__ partial_o,
                                            const float* __restrict__ partial_m,
                                            const float* __restrict__ partial_l,
                                            T* __restrict__ out, int num_splits, int B, int Hq) {
  const int hq = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int64_t key = static_cast<int64_t>(b) * Hq + hq;
  const int64_t stride = static_cast<int64_t>(B) * Hq;
  float M = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    M = fmaxf(M, partial_m[s * stride + key]);
  }
  float L = 0.f;
  for (int s = 0; s < num_splits; ++s) {
    const float ms = partial_m[s * stride + key];
    const float w = (ms > -INFINITY && M > -INFINITY) ? __expf(ms - M) : 0.f;
    L += partial_l[s * stride + key] * w;
  }
  const int64_t out_base = key * kD;
  for (int d = static_cast<int>(threadIdx.x); d < kD; d += static_cast<int>(blockDim.x)) {
    float acc = 0.f;
    for (int s = 0; s < num_splits; ++s) {
      const float ms = partial_m[s * stride + key];
      const float w = (ms > -INFINITY && M > -INFINITY) ? __expf(ms - M) : 0.f;
      acc += partial_o[(s * stride + key) * kD + d] * w;
    }
    out[out_base + d] = ScalarConv<T>::FromFloat(L > 0.f ? acc / L : 0.f);
  }
}

template <typename T, int kD>
void LaunchAttentionDecodeForD(const T* q, const T* k_cache, const T* v_cache,
                               const void* block_table, const void* seq_lens, T* out,
                               float* partial_o, float* partial_m, float* partial_l,
                               const AttentionDecodeParams& p, cudaStream_t stream) {
  constexpr int kWarps = 4;
  const dim3 grid(static_cast<unsigned int>(p.num_splits), static_cast<unsigned int>(p.Hq),
                  static_cast<unsigned int>(p.B));
  const dim3 block(32 * kWarps);
  AttentionDecodeKernel<T, kD, kWarps><<<grid, block, 0, stream>>>(
      q, k_cache, v_cache, block_table, seq_lens, out, partial_o, partial_m, partial_l, p);
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  if (p.num_splits > 1) {
    const dim3 rgrid(static_cast<unsigned int>(p.Hq), static_cast<unsigned int>(p.B));
    AttentionDecodeReduceKernel<T, kD><<<rgrid, 128, 0, stream>>>(
        partial_o, partial_m, partial_l, out, p.num_splits, p.B, p.Hq);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  }
}

template <typename T>
void LaunchAttentionDecodeCuda(const T* q, const T* k_cache, const T* v_cache,
                               const void* block_table, const void* seq_lens, T* out,
                               float* partial_o, float* partial_m, float* partial_l,
                               const AttentionDecodeParams& p, int64_t head_dim,
                               cudaStream_t stream) {
  switch (head_dim) {
    case 32:
      LaunchAttentionDecodeForD<T, 32>(q, k_cache, v_cache, block_table, seq_lens, out, partial_o,
                                       partial_m, partial_l, p, stream);
      break;
    case 64:
      LaunchAttentionDecodeForD<T, 64>(q, k_cache, v_cache, block_table, seq_lens, out, partial_o,
                                       partial_m, partial_l, p, stream);
      break;
    case 128:
      LaunchAttentionDecodeForD<T, 128>(q, k_cache, v_cache, block_table, seq_lens, out,
                                        partial_o, partial_m, partial_l, p, stream);
      break;
    case 256:
      LaunchAttentionDecodeForD<T, 256>(q, k_cache, v_cache, block_table, seq_lens, out,
                                        partial_o, partial_m, partial_l, p, stream);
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
                        const torch::Tensor& v_cache, const torch::Tensor& block_table,
                        const torch::Tensor& seq_lens, torch::Tensor& out, float sm_scale) {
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
    for (int64_t hq = 0; hq < Hq; ++hq) {
      const int64_t hkv = hq / group;
      const scalar_t* qrow = qp + (b * Hq + hq) * D;
      scores.assign(static_cast<size_t>(seq_len), 0.f);
      float mx = -INFINITY;
      for (int64_t j = 0; j < seq_len; ++j) {
        const int64_t lb = j / block_size;
        const int64_t phys = ReadIndexCpu(block_table, b * max_blocks + lb);
        const int64_t off = j % block_size;
        const scalar_t* krow = kp + ((phys * Hk + hkv) * block_size + off) * D;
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
      std::fill(acc.begin(), acc.end(), 0.f);
      if (sum > 0.f) {
        for (int64_t j = 0; j < seq_len; ++j) {
          const int64_t lb = j / block_size;
          const int64_t phys = ReadIndexCpu(block_table, b * max_blocks + lb);
          const int64_t off = j % block_size;
          const scalar_t* vrow = vp + ((phys * Hk + hkv) * block_size + off) * D;
          const float w = scores[static_cast<size_t>(j)] / sum;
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
                              const torch::Tensor& seq_lens, double sm_scale) {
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

  torch::Tensor out = torch::empty_like(q);
  if (out.numel() == 0) {
    return out;
  }

  const int64_t max_blocks = block_table.size(1);
  const int64_t group = Hq / Hk;
  if (q.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "attention_decode_cpu", [&] {
      AttentionDecodeCpu<scalar_t>(q, k_cache, v_cache, block_table, seq_lens, out,
                                   static_cast<float>(sm_scale));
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
  params.sm_scale = static_cast<float>(sm_scale);

  torch::Tensor partial_o;
  torch::Tensor partial_m;
  torch::Tensor partial_l;
  float* po = nullptr;
  float* pm = nullptr;
  float* pl = nullptr;
  if (num_splits > 1) {
    const auto f32_opts = q.options().dtype(at::kFloat);
    partial_o = torch::empty({num_splits, B, Hq, head_dim}, f32_opts);
    partial_m = torch::empty({num_splits, B, Hq}, f32_opts);
    partial_l = torch::empty({num_splits, B, Hq}, f32_opts);
    po = partial_o.data_ptr<float>();
    pm = partial_m.data_ptr<float>();
    pl = partial_l.data_ptr<float>();
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "attention_decode_cuda", [&] {
    using raw_t = typename DeviceType<scalar_t>::Type;
    LaunchAttentionDecodeCuda<raw_t>(
        reinterpret_cast<const raw_t*>(q.data_ptr<scalar_t>()),
        reinterpret_cast<const raw_t*>(k_cache.data_ptr<scalar_t>()),
        reinterpret_cast<const raw_t*>(v_cache.data_ptr<scalar_t>()), block_table.data_ptr(),
        seq_lens.data_ptr(), reinterpret_cast<raw_t*>(out.data_ptr<scalar_t>()), po, pm, pl,
        params, head_dim, stream);
  });
  return out;
}

}  // namespace tinyops
