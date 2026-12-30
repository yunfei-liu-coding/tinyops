/*!
 * \file tinyops/ops/fused_extras.cu
 * \brief Qwen4 decode-path fused helpers:
 *   - silu_and_mul_quant_split: SwiGLU + per-token int8 quantize from a
 *     concatenated (..., 2K) gate_up tensor (no split copies).
 *   - moe_finalize_shared: assignment-order routed sum + shared-expert sigmoid
 *     gate + add in one kernel (no fp32 atomics / temp buffer / memset).
 *   - kv_cache_write_pos: paged KV scatter write from token positions
 *     (computes block/slot on device; optional seq_lens fill).
 */
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <cuda_runtime.h>

#include "tinyops/activation.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

constexpr int kExtraThreads = 256;

template <int kThreads>
__device__ __forceinline__ float BlockReduceMax(float val, float* shared) {
  static_assert(kThreads % 32 == 0 && kThreads <= 1024);
  constexpr int kWarps = kThreads / 32;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    shared[warp] = val;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kWarps) ? shared[lane] : -INFINITY;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    if (lane == 0) {
      shared[0] = v;
    }
  }
  __syncthreads();
  const float result = shared[0];
  __syncthreads();
  return result;
}

// ---------------------------------------------------------------------------
// silu_and_mul_quant_split
// ---------------------------------------------------------------------------
template <typename scalar_t, int kThreads>
__global__ void SiluAndMulQuantSplitKernel(const scalar_t* __restrict__ gate_up,
                                           int8_t* __restrict__ q, float* __restrict__ scale,
                                           int64_t rows, int64_t K) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const scalar_t* gr = gate_up + row * 2 * K;
  const scalar_t* ur = gr + K;
  float max_abs = 0.0f;
  for (int64_t c = tid; c < K; c += kThreads) {
    const float y = SiluMulQuantValueDet<scalar_t>(static_cast<float>(gr[c]),
                                                   static_cast<float>(ur[c]));
    max_abs = fmaxf(max_abs, fabsf(y));
  }
  __shared__ float smem[kThreads / 32];
  const float row_max = BlockReduceMax<kThreads>(max_abs, smem);
  const float s = row_max / 127.0f;
  if (tid == 0) {
    scale[row] = s;
  }
  int8_t* qr = q + row * K;
  if (s == 0.0f) {
    for (int64_t c = tid; c < K; c += kThreads) {
      qr[c] = 0;
    }
  } else {
    for (int64_t c = tid; c < K; c += kThreads) {
      const float y = SiluMulQuantValueDet<scalar_t>(static_cast<float>(gr[c]),
                                                     static_cast<float>(ur[c]));
      const int iv = __float2int_rn(y / s);
      qr[c] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
    }
  }
}

template <typename scalar_t>
void SiluAndMulQuantSplitCpu(const scalar_t* gate_up, int8_t* q, float* scale, int64_t rows,
                             int64_t K) {
  for (int64_t row = 0; row < rows; ++row) {
    const scalar_t* gr = gate_up + row * 2 * K;
    const scalar_t* ur = gr + K;
    float max_abs = 0.0f;
    for (int64_t c = 0; c < K; ++c) {
      const float y = SiluMulQuantValueDet<scalar_t>(static_cast<float>(gr[c]),
                                                     static_cast<float>(ur[c]));
      max_abs = std::fmax(max_abs, std::fabs(y));
    }
    const float s = max_abs / 127.0f;
    scale[row] = s;
    int8_t* qr = q + row * K;
    if (s == 0.0f) {
      for (int64_t c = 0; c < K; ++c) {
        qr[c] = 0;
      }
    } else {
      for (int64_t c = 0; c < K; ++c) {
        const float y = SiluMulQuantValueDet<scalar_t>(static_cast<float>(gr[c]),
                                                       static_cast<float>(ur[c]));
        const int iv = static_cast<int>(std::lrint(y / s));
        qr[c] = static_cast<int8_t>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// moe_finalize_shared
// ---------------------------------------------------------------------------
template <typename scalar_t, int kThreads>
__global__ void MoeFinalizeSharedKernel(const scalar_t* __restrict__ down,
                                        const float* __restrict__ weights,
                                        const scalar_t* __restrict__ shared,
                                        const scalar_t* __restrict__ x,
                                        const scalar_t* __restrict__ gate_w,
                                        scalar_t* __restrict__ out, int64_t H, int64_t topk) {
  __shared__ float red[kThreads / 32];
  const int64_t t = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t h = static_cast<int64_t>(blockIdx.y) * kThreads + tid;
  const scalar_t* xr = x + t * H;
  const scalar_t* sr = shared + t * H;
  const float* wr = weights + t * topk;
  scalar_t* orow = out + t * H;

  // Each hidden tile recomputes the small gate dot (H MACs) to keep the grid
  // parallel across hidden tiles instead of using one block per token.
  float dot = 0.0f;
  for (int64_t i = tid; i < H; i += kThreads) {
    dot += static_cast<float>(xr[i]) * static_cast<float>(gate_w[i]);
  }
  const float total = BlockReduceSum<kThreads>(dot, red);
  const float gate = 1.0f / (1.0f + expf(-total));

  if (h < H) {
    float acc = 0.0f;
    for (int64_t j = 0; j < topk; ++j) {
      acc += wr[j] * static_cast<float>(down[(t * topk + j) * H + h]);
    }
    const scalar_t routed = static_cast<scalar_t>(acc);
    const scalar_t shared_g = static_cast<scalar_t>(static_cast<float>(sr[h]) * gate);
    orow[h] = static_cast<scalar_t>(static_cast<float>(routed) + static_cast<float>(shared_g));
  }
}

template <typename scalar_t>
void MoeFinalizeSharedCpu(const scalar_t* down, const float* weights, const scalar_t* shared,
                          const scalar_t* x, const scalar_t* gate_w, scalar_t* out, int64_t T,
                          int64_t H, int64_t topk) {
  for (int64_t t = 0; t < T; ++t) {
    const scalar_t* xr = x + t * H;
    const scalar_t* sr = shared + t * H;
    const float* wr = weights + t * topk;
    scalar_t* orow = out + t * H;
    double dot = 0.0;
    for (int64_t h = 0; h < H; ++h) {
      dot += static_cast<double>(xr[h]) * static_cast<double>(gate_w[h]);
    }
    const float gate = 1.0f / (1.0f + std::exp(-static_cast<float>(dot)));
    for (int64_t h = 0; h < H; ++h) {
      float acc = 0.0f;
      for (int64_t j = 0; j < topk; ++j) {
        acc += wr[j] * static_cast<float>(down[(t * topk + j) * H + h]);
      }
      const scalar_t routed = static_cast<scalar_t>(acc);
      const scalar_t shared_g = static_cast<scalar_t>(static_cast<float>(sr[h]) * gate);
      orow[h] = static_cast<scalar_t>(static_cast<float>(routed) + static_cast<float>(shared_g));
    }
  }
}

// ---------------------------------------------------------------------------
// kv_cache_write_pos
// ---------------------------------------------------------------------------
template <typename scalar_t, typename idx_t>
__global__ void KvCacheWritePosKernel(const scalar_t* __restrict__ k,
                                      const scalar_t* __restrict__ v,
                                      scalar_t* __restrict__ k_cache,
                                      scalar_t* __restrict__ v_cache,
                                      const idx_t* __restrict__ positions,
                                      int32_t* __restrict__ seq_lens, int64_t T, int64_t num_heads,
                                      int64_t head_dim, int64_t block_size, int64_t seq_len) {
  const int64_t total = T * num_heads * head_dim;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  if (seq_lens != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
    seq_lens[0] = static_cast<int32_t>(seq_len);
  }
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t t = idx / (num_heads * head_dim);
    const int64_t rem = idx - t * (num_heads * head_dim);
    const int64_t h = rem / head_dim;
    const int64_t d = rem - h * head_dim;
    const int64_t pos = static_cast<int64_t>(positions[t]);
    const int64_t blk = pos / block_size;
    const int64_t slot = pos - blk * block_size;
    const int64_t dst = ((blk * num_heads + h) * block_size + slot) * head_dim + d;
    k_cache[dst] = k[idx];
    v_cache[dst] = v[idx];
  }
}

template <typename scalar_t, typename idx_t>
void KvCacheWritePosCpu(const scalar_t* k, const scalar_t* v, scalar_t* k_cache,
                        scalar_t* v_cache, const idx_t* positions, int32_t* seq_lens, int64_t T,
                        int64_t num_heads, int64_t head_dim, int64_t block_size, int64_t seq_len) {
  if (seq_lens != nullptr) {
    seq_lens[0] = static_cast<int32_t>(seq_len);
  }
  for (int64_t t = 0; t < T; ++t) {
    const int64_t pos = static_cast<int64_t>(positions[t]);
    const int64_t blk = pos / block_size;
    const int64_t slot = pos - blk * block_size;
    for (int64_t h = 0; h < num_heads; ++h) {
      for (int64_t d = 0; d < head_dim; ++d) {
        const int64_t dst = ((blk * num_heads + h) * block_size + slot) * head_dim + d;
        const int64_t src = (t * num_heads + h) * head_dim + d;
        k_cache[dst] = k[src];
        v_cache[dst] = v[src];
      }
    }
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> SiluAndMulQuantSplit(const torch::Tensor& gate_up,
                                                              int64_t inter) {
  TORCH_CHECK(gate_up.is_cpu() || gate_up.is_cuda(),
              "tinyops.silu_and_mul_quant_split: expected a CPU or CUDA tensor, got device ",
              gate_up.device());
  TORCH_CHECK(gate_up.scalar_type() == at::kFloat || gate_up.scalar_type() == at::kHalf ||
                  gate_up.scalar_type() == at::kBFloat16,
              "tinyops.silu_and_mul_quant_split: unsupported dtype ", gate_up.scalar_type());
  TORCH_CHECK(gate_up.is_contiguous(),
              "tinyops.silu_and_mul_quant_split: gate_up must be contiguous");
  TORCH_CHECK(gate_up.dim() >= 1,
              "tinyops.silu_and_mul_quant_split: gate_up must have at least 1 dimension");
  TORCH_CHECK(inter > 0, "tinyops.silu_and_mul_quant_split: inter must be > 0, got ", inter);
  TORCH_CHECK(gate_up.size(-1) == 2 * inter,
              "tinyops.silu_and_mul_quant_split: last dim (", gate_up.size(-1),
              ") must equal 2 * inter (", 2 * inter, ")");
  const int64_t K = inter;
  std::vector<int64_t> out_shape(gate_up.sizes().begin(), gate_up.sizes().end());
  out_shape.back() = K;
  std::vector<int64_t> scale_shape(gate_up.sizes().begin(), gate_up.sizes().end() - 1);
  int64_t rows = 1;
  for (int64_t d = 0; d + 1 < gate_up.dim(); ++d) {
    rows *= gate_up.size(d);
  }
  torch::Tensor q = torch::empty(out_shape, gate_up.options().dtype(at::kChar));
  torch::Tensor scale = torch::empty(scale_shape, gate_up.options().dtype(at::kFloat));
  if (rows == 0 || K == 0) {
    return std::make_tuple(q, scale);
  }
  if (gate_up.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(gate_up.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, gate_up.scalar_type(),
                                    "silu_and_mul_quant_split_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        const unsigned int blocks = static_cast<unsigned int>(rows);
                                        SiluAndMulQuantSplitKernel<scalar_t, kExtraThreads>
                                            <<<blocks, kExtraThreads, 0, stream>>>(
                                                gate_up.data_ptr<scalar_t>(),
                                                q.data_ptr<int8_t>(), scale.data_ptr<float>(), rows,
                                                K);
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return std::make_tuple(q, scale);
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, gate_up.scalar_type(),
                                  "silu_and_mul_quant_split_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      SiluAndMulQuantSplitCpu<scalar_t>(
                                          gate_up.data_ptr<scalar_t>(), q.data_ptr<int8_t>(),
                                          scale.data_ptr<float>(), rows, K);
                                    }
                                  });
  return std::make_tuple(q, scale);
}

torch::Tensor MoeFinalizeShared(const torch::Tensor& down, const torch::Tensor& topk_weights,
                                const torch::Tensor& shared, const torch::Tensor& x,
                                const torch::Tensor& gate_w, int64_t topk, int64_t num_tokens) {
  TORCH_CHECK(down.is_cpu() || down.is_cuda(),
              "tinyops.moe_finalize_shared: expected a CPU or CUDA tensor, got device ",
              down.device());
  TORCH_CHECK(down.scalar_type() == at::kFloat || down.scalar_type() == at::kHalf ||
                  down.scalar_type() == at::kBFloat16,
              "tinyops.moe_finalize_shared: unsupported dtype ", down.scalar_type());
  TORCH_CHECK(down.is_contiguous(), "tinyops.moe_finalize_shared: down must be contiguous");
  TORCH_CHECK(down.dim() == 2, "tinyops.moe_finalize_shared: down must be 2-D (rows, H)");
  TORCH_CHECK(topk >= 1, "tinyops.moe_finalize_shared: topk must be >= 1, got ", topk);
  TORCH_CHECK(num_tokens >= 0,
              "tinyops.moe_finalize_shared: num_tokens must be >= 0, got ", num_tokens);
  const int64_t rows = down.size(0);
  const int64_t H = down.size(1);
  TORCH_CHECK(rows == num_tokens * topk, "tinyops.moe_finalize_shared: down rows (", rows,
              ") must equal num_tokens * topk (", num_tokens * topk, ")");
  TORCH_CHECK(topk_weights.is_contiguous() && topk_weights.dim() == 2 &&
                  topk_weights.size(0) == num_tokens && topk_weights.size(1) == topk,
              "tinyops.moe_finalize_shared: topk_weights must be contiguous (num_tokens, topk)");
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat,
              "tinyops.moe_finalize_shared: topk_weights must be float32, got ",
              topk_weights.scalar_type());
  TORCH_CHECK(shared.is_contiguous() && shared.sizes().equals({num_tokens, H}),
              "tinyops.moe_finalize_shared: shared must be contiguous (num_tokens, H)");
  TORCH_CHECK(x.is_contiguous() && x.sizes().equals({num_tokens, H}),
              "tinyops.moe_finalize_shared: x must be contiguous (num_tokens, H)");
  TORCH_CHECK(gate_w.is_contiguous() && gate_w.dim() == 1 && gate_w.size(0) == H,
              "tinyops.moe_finalize_shared: gate_w must be contiguous (H,)");
  TORCH_CHECK(shared.scalar_type() == down.scalar_type() &&
                  x.scalar_type() == down.scalar_type() &&
                  gate_w.scalar_type() == down.scalar_type(),
              "tinyops.moe_finalize_shared: shared, x and gate_w must match down dtype");
  TORCH_CHECK(shared.device() == down.device() && x.device() == down.device() &&
                  gate_w.device() == down.device() && topk_weights.device() == down.device(),
              "tinyops.moe_finalize_shared: all tensors must be on the same device");
  torch::Tensor out = torch::empty({num_tokens, H}, down.options());
  if (num_tokens == 0 || H == 0) {
    return out;
  }
  if (down.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(down.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, down.scalar_type(),
                                    "moe_finalize_shared_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        const dim3 grid(
                                            static_cast<unsigned int>(num_tokens),
                                            static_cast<unsigned int>(
                                                CeilDiv(H, kExtraThreads)));
                                        MoeFinalizeSharedKernel<scalar_t, kExtraThreads>
                                            <<<grid, kExtraThreads, 0, stream>>>(
                                                down.data_ptr<scalar_t>(),
                                                topk_weights.data_ptr<float>(),
                                                shared.data_ptr<scalar_t>(),
                                                x.data_ptr<scalar_t>(), gate_w.data_ptr<scalar_t>(),
                                                out.data_ptr<scalar_t>(), H, topk);
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, down.scalar_type(),
                                  "moe_finalize_shared_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      MoeFinalizeSharedCpu<scalar_t>(
                                          down.data_ptr<scalar_t>(),
                                          topk_weights.data_ptr<float>(),
                                          shared.data_ptr<scalar_t>(), x.data_ptr<scalar_t>(),
                                          gate_w.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
                                          num_tokens, H, topk);
                                    }
                                  });
  return out;
}

void KvCacheWritePos(const torch::Tensor& k, const torch::Tensor& v,
                     const torch::Tensor& k_cache, const torch::Tensor& v_cache,
                     const torch::Tensor& positions, int64_t block_size,
                     const std::optional<torch::Tensor>& seq_lens, int64_t seq_len) {
  TORCH_CHECK(k.is_cpu() || k.is_cuda(),
              "tinyops.kv_cache_write_pos: expected a CPU or CUDA tensor, got device ",
              k.device());
  TORCH_CHECK(k.scalar_type() == at::kFloat || k.scalar_type() == at::kHalf ||
                  k.scalar_type() == at::kBFloat16,
              "tinyops.kv_cache_write_pos: unsupported dtype ", k.scalar_type());
  TORCH_CHECK(k.is_contiguous() && v.is_contiguous(),
              "tinyops.kv_cache_write_pos: k and v must be contiguous");
  TORCH_CHECK(k.dim() == 3 && v.sizes().equals(k.sizes()),
              "tinyops.kv_cache_write_pos: k and v must be 3-D (T, Hk, D) with the same shape");
  TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous() &&
                  k_cache.dim() == 4 && v_cache.sizes().equals(k_cache.sizes()),
              "tinyops.kv_cache_write_pos: caches must be contiguous 4-D (B, Hk, bs, D)");
  const int64_t T = k.size(0);
  const int64_t num_heads = k.size(1);
  const int64_t head_dim = k.size(2);
  TORCH_CHECK(k_cache.size(1) == num_heads && k_cache.size(2) == block_size &&
                  k_cache.size(3) == head_dim,
              "tinyops.kv_cache_write_pos: cache shape ", k_cache.sizes(),
              " does not match k ", k.sizes(), " block_size ", block_size);
  TORCH_CHECK(v_cache.scalar_type() == k_cache.scalar_type() &&
                  k_cache.scalar_type() == k.scalar_type() &&
                  v.scalar_type() == k.scalar_type(),
              "tinyops.kv_cache_write_pos: k, v and caches must share dtype");
  TORCH_CHECK(k_cache.device() == k.device() && v_cache.device() == k.device() &&
                  v.device() == k.device() && positions.device() == k.device(),
              "tinyops.kv_cache_write_pos: all tensors must be on the same device");
  TORCH_CHECK(positions.is_contiguous() && positions.dim() == 1 && positions.size(0) == T,
              "tinyops.kv_cache_write_pos: positions must be contiguous (T,)");
  TORCH_CHECK(positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong,
              "tinyops.kv_cache_write_pos: positions must be int32 or int64");
  int32_t* seq_ptr = nullptr;
  if (seq_lens.has_value()) {
    TORCH_CHECK(seq_lens->is_cuda() == k.is_cuda() && seq_lens->device() == k.device(),
                "tinyops.kv_cache_write_pos: seq_lens must be on the same device");
    TORCH_CHECK(seq_lens->is_contiguous() && seq_lens->scalar_type() == at::kInt &&
                    seq_lens->numel() >= 1,
                "tinyops.kv_cache_write_pos: seq_lens must be contiguous int32");
    seq_ptr = seq_lens->data_ptr<int32_t>();
  }
  if (T == 0 || num_heads == 0 || head_dim == 0) {
    return;
  }
  if (k.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(k.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t total = T * num_heads * head_dim;
    const unsigned int blocks = static_cast<unsigned int>(CeilDiv(total, kExtraThreads));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, k.scalar_type(),
                                    "kv_cache_write_pos_cuda", [&] {
                                      if constexpr (!std::is_same_v<scalar_t, double>) {
                                        if (positions.scalar_type() == at::kInt) {
                                          KvCacheWritePosKernel<scalar_t, int32_t>
                                              <<<blocks, kExtraThreads, 0, stream>>>(
                                                  k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(),
                                                  k_cache.data_ptr<scalar_t>(),
                                                  v_cache.data_ptr<scalar_t>(),
                                                  positions.data_ptr<int32_t>(), seq_ptr, T,
                                                  num_heads, head_dim, block_size, seq_len);
                                        } else {
                                          KvCacheWritePosKernel<scalar_t, int64_t>
                                              <<<blocks, kExtraThreads, 0, stream>>>(
                                                  k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(),
                                                  k_cache.data_ptr<scalar_t>(),
                                                  v_cache.data_ptr<scalar_t>(),
                                                  positions.data_ptr<int64_t>(), seq_ptr, T,
                                                  num_heads, head_dim, block_size, seq_len);
                                        }
                                      }
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return;
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, k.scalar_type(),
                                  "kv_cache_write_pos_cpu", [&] {
                                    if constexpr (!std::is_same_v<scalar_t, double>) {
                                      if (positions.scalar_type() == at::kInt) {
                                        KvCacheWritePosCpu<scalar_t, int32_t>(
                                            k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(),
                                            k_cache.data_ptr<scalar_t>(),
                                            v_cache.data_ptr<scalar_t>(),
                                            positions.data_ptr<int32_t>(), seq_ptr, T, num_heads,
                                            head_dim, block_size, seq_len);
                                      } else {
                                        KvCacheWritePosCpu<scalar_t, int64_t>(
                                            k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(),
                                            k_cache.data_ptr<scalar_t>(),
                                            v_cache.data_ptr<scalar_t>(),
                                            positions.data_ptr<int64_t>(), seq_ptr, T, num_heads,
                                            head_dim, block_size, seq_len);
                                      }
                                    }
                                  });
}

// ---------------------------------------------------------------------------
// batch_copy
// ---------------------------------------------------------------------------
constexpr int kBatchCopyMax = 256;
constexpr int kBatchCopyThreads = 256;
constexpr int kBatchCopyUnroll = 4;
constexpr int64_t kBatchCopyChunk =
    static_cast<int64_t>(kBatchCopyThreads) * kBatchCopyUnroll * 16;

struct BatchCopyEntry {
  const char* src;
  char* dst;
  int64_t bytes;
};

struct BatchCopyDesc {
  BatchCopyEntry entries[kBatchCopyMax];
  int64_t block_prefix[kBatchCopyMax + 1];
  int count;
};

__global__ void BatchCopyKernel(const __grid_constant__ BatchCopyDesc desc) {
  int lo = 0;
  int hi = desc.count - 1;
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (desc.block_prefix[mid] <= b) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const BatchCopyEntry& e = desc.entries[lo];
  const int64_t local = b - desc.block_prefix[lo];
  const int64_t start = local * kBatchCopyChunk;
  const int64_t end = start + kBatchCopyChunk < e.bytes ? start + kBatchCopyChunk : e.bytes;
  const bool vec = ((reinterpret_cast<uintptr_t>(e.src) & 15u) == 0) &&
                   ((reinterpret_cast<uintptr_t>(e.dst) & 15u) == 0) && ((e.bytes & 15) == 0);
  if (vec) {
    const uint4* src = reinterpret_cast<const uint4*>(e.src);
    uint4* dst = reinterpret_cast<uint4*>(e.dst);
    const int64_t v0 = start >> 4;
    const int64_t v1 = end >> 4;
    for (int64_t i = v0 + static_cast<int64_t>(threadIdx.x); i < v1;
         i += kBatchCopyThreads) {
      dst[i] = src[i];
    }
  } else {
    for (int64_t off = start + static_cast<int64_t>(threadIdx.x); off < end;
         off += kBatchCopyThreads) {
      e.dst[off] = e.src[off];
    }
  }
}

void BatchCopy(const std::vector<torch::Tensor>& dst, const std::vector<torch::Tensor>& src) {
  TORCH_CHECK(dst.size() == src.size(),
              "tinyops.batch_copy: dst and src must have the same length (", dst.size(), " vs ",
              src.size(), ")");
  const size_t n = dst.size();
  if (n == 0) {
    return;
  }
  TORCH_CHECK(n <= static_cast<size_t>(kBatchCopyMax),
              "tinyops.batch_copy: at most ", kBatchCopyMax, " tensors per call, got ", n);
  const torch::Tensor& d0 = dst[0];
  TORCH_CHECK(d0.is_cpu() || d0.is_cuda(),
              "tinyops.batch_copy: expected a CPU or CUDA tensor, got device ", d0.device());
  TORCH_CHECK(d0.scalar_type() == at::kFloat || d0.scalar_type() == at::kHalf ||
                  d0.scalar_type() == at::kBFloat16 || d0.scalar_type() == at::kByte ||
                  d0.scalar_type() == at::kChar || d0.scalar_type() == at::kInt ||
                  d0.scalar_type() == at::kLong,
              "tinyops.batch_copy: unsupported dtype ", d0.scalar_type());
  BatchCopyDesc desc;
  desc.count = static_cast<int>(n);
  desc.block_prefix[0] = 0;
  int64_t total_bytes = 0;
  for (size_t i = 0; i < n; ++i) {
    const torch::Tensor& d = dst[i];
    const torch::Tensor& s = src[i];
    TORCH_CHECK(d.is_contiguous() && s.is_contiguous(),
                "tinyops.batch_copy: tensors must be contiguous");
    TORCH_CHECK(d.sizes().equals(s.sizes()),
                "tinyops.batch_copy: shape mismatch at index ", i, ": ", d.sizes(), " vs ",
                s.sizes());
    TORCH_CHECK(d.scalar_type() == d0.scalar_type() && s.scalar_type() == d0.scalar_type(),
                "tinyops.batch_copy: dtype mismatch at index ", i);
    TORCH_CHECK(d.device() == d0.device() && s.device() == d0.device(),
                "tinyops.batch_copy: device mismatch at index ", i);
    const int64_t bytes = d.numel() * static_cast<int64_t>(d.element_size());
    desc.entries[i].src = static_cast<const char*>(s.data_ptr());
    desc.entries[i].dst = static_cast<char*>(d.data_ptr());
    desc.entries[i].bytes = bytes;
    const int64_t blocks = CeilDiv(bytes, kBatchCopyChunk);
    desc.block_prefix[i + 1] = desc.block_prefix[i] + blocks;
    total_bytes += bytes;
  }
  if (total_bytes == 0) {
    return;
  }
  if (d0.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(d0.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const unsigned int blocks = static_cast<unsigned int>(desc.block_prefix[desc.count]);
    BatchCopyKernel<<<blocks, kBatchCopyThreads, 0, stream>>>(desc);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return;
  }
  for (size_t i = 0; i < n; ++i) {
    if (desc.entries[i].bytes > 0) {
      std::memcpy(desc.entries[i].dst, desc.entries[i].src,
                  static_cast<size_t>(desc.entries[i].bytes));
    }
  }
}

}  // namespace tinyops
