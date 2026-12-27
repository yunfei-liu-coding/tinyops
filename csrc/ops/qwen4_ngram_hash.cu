/*!
 * \file tinyops/ops/qwen4_ngram_hash.cu
 * \brief Qwen4 PLE n-gram hash: maps a 3-token context window to 16 int64
 * embedding ids (one per n-gram head).
 *
 * For each token context (t0, t1, t2) (oldest -> newest):
 *   p1 = (t1 == eos) ? eos : t1
 *   p2 = (t0 == eos || t1 == eos) ? eos : t0
 *   mixed2 = (t2 * m0) ^ (p1 * m1)            # 2-gram, heads 0..7
 *   mixed3 = mixed2 ^ (p2 * m2)               # 3-gram, heads 8..15
 *   id[h]  = floor_mod(mixed, vocab_sizes[h]) + offsets[h]
 * where the products/xor wrap modulo 2^64 (int64 two's complement) and
 * floor_mod is PyTorch's ``torch.remainder`` (non-negative for vocab_size > 0).
 * Matches sglang's ``fused_qwen4_ngram_hash`` (fixed 3-token window, 8 heads
 * per n-gram, 16 heads total).
 */
#include <cstdint>

#include <ATen/ATen.h>
#include <cuda_runtime.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

constexpr int64_t kQwen4NgramSize = 3;
constexpr int64_t kQwen4HeadsPerNgram = 8;
constexpr int64_t kQwen4NgramHeads = 16;

inline int64_t FloorModHost(int64_t x, int64_t m) {
  int64_t r = x % m;
  if (r < 0) {
    r += m;
  }
  return r;
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
void Qwen4NgramHashCpu(const int64_t* contexts, const int64_t* multipliers,
                       const int64_t* vocab_sizes, const int64_t* offsets, int64_t* out,
                       int64_t tokens, int64_t eos_token_id) {
  const int64_t m0 = multipliers[0];
  const int64_t m1 = multipliers[1];
  const int64_t m2 = multipliers[2];
  for (int64_t n = 0; n < tokens; ++n) {
    const int64_t t0 = contexts[n * kQwen4NgramSize + 0];
    const int64_t t1 = contexts[n * kQwen4NgramSize + 1];
    const int64_t t2 = contexts[n * kQwen4NgramSize + 2];
    const int64_t p1 = (t1 == eos_token_id) ? eos_token_id : t1;
    const int64_t p2 = (t0 == eos_token_id || t1 == eos_token_id) ? eos_token_id : t0;
    const uint64_t mixed2 = static_cast<uint64_t>(t2) * static_cast<uint64_t>(m0) ^
                            static_cast<uint64_t>(p1) * static_cast<uint64_t>(m1);
    const uint64_t mixed3 = mixed2 ^ (static_cast<uint64_t>(p2) * static_cast<uint64_t>(m2));
    int64_t* o = out + n * kQwen4NgramHeads;
    for (int64_t h = 0; h < kQwen4NgramHeads; ++h) {
      const uint64_t mixed = h < kQwen4HeadsPerNgram ? mixed2 : mixed3;
      o[h] = FloorModHost(static_cast<int64_t>(mixed), vocab_sizes[h]) + offsets[h];
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA: one thread per output id, 16 consecutive threads cover one token's
// 16 heads (coalesced int64 stores; the 3-token context load is broadcast
// across the 16 lanes from L1). Multipliers / per-head vocab sizes and
// offsets are cached in shared memory once per block. A grid-stride loop keeps
// the grid bounded for very large token counts.
// ---------------------------------------------------------------------------
__global__ void Qwen4NgramHashKernel(const int64_t* __restrict__ contexts,
                                     const int64_t* __restrict__ multipliers,
                                     const int64_t* __restrict__ vocab_sizes,
                                     const int64_t* __restrict__ offsets, int64_t* __restrict__ out,
                                     int64_t total, int64_t eos_token_id) {
  __shared__ int64_t s_mult[kQwen4NgramSize];
  __shared__ int64_t s_vocab[kQwen4NgramHeads];
  __shared__ int64_t s_offset[kQwen4NgramHeads];
  if (threadIdx.x < kQwen4NgramSize) {
    s_mult[threadIdx.x] = multipliers[threadIdx.x];
  }
  if (threadIdx.x < kQwen4NgramHeads) {
    s_vocab[threadIdx.x] = vocab_sizes[threadIdx.x];
    s_offset[threadIdx.x] = offsets[threadIdx.x];
  }
  __syncthreads();

  const int64_t m0 = s_mult[0];
  const int64_t m1 = s_mult[1];
  const int64_t m2 = s_mult[2];
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t token_idx = idx / kQwen4NgramHeads;
    const int head_idx = static_cast<int>(idx % kQwen4NgramHeads);
    const int64_t* ctx = contexts + token_idx * kQwen4NgramSize;
    const int64_t t0 = ctx[0];
    const int64_t t1 = ctx[1];
    const int64_t t2 = ctx[2];
    const int64_t p1 = (t1 == eos_token_id) ? eos_token_id : t1;
    const int64_t p2 = (t0 == eos_token_id || t1 == eos_token_id) ? eos_token_id : t0;
    const uint64_t mixed2 = static_cast<uint64_t>(t2) * static_cast<uint64_t>(m0) ^
                            static_cast<uint64_t>(p1) * static_cast<uint64_t>(m1);
    const uint64_t mixed3 = mixed2 ^ (static_cast<uint64_t>(p2) * static_cast<uint64_t>(m2));
    const uint64_t mixed = head_idx < kQwen4HeadsPerNgram ? mixed2 : mixed3;
    const int64_t vocab = s_vocab[head_idx];
    int64_t r = static_cast<int64_t>(mixed) % vocab;
    if (r < 0) {
      r += vocab;
    }
    out[idx] = r + s_offset[head_idx];
  }
}

void LaunchQwen4NgramHashCuda(const int64_t* contexts, const int64_t* multipliers,
                              const int64_t* vocab_sizes, const int64_t* offsets, int64_t* out,
                              int64_t tokens, int64_t eos_token_id, cudaStream_t stream) {
  const int64_t total = tokens * kQwen4NgramHeads;
  const unsigned int blocks = NumBlocks(total);
  Qwen4NgramHashKernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      contexts, multipliers, vocab_sizes, offsets, out, total, eos_token_id);
}

}  // namespace

torch::Tensor Qwen4NgramHash(const torch::Tensor& contexts, const torch::Tensor& multipliers,
                             const torch::Tensor& vocab_sizes, const torch::Tensor& offsets,
                             int64_t eos_token_id) {
  TORCH_CHECK(contexts.is_cpu() || contexts.is_cuda(),
              "tinyops.qwen4_ngram_hash: expected a CPU or CUDA tensor, got device ",
              contexts.device());
  TORCH_CHECK(contexts.scalar_type() == at::kLong,
              "tinyops.qwen4_ngram_hash: contexts must be int64, got ", contexts.scalar_type());
  TORCH_CHECK(contexts.is_contiguous(), "tinyops.qwen4_ngram_hash: contexts must be contiguous");
  TORCH_CHECK(contexts.dim() == 2, "tinyops.qwen4_ngram_hash: contexts must be 2-D (tokens, 3)");
  TORCH_CHECK(contexts.size(1) == kQwen4NgramSize,
              "tinyops.qwen4_ngram_hash: contexts must have 3 columns, got ", contexts.size(1));

  auto check_param = [&](const torch::Tensor& t, const char* name, int64_t numel) {
    TORCH_CHECK(t.is_cpu() || t.is_cuda(), "tinyops.qwen4_ngram_hash: ", name,
                " must be a CPU or CUDA tensor");
    TORCH_CHECK(t.scalar_type() == at::kLong, "tinyops.qwen4_ngram_hash: ", name,
                " must be int64, got ", t.scalar_type());
    TORCH_CHECK(t.is_contiguous(), "tinyops.qwen4_ngram_hash: ", name, " must be contiguous");
    TORCH_CHECK(t.numel() == numel, "tinyops.qwen4_ngram_hash: ", name, " must hold ", numel,
                " values, got ", t.numel());
    TORCH_CHECK(t.device() == contexts.device(), "tinyops.qwen4_ngram_hash: ", name,
                " must be on the same device as contexts");
  };
  check_param(multipliers, "multipliers", kQwen4NgramSize);
  check_param(vocab_sizes, "vocab_sizes", kQwen4NgramHeads);
  check_param(offsets, "offsets", kQwen4NgramHeads);

  if (contexts.is_cpu()) {
    const int64_t* v = vocab_sizes.data_ptr<int64_t>();
    for (int64_t h = 0; h < kQwen4NgramHeads; ++h) {
      TORCH_CHECK(v[h] > 0, "tinyops.qwen4_ngram_hash: vocab_sizes[", h,
                  "] must be > 0, got ", v[h]);
    }
  }

  const int64_t tokens = contexts.size(0);
  torch::Tensor out = torch::empty({tokens, kQwen4NgramHeads}, contexts.options());
  if (tokens == 0) {
    return out;
  }

  if (contexts.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(contexts.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    LaunchQwen4NgramHashCuda(contexts.data_ptr<int64_t>(), multipliers.data_ptr<int64_t>(),
                             vocab_sizes.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
                             out.data_ptr<int64_t>(), tokens, eos_token_id, stream);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }

  Qwen4NgramHashCpu(contexts.data_ptr<int64_t>(), multipliers.data_ptr<int64_t>(),
                    vocab_sizes.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
                    out.data_ptr<int64_t>(), tokens, eos_token_id);
  return out;
}

}  // namespace tinyops
