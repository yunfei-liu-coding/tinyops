/*!
 * \file tinyops/ops/bilinear_pos_embed.cu
 * \brief Bilinear position-embedding gather: weighted sum of 4 corner rows.
 */
#include <cstdint>
#include <type_traits>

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

// out[n, :] = sum_{c=0..3} weights[c, n] * pos_weight[indices[c, n], :]
template <typename T>
__global__ void BilinearPosEmbedKernel(const T* __restrict__ pos_weight,
                                       const void* __restrict__ indices,
                                       const float* __restrict__ weights, T* __restrict__ out,
                                       int64_t num_tokens, int64_t hidden, bool idx_is64) {
  for (int64_t n = blockIdx.x; n < num_tokens; n += gridDim.x) {
    const int64_t i0 = LoadIndex(indices, idx_is64, n);
    const int64_t i1 = LoadIndex(indices, idx_is64, num_tokens + n);
    const int64_t i2 = LoadIndex(indices, idx_is64, 2 * num_tokens + n);
    const int64_t i3 = LoadIndex(indices, idx_is64, 3 * num_tokens + n);
    const float w0 = weights[n];
    const float w1 = weights[num_tokens + n];
    const float w2 = weights[2 * num_tokens + n];
    const float w3 = weights[3 * num_tokens + n];
    const T* p0 = pos_weight + i0 * hidden;
    const T* p1 = pos_weight + i1 * hidden;
    const T* p2 = pos_weight + i2 * hidden;
    const T* p3 = pos_weight + i3 * hidden;
    T* dst = out + n * hidden;
    for (int64_t d = threadIdx.x; d < hidden; d += blockDim.x) {
      const float v = w0 * ScalarConv<T>::ToFloat(p0[d]) + w1 * ScalarConv<T>::ToFloat(p1[d]) +
                      w2 * ScalarConv<T>::ToFloat(p2[d]) + w3 * ScalarConv<T>::ToFloat(p3[d]);
      dst[d] = ScalarConv<T>::FromFloat(v);
    }
  }
}

template <typename scalar_t>
void LaunchBilinearPosEmbedCuda(const scalar_t* pos_weight, const void* indices,
                                const float* weights, scalar_t* out, int64_t num_tokens,
                                int64_t hidden, bool idx_is64, cudaStream_t stream) {
  const int threads = hidden <= 64 ? 64 : (hidden <= 128 ? 128 : 256);
  const unsigned int blocks =
      static_cast<unsigned int>(num_tokens < 65535 ? num_tokens : 65535);
  BilinearPosEmbedKernel<scalar_t><<<blocks, threads, 0, stream>>>(
      pos_weight, indices, weights, out, num_tokens, hidden, idx_is64);
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
}

int64_t ReadIndexCpu(const torch::Tensor& t, int64_t i) {
  if (t.scalar_type() == at::kInt) {
    return t.data_ptr<int32_t>()[i];
  }
  return t.data_ptr<int64_t>()[i];
}

}  // namespace

torch::Tensor BilinearPosEmbed(const torch::Tensor& pos_weight, const torch::Tensor& indices,
                               const torch::Tensor& weights) {
  TORCH_CHECK(pos_weight.is_cpu() || pos_weight.is_cuda(),
              "tinyops.bilinear_pos_embed: expected a CPU or CUDA tensor, got device ",
              pos_weight.device());
  TORCH_CHECK(pos_weight.scalar_type() == at::kFloat || pos_weight.scalar_type() == at::kHalf ||
                  pos_weight.scalar_type() == at::kBFloat16,
              "tinyops.bilinear_pos_embed: unsupported pos_weight dtype ",
              pos_weight.scalar_type(), " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(pos_weight.dim() == 2,
              "tinyops.bilinear_pos_embed: pos_weight must be 2-D (num_pos, hidden), got ",
              pos_weight.sizes());
  TORCH_CHECK(pos_weight.is_contiguous(),
              "tinyops.bilinear_pos_embed: pos_weight must be contiguous");
  TORCH_CHECK(indices.device() == pos_weight.device(),
              "tinyops.bilinear_pos_embed: indices must be on the same device as pos_weight");
  TORCH_CHECK(indices.dim() == 2 && indices.size(0) == 4,
              "tinyops.bilinear_pos_embed: indices must be 2-D (4, N), got ", indices.sizes());
  TORCH_CHECK(indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong,
              "tinyops.bilinear_pos_embed: indices must be int32 or int64");
  TORCH_CHECK(indices.is_contiguous(),
              "tinyops.bilinear_pos_embed: indices must be contiguous");
  TORCH_CHECK(weights.device() == pos_weight.device(),
              "tinyops.bilinear_pos_embed: weights must be on the same device as pos_weight");
  TORCH_CHECK(weights.dim() == 2 && weights.size(0) == 4 && weights.size(1) == indices.size(1),
              "tinyops.bilinear_pos_embed: weights must be 2-D (4, N) matching indices, got ",
              weights.sizes());
  TORCH_CHECK(weights.scalar_type() == at::kFloat || weights.scalar_type() == at::kHalf ||
                  weights.scalar_type() == at::kBFloat16,
              "tinyops.bilinear_pos_embed: weights must be floating point, got ",
              weights.scalar_type());
  TORCH_CHECK(weights.is_contiguous(), "tinyops.bilinear_pos_embed: weights must be contiguous");

  const int64_t num_tokens = indices.size(1);
  const int64_t hidden = pos_weight.size(1);
  torch::Tensor out = torch::empty({num_tokens, hidden}, pos_weight.options());
  if (num_tokens == 0 || hidden == 0) {
    return out;
  }

  torch::Tensor w32 = weights.scalar_type() == at::kFloat ? weights
                                                          : weights.to(at::kFloat).contiguous();
  const bool idx_is64 = indices.scalar_type() == at::kLong;
  if (pos_weight.is_cuda()) {
    c10::cuda::CUDAGuard device_guard(pos_weight.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, pos_weight.scalar_type(),
                                    "bilinear_pos_embed_cuda", [&] {
                                      using raw_t = typename DeviceType<scalar_t>::Type;
                                      LaunchBilinearPosEmbedCuda<raw_t>(
                                          reinterpret_cast<const raw_t*>(
                                              pos_weight.data_ptr<scalar_t>()),
                                          indices.data_ptr(), w32.data_ptr<float>(),
                                          reinterpret_cast<raw_t*>(out.data_ptr<scalar_t>()),
                                          num_tokens, hidden, idx_is64, stream);
                                    });
    return out;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, pos_weight.scalar_type(),
                                  "bilinear_pos_embed_cpu", [&] {
                                    const scalar_t* pw = pos_weight.data_ptr<scalar_t>();
                                    const float* w = w32.data_ptr<float>();
                                    scalar_t* op = out.data_ptr<scalar_t>();
                                    for (int64_t n = 0; n < num_tokens; ++n) {
                                      const int64_t i0 = ReadIndexCpu(indices, n);
                                      const int64_t i1 = ReadIndexCpu(indices, num_tokens + n);
                                      const int64_t i2 = ReadIndexCpu(indices, 2 * num_tokens + n);
                                      const int64_t i3 = ReadIndexCpu(indices, 3 * num_tokens + n);
                                      const float w0 = w[n];
                                      const float w1 = w[num_tokens + n];
                                      const float w2 = w[2 * num_tokens + n];
                                      const float w3 = w[3 * num_tokens + n];
                                      for (int64_t d = 0; d < hidden; ++d) {
                                        const float v =
                                            w0 * static_cast<float>(pw[i0 * hidden + d]) +
                                            w1 * static_cast<float>(pw[i1 * hidden + d]) +
                                            w2 * static_cast<float>(pw[i2 * hidden + d]) +
                                            w3 * static_cast<float>(pw[i3 * hidden + d]);
                                        op[n * hidden + d] = static_cast<scalar_t>(v);
                                      }
                                    }
                                  });
  return out;
}

}  // namespace tinyops
