/*!
 * \file tinyops/ops/sinusoidal_time_embed.cu
 * \brief Sinusoidal timestep embedding for flow matching (pi0.5):
 *   fraction[k] = k / (dim/2 - 1)   (0 when dim/2 == 1)
 *   period[k]   = min_period * (max_period / min_period) ** fraction[k]
 *   scaling[k]  = 2 * pi / period[k]
 *   out[b, k]          = sin(scaling[k] * time[b])
 *   out[b, dim/2 + k]  = cos(scaling[k] * time[b])
 * computed in fp32 and cast to time.dtype.
 */
#include <cmath>
#include <cstdint>

#include <ATen/Dispatch.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

constexpr float kTwoPi = 6.28318530717958647692f;

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t>
void SinusoidalTimeEmbedCpu(const scalar_t* time, scalar_t* out, int64_t batch, int64_t dim,
                            float min_period, float max_period) {
  const int64_t half = dim / 2;
  const float ratio = max_period / min_period;
  for (int64_t b = 0; b < batch; ++b) {
    const float t = static_cast<float>(time[b]);
    for (int64_t k = 0; k < half; ++k) {
      const float fraction =
          half > 1 ? static_cast<float>(k) / static_cast<float>(half - 1) : 0.0f;
      const float period = min_period * std::pow(ratio, fraction);
      const float scaling = (1.0f / period) * kTwoPi;
      const float angle = scaling * t;
      out[b * dim + k] = static_cast<scalar_t>(std::sin(angle));
      out[b * dim + half + k] = static_cast<scalar_t>(std::cos(angle));
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void SinusoidalTimeEmbedKernel(const scalar_t* __restrict__ time,
                                          scalar_t* __restrict__ out, int64_t batch, int64_t dim,
                                          float min_period, float max_period) {
  const int64_t half = dim / 2;
  const int64_t total = batch * dim;
  const float ratio = max_period / min_period;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx; i < total; i += stride) {
    const int64_t b = i / dim;
    const int64_t col = i % dim;
    const bool is_sin = col < half;
    const int64_t k = is_sin ? col : col - half;
    const float fraction =
        half > 1 ? static_cast<float>(k) / static_cast<float>(half - 1) : 0.0f;
    const float period = min_period * powf(ratio, fraction);
    const float scaling = (1.0f / period) * kTwoPi;
    const float angle = scaling * static_cast<float>(time[b]);
    out[i] = static_cast<scalar_t>(is_sin ? sinf(angle) : cosf(angle));
  }
}

}  // namespace

torch::Tensor SinusoidalTimeEmbed(const torch::Tensor& time, int64_t dimension, double min_period,
                                  double max_period) {
  TORCH_CHECK(time.is_cpu() || time.is_cuda(),
              "tinyops.sinusoidal_time_embed: expected a CPU or CUDA tensor, got device ",
              time.device());
  TORCH_CHECK(time.scalar_type() == at::kFloat || time.scalar_type() == at::kHalf ||
                  time.scalar_type() == at::kBFloat16,
              "tinyops.sinusoidal_time_embed: unsupported dtype ", time.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(time.is_contiguous(), "tinyops.sinusoidal_time_embed: time must be contiguous");
  TORCH_CHECK(time.dim() == 1, "tinyops.sinusoidal_time_embed: time must be 1-D (B,), got ",
              time.sizes());
  TORCH_CHECK(dimension > 0 && dimension % 2 == 0,
              "tinyops.sinusoidal_time_embed: dimension must be a positive even integer, got ",
              dimension);
  TORCH_CHECK(std::isfinite(min_period) && min_period > 0,
              "tinyops.sinusoidal_time_embed: min_period must be > 0, got ", min_period);
  TORCH_CHECK(std::isfinite(max_period) && max_period > 0,
              "tinyops.sinusoidal_time_embed: max_period must be > 0, got ", max_period);

  const int64_t batch = time.size(0);
  torch::Tensor out = torch::empty({batch, dimension}, time.options());
  if (batch == 0) {
    return out;
  }
  const float min_p = static_cast<float>(min_period);
  const float max_p = static_cast<float>(max_period);

  if (time.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(time.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, time.scalar_type(),
                                    "sinusoidal_time_embed_cuda", [&] {
                                      SinusoidalTimeEmbedKernel<scalar_t>
                                          <<<NumBlocks(batch * dimension), kThreadsPerBlock, 0,
                                             stream>>>(time.data_ptr<scalar_t>(),
                                                       out.data_ptr<scalar_t>(), batch, dimension,
                                                       min_p, max_p);
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return out;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, time.scalar_type(),
                                  "sinusoidal_time_embed_cpu", [&] {
                                    SinusoidalTimeEmbedCpu<scalar_t>(
                                        time.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), batch,
                                        dimension, min_p, max_p);
                                  });
  return out;
}

}  // namespace tinyops
