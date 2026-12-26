/*!
 * \file tinyops/ops/vision_rope_cos_sin.cu
 * \brief Axial 2-D vision RoPE cos/sin generation (Qwen3-VL vision tower).
 */
#include <cmath>
#include <cstdint>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

__device__ __forceinline__ int64_t LoadIndex(const void* p, bool is64, int64_t i) {
  if (is64) {
    return static_cast<const int64_t*>(p)[i];
  }
  return static_cast<const int32_t*>(p)[i];
}

// One thread per (row, slot) of the first half (slots = 2 * half_axis):
// slots [0, half_axis) use the row (height) position, slots
// [half_axis, 2 * half_axis) use the col (width) position. The result is
// duplicated (rotate-half layout) into the second half.
__global__ void VisionRopeCosSinKernel(const void* __restrict__ pos_ids,
                                       const float* __restrict__ inv_freq,
                                       float* __restrict__ cos_out,
                                       float* __restrict__ sin_out, int64_t num_rows,
                                       int64_t half_axis, float scaling, bool idx_is64) {
  const int64_t half_total = 2 * half_axis;
  const int64_t total = num_rows * half_total;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t row = idx / half_total;
    const int64_t slot = idx - row * half_total;
    const int64_t axis = slot >= half_axis ? 1 : 0;
    const int64_t j = slot - axis * half_axis;
    const int64_t pos = LoadIndex(pos_ids, idx_is64, row * 2 + axis);
    const float theta = static_cast<float>(pos) * inv_freq[j];
    const float c = cosf(theta) * scaling;
    const float s = sinf(theta) * scaling;
    const int64_t out_row = row * (2 * half_total);
    cos_out[out_row + slot] = c;
    cos_out[out_row + half_total + slot] = c;
    sin_out[out_row + slot] = s;
    sin_out[out_row + half_total + slot] = s;
  }
}

int64_t ReadIndexCpu(const torch::Tensor& t, int64_t i) {
  if (t.scalar_type() == at::kInt) {
    return t.data_ptr<int32_t>()[i];
  }
  return t.data_ptr<int64_t>()[i];
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> VisionRopeCosSin(const torch::Tensor& position_ids,
                                                          const torch::Tensor& inv_freq,
                                                          double attention_scaling) {
  TORCH_CHECK(position_ids.is_cpu() || position_ids.is_cuda(),
              "tinyops.vision_rope_cos_sin: expected a CPU or CUDA tensor, got device ",
              position_ids.device());
  TORCH_CHECK(position_ids.scalar_type() == at::kInt || position_ids.scalar_type() == at::kLong,
              "tinyops.vision_rope_cos_sin: position_ids must be int32 or int64, got ",
              position_ids.scalar_type());
  TORCH_CHECK(position_ids.dim() == 2 && position_ids.size(1) == 2,
              "tinyops.vision_rope_cos_sin: position_ids must be (N, 2) (row, col), got ",
              position_ids.sizes());
  TORCH_CHECK(position_ids.is_contiguous(),
              "tinyops.vision_rope_cos_sin: position_ids must be contiguous");
  TORCH_CHECK(inv_freq.device() == position_ids.device(),
              "tinyops.vision_rope_cos_sin: inv_freq must be on the same device as position_ids");
  TORCH_CHECK(inv_freq.dim() == 1 && inv_freq.numel() > 0,
              "tinyops.vision_rope_cos_sin: inv_freq must be a non-empty 1-D tensor, got ",
              inv_freq.sizes());
  TORCH_CHECK(inv_freq.scalar_type() == at::kFloat || inv_freq.scalar_type() == at::kHalf ||
                  inv_freq.scalar_type() == at::kBFloat16,
              "tinyops.vision_rope_cos_sin: inv_freq must be floating point, got ",
              inv_freq.scalar_type());
  TORCH_CHECK(inv_freq.is_contiguous(),
              "tinyops.vision_rope_cos_sin: inv_freq must be contiguous");
  TORCH_CHECK(std::isfinite(attention_scaling),
              "tinyops.vision_rope_cos_sin: attention_scaling must be finite");

  const int64_t num_rows = position_ids.size(0);
  const int64_t half_axis = inv_freq.numel();
  const int64_t rotary_dim = 4 * half_axis;
  torch::Tensor cos_out =
      torch::empty({num_rows, rotary_dim}, position_ids.options().dtype(at::kFloat));
  torch::Tensor sin_out =
      torch::empty({num_rows, rotary_dim}, position_ids.options().dtype(at::kFloat));
  if (num_rows == 0) {
    return std::make_tuple(cos_out, sin_out);
  }

  torch::Tensor inv32 =
      inv_freq.scalar_type() == at::kFloat ? inv_freq : inv_freq.to(at::kFloat).contiguous();
  const float scaling = static_cast<float>(attention_scaling);
  const bool idx_is64 = position_ids.scalar_type() == at::kLong;

  if (position_ids.is_cuda()) {
    c10::cuda::CUDAGuard device_guard(position_ids.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t total = num_rows * 2 * half_axis;
    const int threads = 256;
    const int64_t blocks = CeilDiv(total, threads);
    const unsigned int grid = static_cast<unsigned int>(blocks < 65535 ? blocks : 65535);
    VisionRopeCosSinKernel<<<grid, threads, 0, stream>>>(
        position_ids.data_ptr(), inv32.data_ptr<float>(), cos_out.data_ptr<float>(),
        sin_out.data_ptr<float>(), num_rows, half_axis, scaling, idx_is64);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return std::make_tuple(cos_out, sin_out);
  }

  const float* inv = inv32.data_ptr<float>();
  float* cp = cos_out.data_ptr<float>();
  float* sp = sin_out.data_ptr<float>();
  for (int64_t row = 0; row < num_rows; ++row) {
    for (int64_t axis = 0; axis < 2; ++axis) {
      const int64_t pos = ReadIndexCpu(position_ids, row * 2 + axis);
      const int64_t out_row = row * rotary_dim;
      for (int64_t j = 0; j < half_axis; ++j) {
        const float theta = static_cast<float>(pos) * inv[j];
        const float c = std::cos(theta) * scaling;
        const float s = std::sin(theta) * scaling;
        const int64_t slot = axis * half_axis + j;
        cp[out_row + slot] = c;
        cp[out_row + 2 * half_axis + slot] = c;
        sp[out_row + slot] = s;
        sp[out_row + 2 * half_axis + slot] = s;
      }
    }
  }
  return std::make_tuple(cos_out, sin_out);
}

}  // namespace tinyops
