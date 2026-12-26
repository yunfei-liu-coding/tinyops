/*!
 * \file tinyops/ops/mrope_cos_sin.cu
 * \brief Interleaved 3-D M-RoPE cos/sin generation (Qwen3-VL / Qwen3.5).
 */
#include <cmath>
#include <cstdint>
#include <vector>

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

// One thread per (row, freq slot). Temporal fills every slot; height / width
// overwrite their stride-3 slots up to mrope_section[1] / mrope_section[2].
template <bool kPos2D>
__global__ void MropeCosSinKernel(const void* __restrict__ pos_ids,
                                  const float* __restrict__ inv_freq, float* __restrict__ cos_out,
                                  float* __restrict__ sin_out, int64_t num_rows, int64_t half_dim,
                                  int s1, int s2, float scaling, bool idx_is64) {
  const int64_t total = num_rows * half_dim;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t row = idx / half_dim;
    const int64_t j = idx - row * half_dim;
    int axis = 0;
    if (j >= 1 && (j - 1) % 3 == 0 && (j - 1) / 3 < s1) {
      axis = 1;
    } else if (j >= 2 && (j - 2) % 3 == 0 && (j - 2) / 3 < s2) {
      axis = 2;
    }
    int64_t pos;
    if constexpr (kPos2D) {
      pos = LoadIndex(pos_ids, idx_is64, row);
    } else {
      pos = LoadIndex(pos_ids, idx_is64, static_cast<int64_t>(axis) * num_rows + row);
    }
    const float theta = static_cast<float>(pos) * inv_freq[j];
    const float c = cosf(theta) * scaling;
    const float s = sinf(theta) * scaling;
    const int64_t out_row = row * 2 * half_dim;
    cos_out[out_row + j] = c;
    cos_out[out_row + half_dim + j] = c;
    sin_out[out_row + j] = s;
    sin_out[out_row + half_dim + j] = s;
  }
}

int64_t ReadIndexCpu(const torch::Tensor& t, int64_t i) {
  if (t.scalar_type() == at::kInt) {
    return t.data_ptr<int32_t>()[i];
  }
  return t.data_ptr<int64_t>()[i];
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> MropeCosSin(const torch::Tensor& position_ids,
                                                     const torch::Tensor& inv_freq,
                                                     const std::vector<int64_t>& mrope_section,
                                                     double attention_scaling) {
  TORCH_CHECK(position_ids.is_cpu() || position_ids.is_cuda(),
              "tinyops.mrope_cos_sin: expected a CPU or CUDA tensor, got device ",
              position_ids.device());
  TORCH_CHECK(position_ids.scalar_type() == at::kInt || position_ids.scalar_type() == at::kLong,
              "tinyops.mrope_cos_sin: position_ids must be int32 or int64, got ",
              position_ids.scalar_type());
  TORCH_CHECK(position_ids.dim() == 2 || (position_ids.dim() == 3 && position_ids.size(0) == 3),
              "tinyops.mrope_cos_sin: position_ids must be (B, S) or (3, B, S), got ",
              position_ids.sizes());
  TORCH_CHECK(position_ids.is_contiguous(),
              "tinyops.mrope_cos_sin: position_ids must be contiguous");
  TORCH_CHECK(inv_freq.device() == position_ids.device(),
              "tinyops.mrope_cos_sin: inv_freq must be on the same device as position_ids");
  TORCH_CHECK(inv_freq.dim() == 1 && inv_freq.numel() > 0,
              "tinyops.mrope_cos_sin: inv_freq must be a non-empty 1-D tensor, got ",
              inv_freq.sizes());
  TORCH_CHECK(inv_freq.scalar_type() == at::kFloat || inv_freq.scalar_type() == at::kHalf ||
                  inv_freq.scalar_type() == at::kBFloat16,
              "tinyops.mrope_cos_sin: inv_freq must be floating point, got ",
              inv_freq.scalar_type());
  TORCH_CHECK(inv_freq.is_contiguous(), "tinyops.mrope_cos_sin: inv_freq must be contiguous");
  TORCH_CHECK(mrope_section.size() == 3,
              "tinyops.mrope_cos_sin: mrope_section must have 3 entries (t, h, w), got ",
              mrope_section.size());
  int64_t section_sum = 0;
  for (int i = 0; i < 3; ++i) {
    TORCH_CHECK(mrope_section[static_cast<size_t>(i)] >= 0,
                "tinyops.mrope_cos_sin: mrope_section entries must be non-negative");
    section_sum += mrope_section[static_cast<size_t>(i)];
  }
  const int64_t half_dim = inv_freq.numel();
  TORCH_CHECK(section_sum == half_dim, "tinyops.mrope_cos_sin: sum(mrope_section)=", section_sum,
              " must equal inv_freq length ", half_dim);
  TORCH_CHECK(std::isfinite(attention_scaling),
              "tinyops.mrope_cos_sin: attention_scaling must be finite");

  const bool pos2d = position_ids.dim() == 2;
  const int64_t B = position_ids.size(position_ids.dim() - 2);
  const int64_t S = position_ids.size(-1);
  const int64_t rotary_dim = 2 * half_dim;
  torch::Tensor cos_out =
      torch::empty({B, S, rotary_dim}, position_ids.options().dtype(at::kFloat));
  torch::Tensor sin_out =
      torch::empty({B, S, rotary_dim}, position_ids.options().dtype(at::kFloat));
  const int64_t num_rows = B * S;
  if (num_rows == 0) {
    return std::make_tuple(cos_out, sin_out);
  }

  torch::Tensor inv32 =
      inv_freq.scalar_type() == at::kFloat ? inv_freq : inv_freq.to(at::kFloat).contiguous();
  const int s1 = static_cast<int>(mrope_section[1]);
  const int s2 = static_cast<int>(mrope_section[2]);
  const float scaling = static_cast<float>(attention_scaling);
  const bool idx_is64 = position_ids.scalar_type() == at::kLong;

  if (position_ids.is_cuda()) {
    c10::cuda::CUDAGuard device_guard(position_ids.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t total = num_rows * half_dim;
    const int threads = 256;
    const int64_t blocks = CeilDiv(total, threads);
    const unsigned int grid = static_cast<unsigned int>(blocks < 65535 ? blocks : 65535);
    if (pos2d) {
      MropeCosSinKernel<true><<<grid, threads, 0, stream>>>(
          position_ids.data_ptr(), inv32.data_ptr<float>(), cos_out.data_ptr<float>(),
          sin_out.data_ptr<float>(), num_rows, half_dim, s1, s2, scaling, idx_is64);
    } else {
      MropeCosSinKernel<false><<<grid, threads, 0, stream>>>(
          position_ids.data_ptr(), inv32.data_ptr<float>(), cos_out.data_ptr<float>(),
          sin_out.data_ptr<float>(), num_rows, half_dim, s1, s2, scaling, idx_is64);
    }
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return std::make_tuple(cos_out, sin_out);
  }

  const float* inv = inv32.data_ptr<float>();
  float* cp = cos_out.data_ptr<float>();
  float* sp = sin_out.data_ptr<float>();
  for (int64_t row = 0; row < num_rows; ++row) {
    for (int64_t j = 0; j < half_dim; ++j) {
      int axis = 0;
      if (j >= 1 && (j - 1) % 3 == 0 && (j - 1) / 3 < s1) {
        axis = 1;
      } else if (j >= 2 && (j - 2) % 3 == 0 && (j - 2) / 3 < s2) {
        axis = 2;
      }
      const int64_t pos = pos2d ? ReadIndexCpu(position_ids, row)
                                : ReadIndexCpu(position_ids, axis * num_rows + row);
      const float theta = static_cast<float>(pos) * inv[j];
      const float c = std::cos(theta) * scaling;
      const float s = std::sin(theta) * scaling;
      const int64_t out_row = row * rotary_dim;
      cp[out_row + j] = c;
      cp[out_row + half_dim + j] = c;
      sp[out_row + j] = s;
      sp[out_row + half_dim + j] = s;
    }
  }
  return std::make_tuple(cos_out, sin_out);
}

}  // namespace tinyops
