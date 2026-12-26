/*!
 * \file tinyops/ops/cu_seqlens_from_grid.cu
 * \brief Per-frame cu_seqlens for packed vision patches from a (T, H, W) grid.
 */
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {

torch::Tensor CuSeqlensFromGrid(const torch::Tensor& grid_thw) {
  TORCH_CHECK(grid_thw.is_cpu() || grid_thw.is_cuda(),
              "tinyops.cu_seqlens_from_grid: expected a CPU or CUDA tensor, got device ",
              grid_thw.device());
  TORCH_CHECK(grid_thw.scalar_type() == at::kInt || grid_thw.scalar_type() == at::kLong,
              "tinyops.cu_seqlens_from_grid: grid_thw must be int32 or int64, got ",
              grid_thw.scalar_type());
  TORCH_CHECK(grid_thw.dim() == 2 && grid_thw.size(1) == 3,
              "tinyops.cu_seqlens_from_grid: grid_thw must be (num_images, 3) (t, h, w), got ",
              grid_thw.sizes());
  TORCH_CHECK(grid_thw.is_contiguous(),
              "tinyops.cu_seqlens_from_grid: grid_thw must be contiguous");

  // The output length is data-dependent (sum of t), so the tiny grid is read on
  // the host (one sync for CUDA input) to size cu_seqlens.
  torch::Tensor grid_cpu = grid_thw.is_cuda() ? grid_thw.to(at::kCPU) : grid_thw;
  const int64_t num_images = grid_cpu.size(0);
  std::vector<int64_t> grid(static_cast<size_t>(num_images) * 3);
  if (grid_cpu.scalar_type() == at::kInt) {
    const int32_t* p = grid_cpu.data_ptr<int32_t>();
    for (size_t i = 0; i < grid.size(); ++i) {
      grid[i] = p[i];
    }
  } else {
    const int64_t* p = grid_cpu.data_ptr<int64_t>();
    for (size_t i = 0; i < grid.size(); ++i) {
      grid[i] = p[i];
    }
  }

  std::vector<int32_t> cu;
  cu.push_back(0);
  int64_t total = 0;
  for (int64_t i = 0; i < num_images; ++i) {
    const int64_t t = grid[static_cast<size_t>(i) * 3 + 0];
    const int64_t h = grid[static_cast<size_t>(i) * 3 + 1];
    const int64_t w = grid[static_cast<size_t>(i) * 3 + 2];
    TORCH_CHECK(t >= 0 && h >= 0 && w >= 0,
                "tinyops.cu_seqlens_from_grid: grid_thw entries must be non-negative, got (",
                t, ", ", h, ", ", w, ")");
    const int64_t per_frame = h * w;
    for (int64_t f = 0; f < t; ++f) {
      total += per_frame;
      TORCH_CHECK(total <= std::numeric_limits<int32_t>::max(),
                  "tinyops.cu_seqlens_from_grid: total patch count overflows int32");
      cu.push_back(static_cast<int32_t>(total));
    }
  }

  torch::Tensor cpu_out =
      torch::empty({static_cast<int64_t>(cu.size())}, torch::TensorOptions().dtype(at::kInt));
  std::memcpy(cpu_out.data_ptr<int32_t>(), cu.data(), cu.size() * sizeof(int32_t));
  if (!grid_thw.is_cuda()) {
    return cpu_out;
  }
  c10::cuda::CUDAGuard device_guard(grid_thw.device());
  return cpu_out.to(grid_thw.device());
}

}  // namespace tinyops
