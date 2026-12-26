/*!
 * \file tinyops/ops/masked_scatter.cu
 * \brief Vision-token injection: row-masked scatter and DeepStack masked add.
 *
 * CUDA uses two kernels: a single-block prefix scan over the row mask that
 * assigns each selected row its source index, then a multi-block row kernel
 * that copies / adds rows in parallel.
 */
#include <cstdint>
#include <type_traits>

#include <ATen/Dispatch.h>

#include "tinyops/common.h"
#include "tinyops/convert.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

// Exclusive prefix sum over the selected rows -> row_idx[r] = source row or -1.
__global__ void ComputeRowIndexKernel(const bool* __restrict__ mask,
                                      int32_t* __restrict__ row_idx, int64_t rows,
                                      int64_t mask_row_stride) {
  constexpr int kThreads = 256;
  __shared__ int s_scan[kThreads];
  const int tid = static_cast<int>(threadIdx.x);
  int64_t running = 0;
  for (int64_t base = 0; base < rows; base += kThreads) {
    const int64_t r = base + tid;
    const bool active = (r < rows) && mask[r * mask_row_stride];
    s_scan[tid] = active ? 1 : 0;
    __syncthreads();
    for (int offset = 1; offset < kThreads; offset <<= 1) {
      const int prev = (tid >= offset) ? s_scan[tid - offset] : 0;
      __syncthreads();
      s_scan[tid] += prev;
      __syncthreads();
    }
    if (r < rows) {
      row_idx[r] = active ? static_cast<int32_t>(running + s_scan[tid] - 1) : -1;
    }
    running += s_scan[kThreads - 1];
    __syncthreads();
  }
}

// One block per row (grid-stride): copy or add selected source rows.
template <typename T, bool kAdd, bool kInplace>
__global__ void ApplyRowsKernel(const T* __restrict__ input, const T* __restrict__ source,
                                const int32_t* __restrict__ row_idx, T* __restrict__ out,
                                int64_t rows, int64_t hidden, bool vec_ok) {
  constexpr int kThreads = 256;
  const int tid = static_cast<int>(threadIdx.x);
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const int32_t idx = row_idx[r];
    T* drow = out + r * hidden;
    if constexpr (kAdd) {
      if (idx >= 0) {
        const T* srow = source + static_cast<int64_t>(idx) * hidden;
        if constexpr (kInplace) {
          for (int64_t d = tid; d < hidden; d += kThreads) {
            drow[d] = ScalarConv<T>::FromFloat(ScalarConv<T>::ToFloat(drow[d]) +
                                               ScalarConv<T>::ToFloat(srow[d]));
          }
        } else {
          const T* hrow = input + r * hidden;
          for (int64_t d = tid; d < hidden; d += kThreads) {
            drow[d] = ScalarConv<T>::FromFloat(ScalarConv<T>::ToFloat(hrow[d]) +
                                               ScalarConv<T>::ToFloat(srow[d]));
          }
        }
      } else if constexpr (!kInplace) {
        const T* hrow = input + r * hidden;
        for (int64_t d = tid; d < hidden; d += kThreads) {
          drow[d] = hrow[d];
        }
      }
    } else {
      const T* srow = (idx >= 0) ? (source + static_cast<int64_t>(idx) * hidden)
                                 : (input + r * hidden);
      if (vec_ok) {
        const int64_t nvec = (hidden * static_cast<int64_t>(sizeof(T))) / 16;
        const uint4* sv = reinterpret_cast<const uint4*>(srow);
        uint4* dv = reinterpret_cast<uint4*>(drow);
        for (int64_t i = tid; i < nvec; i += kThreads) {
          dv[i] = sv[i];
        }
      } else {
        for (int64_t d = tid; d < hidden; d += kThreads) {
          drow[d] = srow[d];
        }
      }
    }
  }
}

template <typename scalar_t, bool kAdd, bool kInplace>
void LaunchMaskedRowsCuda(const scalar_t* input, const scalar_t* source,
                          const int32_t* row_idx, scalar_t* out, int64_t rows, int64_t hidden,
                          bool vec_ok, cudaStream_t stream) {
  const unsigned int blocks = static_cast<unsigned int>(rows < 65535 ? rows : 65535);
  ApplyRowsKernel<scalar_t, kAdd, kInplace><<<blocks, 256, 0, stream>>>(
      input, source, row_idx, out, rows, hidden, vec_ok);
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
}

void ValidateScatter(const torch::Tensor& hidden, const torch::Tensor& mask,
                     const torch::Tensor& source, const char* op_name, int64_t& rows,
                     int64_t& hidden_size, int64_t& mask_row_stride) {
  TORCH_CHECK(hidden.is_cpu() || hidden.is_cuda(),
              "tinyops.", op_name, ": expected a CPU or CUDA tensor, got device ",
              hidden.device());
  TORCH_CHECK(hidden.dim() >= 1, "tinyops.", op_name, ": input must have at least 1 dimension");
  TORCH_CHECK(hidden.scalar_type() == at::kFloat || hidden.scalar_type() == at::kHalf ||
                  hidden.scalar_type() == at::kBFloat16,
              "tinyops.", op_name, ": unsupported dtype ", hidden.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(hidden.is_contiguous(), "tinyops.", op_name, ": input must be contiguous");
  TORCH_CHECK(mask.device() == hidden.device(), "tinyops.", op_name,
              ": mask must be on the same device as input");
  TORCH_CHECK(mask.scalar_type() == at::kBool, "tinyops.", op_name,
              ": mask must be a bool tensor, got ", mask.scalar_type());
  TORCH_CHECK(mask.is_contiguous(), "tinyops.", op_name, ": mask must be contiguous");

  hidden_size = hidden.size(-1);
  rows = 1;
  for (int64_t i = 0; i + 1 < hidden.dim(); ++i) {
    rows *= hidden.size(i);
  }
  if (mask.dim() == hidden.dim() - 1) {
    for (int64_t i = 0; i + 1 < hidden.dim(); ++i) {
      TORCH_CHECK(mask.size(i) == hidden.size(i), "tinyops.", op_name,
                  ": mask shape must match input leading dims, got ", mask.sizes(), " vs ",
                  hidden.sizes());
    }
    mask_row_stride = 1;
  } else if (mask.dim() == hidden.dim()) {
    TORCH_CHECK(mask.sizes() == hidden.sizes(), "tinyops.", op_name,
                ": mask shape must match input, got ", mask.sizes(), " vs ", hidden.sizes());
    mask_row_stride = hidden_size;
  } else {
    TORCH_CHECK(false, "tinyops.", op_name,
                ": mask must be (..., H) or leading dims of input, got ", mask.sizes());
  }
  TORCH_CHECK(source.device() == hidden.device(), "tinyops.", op_name,
              ": source must be on the same device as input");
  TORCH_CHECK(source.scalar_type() == hidden.scalar_type(), "tinyops.", op_name,
              ": source dtype ", source.scalar_type(), " must match input dtype ",
              hidden.scalar_type());
  TORCH_CHECK(source.is_contiguous(), "tinyops.", op_name, ": source must be contiguous");
  TORCH_CHECK(source.dim() == 2 && source.size(1) == hidden_size, "tinyops.", op_name,
              ": source must be 2-D (num_rows, H) with H=", hidden_size, ", got ",
              source.sizes());
}

}  // namespace

torch::Tensor MaskedScatter(const torch::Tensor& input, const torch::Tensor& mask,
                            const torch::Tensor& source) {
  int64_t rows = 0;
  int64_t hidden = 0;
  int64_t mask_row_stride = 1;
  ValidateScatter(input, mask, source, "masked_scatter", rows, hidden, mask_row_stride);

  torch::Tensor out = torch::empty_like(input);
  if (rows == 0 || hidden == 0) {
    return out;
  }

  if (input.is_cuda()) {
    c10::cuda::CUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor row_idx = torch::empty({rows}, input.options().dtype(at::kInt));
    ComputeRowIndexKernel<<<1, 256, 0, stream>>>(mask.data_ptr<bool>(),
                                                 row_idx.data_ptr<int32_t>(), rows,
                                                 mask_row_stride);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    const bool vec_ok = (hidden * static_cast<int64_t>(input.element_size())) % 16 == 0 &&
                        IsAligned16(input.data_ptr()) && IsAligned16(source.data_ptr()) &&
                        IsAligned16(out.data_ptr());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, input.scalar_type(),
                                    "masked_scatter_cuda", [&] {
                                      using raw_t = typename DeviceType<scalar_t>::Type;
                                      LaunchMaskedRowsCuda<raw_t, false, false>(
                                          reinterpret_cast<const raw_t*>(input.data_ptr<scalar_t>()),
                                          reinterpret_cast<const raw_t*>(
                                              source.data_ptr<scalar_t>()),
                                          row_idx.data_ptr<int32_t>(),
                                          reinterpret_cast<raw_t*>(out.data_ptr<scalar_t>()),
                                          rows, hidden, vec_ok, stream);
                                    });
    return out;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, input.scalar_type(),
                                  "masked_scatter_cpu", [&] {
                                    const scalar_t* in = input.data_ptr<scalar_t>();
                                    const scalar_t* src = source.data_ptr<scalar_t>();
                                    const bool* mp = mask.data_ptr<bool>();
                                    scalar_t* op = out.data_ptr<scalar_t>();
                                    int64_t k = 0;
                                    for (int64_t r = 0; r < rows; ++r) {
                                      const scalar_t* srow = in + r * hidden;
                                      if (mp[r * mask_row_stride]) {
                                        TORCH_CHECK(k < source.size(0), "tinyops.masked_scatter: "
                                                    "source has too few rows");
                                        srow = src + k * hidden;
                                        ++k;
                                      }
                                      for (int64_t d = 0; d < hidden; ++d) {
                                        op[r * hidden + d] = srow[d];
                                      }
                                    }
                                  });
  return out;
}

torch::Tensor DeepstackAdd(const torch::Tensor& hidden_states, const torch::Tensor& mask,
                           const torch::Tensor& visual_embeds, bool inplace) {
  int64_t rows = 0;
  int64_t hidden = 0;
  int64_t mask_row_stride = 1;
  ValidateScatter(hidden_states, mask, visual_embeds, "deepstack_add", rows, hidden,
                  mask_row_stride);

  torch::Tensor out = inplace ? hidden_states : torch::empty_like(hidden_states);
  if (rows == 0 || hidden == 0) {
    if (!inplace) {
      out.copy_(hidden_states);
    }
    return out;
  }

  if (hidden_states.is_cuda()) {
    c10::cuda::CUDAGuard device_guard(hidden_states.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor row_idx = torch::empty({rows}, hidden_states.options().dtype(at::kInt));
    ComputeRowIndexKernel<<<1, 256, 0, stream>>>(mask.data_ptr<bool>(),
                                                 row_idx.data_ptr<int32_t>(), rows,
                                                 mask_row_stride);
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, hidden_states.scalar_type(),
                                    "deepstack_add_cuda", [&] {
                                      using raw_t = typename DeviceType<scalar_t>::Type;
                                      const raw_t* hp = reinterpret_cast<const raw_t*>(
                                          hidden_states.data_ptr<scalar_t>());
                                      const raw_t* vp = reinterpret_cast<const raw_t*>(
                                          visual_embeds.data_ptr<scalar_t>());
                                      raw_t* op = reinterpret_cast<raw_t*>(
                                          out.data_ptr<scalar_t>());
                                      if (inplace) {
                                        LaunchMaskedRowsCuda<raw_t, true, true>(
                                            hp, vp, row_idx.data_ptr<int32_t>(), op, rows,
                                            hidden, false, stream);
                                      } else {
                                        LaunchMaskedRowsCuda<raw_t, true, false>(
                                            hp, vp, row_idx.data_ptr<int32_t>(), op, rows,
                                            hidden, false, stream);
                                      }
                                    });
    return out;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, hidden_states.scalar_type(),
                                  "deepstack_add_cpu", [&] {
                                    const scalar_t* hp = hidden_states.data_ptr<scalar_t>();
                                    const scalar_t* src = visual_embeds.data_ptr<scalar_t>();
                                    const bool* mp = mask.data_ptr<bool>();
                                    scalar_t* op = out.data_ptr<scalar_t>();
                                    int64_t k = 0;
                                    for (int64_t r = 0; r < rows; ++r) {
                                      const scalar_t* hrow = hp + r * hidden;
                                      scalar_t* orow = op + r * hidden;
                                      if (mp[r * mask_row_stride]) {
                                        TORCH_CHECK(k < visual_embeds.size(0),
                                                    "tinyops.deepstack_add: visual_embeds has "
                                                    "too few rows");
                                        for (int64_t d = 0; d < hidden; ++d) {
                                          orow[d] = static_cast<scalar_t>(
                                              static_cast<float>(hrow[d]) +
                                              static_cast<float>(src[k * hidden + d]));
                                        }
                                        ++k;
                                      } else if (!inplace) {
                                        for (int64_t d = 0; d < hidden; ++d) {
                                          orow[d] = hrow[d];
                                        }
                                      }
                                    }
                                  });
  return out;
}

}  // namespace tinyops
