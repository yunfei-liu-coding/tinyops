/*!
 * \file tinyops/ops/flow_update.cu
 * \brief Flow-matching Euler update (pi0.5 action expert): y = x + dt * v,
 * computed in fp32 with a single output rounding.
 */
#include <cstdint>
#include <type_traits>

#include <ATen/Dispatch.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename scalar_t>
void FlowUpdateCpu(const scalar_t* x, const scalar_t* v, scalar_t* y, int64_t n, float dt) {
  for (int64_t i = 0; i < n; ++i) {
    y[i] = static_cast<scalar_t>(static_cast<float>(x[i]) + dt * static_cast<float>(v[i]));
  }
}

// ---------------------------------------------------------------------------
// CUDA: scalar + 128-bit vectorized grid-stride kernels
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void FlowUpdateKernel(const scalar_t* __restrict__ x, const scalar_t* __restrict__ v,
                                 scalar_t* __restrict__ y, int64_t n, float dt) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (; idx < n; idx += stride) {
    y[idx] = static_cast<scalar_t>(static_cast<float>(x[idx]) + dt * static_cast<float>(v[idx]));
  }
}

template <typename scalar_t>
__global__ void FlowUpdateKernelVec(const scalar_t* __restrict__ x,
                                    const scalar_t* __restrict__ v, scalar_t* __restrict__ y,
                                    int64_t n, float dt) {
  using Traits = RowVecTraits<scalar_t>;
  const int64_t nvec = n / Traits::kElems;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const typename Traits::Raw* xv = reinterpret_cast<const typename Traits::Raw*>(x);
  const typename Traits::Raw* vv = reinterpret_cast<const typename Traits::Raw*>(v);
  typename Traits::Raw* yv = reinterpret_cast<typename Traits::Raw*>(y);
  for (int64_t i = tid; i < nvec; i += stride) {
    float xf[Traits::kElems];
    float vf[Traits::kElems];
    float yf[Traits::kElems];
    Traits::Unpack(xv[i], xf);
    Traits::Unpack(vv[i], vf);
#pragma unroll
    for (int k = 0; k < Traits::kElems; ++k) {
      yf[k] = xf[k] + dt * vf[k];
    }
    yv[i] = Traits::Pack(yf);
  }
  for (int64_t i = nvec * Traits::kElems + tid; i < n; i += stride) {
    y[i] = static_cast<scalar_t>(static_cast<float>(x[i]) + dt * static_cast<float>(v[i]));
  }
}

template <typename scalar_t>
void LaunchFlowUpdateCuda(const scalar_t* x, const scalar_t* v, scalar_t* y, int64_t n, float dt,
                          cudaStream_t stream) {
  if constexpr (!std::is_same_v<scalar_t, double>) {
    constexpr int kElems = RowVecTraits<scalar_t>::kElems;
    if (n >= kElems && IsAligned16(x) && IsAligned16(v) && IsAligned16(y)) {
      FlowUpdateKernelVec<scalar_t>
          <<<NumBlocks(n / kElems), kThreadsPerBlock, 0, stream>>>(x, v, y, n, dt);
      return;
    }
  }
  FlowUpdateKernel<scalar_t><<<NumBlocks(n), kThreadsPerBlock, 0, stream>>>(x, v, y, n, dt);
}

}  // namespace

torch::Tensor FlowUpdate(const torch::Tensor& x, const torch::Tensor& v, double dt) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(),
              "tinyops.flow_update: expected a CPU or CUDA tensor, got device ", x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.flow_update: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(x.is_contiguous(), "tinyops.flow_update: x must be contiguous");
  TORCH_CHECK(v.device() == x.device(),
              "tinyops.flow_update: v must be on the same device as x");
  TORCH_CHECK(v.scalar_type() == x.scalar_type(),
              "tinyops.flow_update: v must have the same dtype as x");
  TORCH_CHECK(v.is_contiguous(), "tinyops.flow_update: v must be contiguous");
  TORCH_CHECK(v.sizes() == x.sizes(),
              "tinyops.flow_update: v shape must match x shape, got ", v.sizes(), " vs ",
              x.sizes());

  torch::Tensor y = torch::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) {
    return y;
  }
  const float dt_f = static_cast<float>(dt);

  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "flow_update_cuda",
                                    [&] {
                                      LaunchFlowUpdateCuda<scalar_t>(
                                          x.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(),
                                          y.data_ptr<scalar_t>(), n, dt_f, stream);
                                    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return y;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "flow_update_cpu",
                                  [&] {
                                    FlowUpdateCpu<scalar_t>(x.data_ptr<scalar_t>(),
                                                            v.data_ptr<scalar_t>(),
                                                            y.data_ptr<scalar_t>(), n, dt_f);
                                  });
  return y;
}

}  // namespace tinyops
