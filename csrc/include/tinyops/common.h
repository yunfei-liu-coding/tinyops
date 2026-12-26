/*!
 * \file tinyops/common.h
 * \brief Shared helpers for tinyops kernels: launch config and CUDA error checks.
 */
#ifndef TINYOPS_COMMON_H_
#define TINYOPS_COMMON_H_

#include <cstdint>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/types.h>

namespace tinyops {

constexpr int kThreadsPerBlock = 256;

inline int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

inline bool IsAligned16(const void* ptr) {
  return reinterpret_cast<uintptr_t>(ptr) % 16 == 0;
}

inline unsigned int NumBlocks(int64_t work, int threads = kThreadsPerBlock) {
  int64_t blocks = CeilDiv(work, threads);
  constexpr int64_t kMaxBlocks = 65535;
  return static_cast<unsigned int>(blocks < kMaxBlocks ? blocks : kMaxBlocks);
}

#define TINYOPS_CHECK_CUDA_ERROR(stmt)                                                \
  do {                                                                                \
    cudaError_t err__ = (stmt);                                                       \
    TORCH_CHECK(err__ == cudaSuccess, "tinyops CUDA error: ", cudaGetErrorName(err__), \
                " (", static_cast<int>(err__), "): ", cudaGetErrorString(err__));     \
  } while (0)

}  // namespace tinyops

#endif  // TINYOPS_COMMON_H_
