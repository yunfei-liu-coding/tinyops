/*!
 * \file tinyops/convert.h
 * \brief Device helpers converting between float and the supported 16-bit types,
 *        plus the ATen scalar type -> CUDA raw type mapping.
 */
#ifndef TINYOPS_CONVERT_H_
#define TINYOPS_CONVERT_H_

#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace tinyops {

template <typename T>
struct ScalarConv;

template <>
struct ScalarConv<float> {
  static __device__ __forceinline__ float ToFloat(float x) { return x; }
  static __device__ __forceinline__ float FromFloat(float x) { return x; }
};

template <>
struct ScalarConv<double> {
  static __device__ __forceinline__ float ToFloat(double x) { return static_cast<float>(x); }
  static __device__ __forceinline__ float FromFloat(float x) { return x; }
};

template <>
struct ScalarConv<__half> {
  static __device__ __forceinline__ float ToFloat(__half x) { return __half2float(x); }
  static __device__ __forceinline__ __half FromFloat(float x) { return __float2half_rn(x); }
};

template <>
struct ScalarConv<__nv_bfloat16> {
  static __device__ __forceinline__ float ToFloat(__nv_bfloat16 x) { return __bfloat162float(x); }
  static __device__ __forceinline__ __nv_bfloat16 FromFloat(float x) {
    return __float2bfloat16_rn(x);
  }
};

// ATen scalar_t (float / at::Half / at::BFloat16 / double) -> CUDA kernel type.
template <typename T>
struct DeviceType {
  using Type = T;
};
template <>
struct DeviceType<double> {
  using Type = float;
};
template <>
struct DeviceType<c10::Half> {
  using Type = __half;
};
template <>
struct DeviceType<c10::BFloat16> {
  using Type = __nv_bfloat16;
};

}  // namespace tinyops

#endif  // TINYOPS_CONVERT_H_
