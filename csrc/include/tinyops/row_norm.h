/*!
 * \file tinyops/row_norm.h
 * \brief Shared CUDA helpers for row-wise kernels: 128-bit vector traits and
 * block-wide sum reductions.
 */
#ifndef TINYOPS_ROW_NORM_H_
#define TINYOPS_ROW_NORM_H_

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/types.h>

namespace tinyops {

/*!
 * \brief 128-bit vector traits for one chunk of a row.
 *
 * ``Raw`` is a 128-bit vector holding ``kElems`` elements; ``Unpack`` converts
 * it to ``float`` scalars and ``Pack`` converts back (round-to-nearest).
 */
template <typename scalar_t>
struct RowVecTraits;

template <>
struct RowVecTraits<float> {
  static constexpr int kElems = 4;
  using Raw = float4;

  __device__ static void Unpack(Raw v, float* out) {
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  }

  __device__ static Raw Pack(const float* in) {
    return make_float4(in[0], in[1], in[2], in[3]);
  }
};

template <>
struct RowVecTraits<at::Half> {
  static constexpr int kElems = 8;
  using Raw = uint4;

  __device__ static void Unpack(Raw v, float* out) {
    const uint32_t bits[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&bits[k]));
      out[2 * k] = f.x;
      out[2 * k + 1] = f.y;
    }
  }

  __device__ static Raw Pack(const float* in) {
    uint32_t bits[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const __half2 h = __float22half2_rn(make_float2(in[2 * k], in[2 * k + 1]));
      bits[k] = *reinterpret_cast<const uint32_t*>(&h);
    }
    return make_uint4(bits[0], bits[1], bits[2], bits[3]);
  }
};

template <>
struct RowVecTraits<at::BFloat16> {
  static constexpr int kElems = 8;
  using Raw = uint4;

  __device__ static void Unpack(Raw v, float* out) {
    const uint32_t bits[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits[k]));
      out[2 * k] = f.x;
      out[2 * k + 1] = f.y;
    }
  }

  __device__ static Raw Pack(const float* in) {
    uint32_t bits[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(in[2 * k], in[2 * k + 1]));
      bits[k] = *reinterpret_cast<const uint32_t*>(&h);
    }
    return make_uint4(bits[0], bits[1], bits[2], bits[3]);
  }
};

/*!
 * \brief Block-wide sum reduction; the result is broadcast to every thread.
 *
 * Ends with a barrier after the broadcast so the same ``shared`` buffer can be
 * reused by a following reduction or by the next row.
 */
template <int kThreads>
__device__ __forceinline__ float BlockReduceSum(float val, float* shared) {
  static_assert(kThreads % 32 == 0 && kThreads <= 1024);
  constexpr int kWarps = kThreads / 32;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    shared[warp] = val;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kWarps) ? shared[lane] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    if (lane == 0) {
      shared[0] = v;
    }
  }
  __syncthreads();
  const float result = shared[0];
  __syncthreads();
  return result;
}

}  // namespace tinyops

#endif  // TINYOPS_ROW_NORM_H_
