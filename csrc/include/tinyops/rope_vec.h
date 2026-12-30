/*!
 * \file tinyops/rope_vec.h
 * \brief Shared CUDA helpers for vectorized RoPE row kernels: 128-bit raw
 * loads/stores for float / __half / __nv_bfloat16 and pair-group load/store
 * for NeoX (rotate-half) and GPT-J (interleaved) layouts.
 */
#ifndef TINYOPS_ROPE_VEC_H_
#define TINYOPS_ROPE_VEC_H_

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace tinyops {

/*!
 * \brief 128-bit load/store traits for raw CUDA scalar types.
 */
template <typename T>
struct RopeVec;

template <>
struct RopeVec<float> {
  static constexpr int kElems = 4;
  using Raw = float4;

  __device__ static Raw LoadRaw(const float* p) { return *reinterpret_cast<const float4*>(p); }

  __device__ static void StoreRaw(float* p, Raw v) { *reinterpret_cast<float4*>(p) = v; }

  __device__ static void Load(const float* p, float* out) {
    const float4 v = LoadRaw(p);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  }

  __device__ static void Store(float* p, const float* in) {
    StoreRaw(p, make_float4(in[0], in[1], in[2], in[3]));
  }
};

template <>
struct RopeVec<__half> {
  static constexpr int kElems = 8;
  using Raw = uint4;

  __device__ static Raw LoadRaw(const __half* p) { return *reinterpret_cast<const uint4*>(p); }

  __device__ static void StoreRaw(__half* p, Raw v) { *reinterpret_cast<uint4*>(p) = v; }

  __device__ static void Load(const __half* p, float* out) {
    const uint4 v = LoadRaw(p);
    const uint32_t bits[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&bits[k]));
      out[2 * k] = f.x;
      out[2 * k + 1] = f.y;
    }
  }

  __device__ static void Store(__half* p, const float* in) {
    uint32_t bits[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const __half2 h = __float22half2_rn(make_float2(in[2 * k], in[2 * k + 1]));
      bits[k] = *reinterpret_cast<const uint32_t*>(&h);
    }
    StoreRaw(p, make_uint4(bits[0], bits[1], bits[2], bits[3]));
  }
};

template <>
struct RopeVec<__nv_bfloat16> {
  static constexpr int kElems = 8;
  using Raw = uint4;

  __device__ static Raw LoadRaw(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint4*>(p);
  }

  __device__ static void StoreRaw(__nv_bfloat16* p, Raw v) { *reinterpret_cast<uint4*>(p) = v; }

  __device__ static void Load(const __nv_bfloat16* p, float* out) {
    const uint4 v = LoadRaw(p);
    const uint32_t bits[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits[k]));
      out[2 * k] = f.x;
      out[2 * k + 1] = f.y;
    }
  }

  __device__ static void Store(__nv_bfloat16* p, const float* in) {
    uint32_t bits[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(in[2 * k], in[2 * k + 1]));
      bits[k] = *reinterpret_cast<const uint32_t*>(&h);
    }
    StoreRaw(p, make_uint4(bits[0], bits[1], bits[2], bits[3]));
  }
};

/*!
 * \brief Loads ``kElems`` consecutive fp32 values from a 16-byte aligned pointer.
 */
template <int kElems>
__device__ __forceinline__ void LoadFloatChunk(const float* p, float* out) {
  if constexpr (kElems == 4) {
    const float4 v = *reinterpret_cast<const float4*>(p);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  } else {
    static_assert(kElems == 8, "unsupported float chunk size");
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    out[0] = a.x;
    out[1] = a.y;
    out[2] = a.z;
    out[3] = a.w;
    out[4] = b.x;
    out[5] = b.y;
    out[6] = b.z;
    out[7] = b.w;
  }
}

/*!
 * \brief Loads pair group ``g`` (``kElems`` consecutive RoPE pairs) from row
 * ``x`` into the two pair-member arrays ``x1`` (first element) and ``x2``
 * (second element). NeoX stores the two halves separately; GPT-J interleaves
 * them, so two adjacent 128-bit chunks are deinterleaved.
 */
template <typename T>
__device__ __forceinline__ void LoadPairGroup(const T* x, int64_t g, int64_t half, bool neox,
                                              float* x1, float* x2) {
  constexpr int kElems = RopeVec<T>::kElems;
  if (neox) {
    RopeVec<T>::Load(x + g * kElems, x1);
    RopeVec<T>::Load(x + half + g * kElems, x2);
  } else {
    float chunk[2 * kElems];
    RopeVec<T>::Load(x + 2 * g * kElems, chunk);
    RopeVec<T>::Load(x + 2 * g * kElems + kElems, chunk + kElems);
#pragma unroll
    for (int j = 0; j < kElems; ++j) {
      x1[j] = chunk[2 * j];
      x2[j] = chunk[2 * j + 1];
    }
  }
}

/*!
 * \brief Stores pair group ``g`` back to row ``dst`` (inverse of LoadPairGroup).
 */
template <typename T>
__device__ __forceinline__ void StorePairGroup(T* dst, int64_t g, int64_t half, bool neox,
                                               const float* o1, const float* o2) {
  constexpr int kElems = RopeVec<T>::kElems;
  if (neox) {
    RopeVec<T>::Store(dst + g * kElems, o1);
    RopeVec<T>::Store(dst + half + g * kElems, o2);
  } else {
    float chunk[2 * kElems];
#pragma unroll
    for (int j = 0; j < kElems; ++j) {
      chunk[2 * j] = o1[j];
      chunk[2 * j + 1] = o2[j];
    }
    RopeVec<T>::Store(dst + 2 * g * kElems, chunk);
    RopeVec<T>::Store(dst + 2 * g * kElems + kElems, chunk + kElems);
  }
}

}  // namespace tinyops

#endif  // TINYOPS_ROPE_VEC_H_
