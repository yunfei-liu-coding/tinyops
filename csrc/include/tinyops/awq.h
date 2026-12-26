/*!
 * \file tinyops/awq.h
 * \brief AWQ int4 packing order helpers and small Tensor Core / epilogue
 *        utilities shared by the AWQ quantization, dequantization, W4A16 and
 *        W4A8 kernels.
 *
 * AWQ packs 8 consecutive output channels (columns n) into one int32: output
 * column c (0..7) is stored in nibble k = (c & 1) * 4 + (c >> 1), i.e. the
 * nibble shifts along n are [0, 4, 1, 5, 2, 6, 3, 7] (AutoAWQ / vLLM / sglang
 * ``reverse_awq_order``).
 */
#ifndef TINYOPS_AWQ_H_
#define TINYOPS_AWQ_H_

#include <cstdint>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/types.h>

namespace tinyops {

// ---------------------------------------------------------------------------
// AWQ nibble order helpers
// ---------------------------------------------------------------------------
// Bit shift of the 4-bit nibble holding output column c (0..7) of an AWQ int32.
__host__ __device__ __forceinline__ int AwqNibbleShift(int c) {
  return 4 * ((c & 1) * 4 + (c >> 1));
}

// Extract output column c (0..7) from an AWQ packed int32 (value in 0..15).
__host__ __device__ __forceinline__ int AwqGetNibble(int32_t packed, int c) {
  return (packed >> AwqNibbleShift(c)) & 0xF;
}

// Pack 8 nibble values v[0..7] (output columns 0..7) into an AWQ int32.
__host__ __device__ __forceinline__ int32_t AwqPack8(const int v[8]) {
  uint32_t packed = 0;
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    packed |= static_cast<uint32_t>(v[c] & 0xF) << AwqNibbleShift(c);
  }
  return static_cast<int32_t>(packed);
}

// ---------------------------------------------------------------------------
// Tensor Core MMA wrappers (sm_80+)
// ---------------------------------------------------------------------------
// D(16x8, fp32) = A(16x16, row-major T) * B(16x8, col-major T) + C
template <typename T>
struct MmaF16;

template <>
struct MmaF16<at::Half> {
  __device__ __forceinline__ static void Run(float d[4], const uint32_t a[4],
                                             const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
};

template <>
struct MmaF16<at::BFloat16> {
  __device__ __forceinline__ static void Run(float d[4], const uint32_t a[4],
                                             const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
};

// D(16x8, int32) = A(16x32, row-major s8) * B(32x8, col-major s8) + C
struct MmaInt8 {
  __device__ __forceinline__ static void Run(int32_t d[4], const uint32_t a[4],
                                             const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
};

// ---------------------------------------------------------------------------
// ldmatrix helpers (16-byte aligned shared memory rows)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void LdMatrixX4(uint32_t d[4], const void* p) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(addr));
}

__device__ __forceinline__ void LdMatrixX2(uint32_t d[2], const void* p) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(d[0]), "=r"(d[1])
               : "r"(addr));
}

// ---------------------------------------------------------------------------
// Epilogue helpers: bias load (any float dtype) and 2-element output store
// ---------------------------------------------------------------------------
// bias_code: 0 = float32, 1 = float16, 2 = bfloat16
inline float HostLoadBiasValue(const void* bias, int64_t i, int bias_code) {
  if (bias_code == 0) {
    return static_cast<const float*>(bias)[i];
  }
  if (bias_code == 1) {
    return static_cast<float>(static_cast<const at::Half*>(bias)[i]);
  }
  return static_cast<float>(static_cast<const at::BFloat16*>(bias)[i]);
}

__device__ __forceinline__ float LoadBias1(const void* bias, int64_t i, int bias_code) {
  if (bias_code == 0) {
    return static_cast<const float*>(bias)[i];
  }
  if (bias_code == 1) {
    return __half2float(static_cast<const __half*>(bias)[i]);
  }
  return __bfloat162float(static_cast<const __nv_bfloat16*>(bias)[i]);
}

__device__ __forceinline__ void LoadBias2(const void* bias, int64_t col, int bias_code, float* b0,
                                          float* b1) {
  if (bias_code == 0) {
    const float2 v = *reinterpret_cast<const float2*>(static_cast<const float*>(bias) + col);
    *b0 = v.x;
    *b1 = v.y;
  } else if (bias_code == 1) {
    const uint32_t raw =
        *reinterpret_cast<const uint32_t*>(static_cast<const at::Half*>(bias) + col);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&raw));
    *b0 = f.x;
    *b1 = f.y;
  } else {
    const uint32_t raw =
        *reinterpret_cast<const uint32_t*>(static_cast<const at::BFloat16*>(bias) + col);
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
    *b0 = f.x;
    *b1 = f.y;
  }
}

template <typename out_t>
__device__ __forceinline__ void StoreOut2(out_t* p, float v0, float v1) {
  if constexpr (std::is_same_v<out_t, float>) {
    *reinterpret_cast<float2*>(p) = make_float2(v0, v1);
  } else if constexpr (std::is_same_v<out_t, at::Half>) {
    const __half2 h = __floats2half2_rn(v0, v1);
    *reinterpret_cast<uint32_t*>(p) = *reinterpret_cast<const uint32_t*>(&h);
  } else {
    const __nv_bfloat162 h = __floats2bfloat162_rn(v0, v1);
    *reinterpret_cast<uint32_t*>(p) = *reinterpret_cast<const uint32_t*>(&h);
  }
}

// Load 2 consecutive 16-bit elements (padding with 0 past ``remaining``),
// handling the case where ``p`` is only 2-byte aligned.
template <typename T>
__device__ __forceinline__ uint32_t LoadPairU16(const T* p, int64_t remaining) {
  if (remaining >= 2 && (reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
    return *reinterpret_cast<const uint32_t*>(p);
  }
  const uint32_t lo = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p));
  const uint32_t hi =
      remaining >= 2 ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p + 1)) : 0u;
  return lo | (hi << 16);
}

// Pack two 16-bit values into one 32-bit word (bitwise, no conversion).
template <typename T>
__device__ __forceinline__ uint32_t PackPairBits(T lo, T hi) {
  const uint32_t a = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&lo));
  const uint32_t b = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi));
  return a | (b << 16);
}

}  // namespace tinyops

#endif  // TINYOPS_AWQ_H_
