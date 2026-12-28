/*!
 * \file tinyops/activation.h
 * \brief Host/device scalar activation helpers shared by activation kernels.
 */
#ifndef TINYOPS_ACTIVATION_H_
#define TINYOPS_ACTIVATION_H_

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace tinyops {

__host__ __device__ __forceinline__ float SiluFloat(float x) {
#ifdef __CUDA_ARCH__
  return x / (1.0f + __expf(-x));
#else
  return x / (1.0f + std::exp(-x));
#endif
}

/*! Exact GELU: y = 0.5 * x * (1 + erf(x / sqrt(2))). */
__host__ __device__ __forceinline__ float GeluFloat(float x) {
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
#ifdef __CUDA_ARCH__
  return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
#else
  return 0.5f * x * (1.0f + std::erf(x * kInvSqrt2));
#endif
}

/*! Tanh-approximate GELU: y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3))). */
__host__ __device__ __forceinline__ float GeluTanhFloat(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
#ifdef __CUDA_ARCH__
  return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x * x * x)));
#else
  return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + kCoeff * x * x * x)));
#endif
}

/*! Activation kinds supported by ``gated_activation``. */
enum ActKind : int {
  kActSilu = 0,
  kActGelu = 1,
  kActGeluTanh = 2,
};

template <int kAct>
__host__ __device__ __forceinline__ float ActFloat(float x) {
  if constexpr (kAct == kActSilu) {
    return SiluFloat(x);
  } else if constexpr (kAct == kActGelu) {
    return GeluFloat(x);
  } else {
    return GeluTanhFloat(x);
  }
}

/*! Round a float value to ``scalar_t`` and back to float (round-to-nearest-even). */
template <typename scalar_t>
__host__ __device__ __forceinline__ float RoundToDtype(float x) {
  if constexpr (std::is_same_v<scalar_t, float>) {
    return x;
  } else {
    return static_cast<float>(static_cast<scalar_t>(x));
  }
}

// ---------------------------------------------------------------------------
// Bitwise-reproducible exp / SiLU (identical results on host and device)
// ---------------------------------------------------------------------------
// The CPU expert path and the GPU W4A8 path must produce the exact same bf16
// activations so mixed CPU+GPU MoE matches an all-CPU / all-GPU run. CUDA's
// __expf approximation cannot be reproduced bitwise on the host, so both sides
// use this small polynomial instead. All operations are explicitly rounded
// (no compiler contraction) to keep host and device results identical.

__host__ __device__ __forceinline__ float DetMulRN(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fmul_rn(a, b);
#else
  return a * b;
#endif
}

__host__ __device__ __forceinline__ float DetAddRN(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fadd_rn(a, b);
#else
  return a + b;
#endif
}

__host__ __device__ __forceinline__ float DetDivRN(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fdiv_rn(a, b);
#else
  return a / b;
#endif
}

__host__ __device__ __forceinline__ float DetBitsToFloat(uint32_t bits) {
#ifdef __CUDA_ARCH__
  return __uint_as_float(bits);
#else
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
#endif
}

/*! Deterministic exp(x) (host and device bitwise identical), ~1e-7 relative. */
__host__ __device__ __forceinline__ float DetExp(float x) {
  if (x > 88.722839f) {
    return DetBitsToFloat(0x7f800000u);  // +inf, matches exp overflow
  }
  if (x < -87.0f) {
    return 0.0f;
  }
  constexpr float kLog2e = 1.4426950408889634f;
  constexpr float kLn2Hi = 0.693145751953125f;
  constexpr float kLn2Lo = 1.428606765330187e-6f;
  const float t = DetMulRN(x, kLog2e);
  const int n = static_cast<int>(t >= 0.0f ? DetAddRN(t, 0.5f) : DetAddRN(t, -0.5f));
  const float nf = static_cast<float>(n);
  float r = fmaf(nf, -kLn2Hi, x);
  r = fmaf(nf, -kLn2Lo, r);
  float p = 1.0f / 720.0f;
  p = fmaf(p, r, 1.0f / 120.0f);
  p = fmaf(p, r, 1.0f / 24.0f);
  p = fmaf(p, r, 1.0f / 6.0f);
  p = fmaf(p, r, 0.5f);
  p = fmaf(p, r, 1.0f);
  p = fmaf(p, r, 1.0f);
  const uint32_t bits = static_cast<uint32_t>(n + 127) << 23;
  return DetMulRN(p, DetBitsToFloat(bits));
}

/*! Deterministic SiLU: x / (1 + exp(-x)). */
__host__ __device__ __forceinline__ float DetSilu(float x) {
  return DetDivRN(x, DetAddRN(1.0f, DetExp(-x)));
}

/*! Fused SwiGLU rounding/quantization value with deterministic SiLU. */
template <typename scalar_t>
__host__ __device__ __forceinline__ float SiluMulQuantValueDet(float gate, float up) {
  const float activated = RoundToDtype<scalar_t>(DetSilu(gate));
  return RoundToDtype<scalar_t>(DetMulRN(activated, up));
}

}  // namespace tinyops

#endif  // TINYOPS_ACTIVATION_H_
