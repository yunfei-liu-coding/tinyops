/*!
 * \file tinyops/ops/apply_rope.cu
 * \brief NeoX rotate-half RoPE applied to Q/K with precomputed cos/sin:
 *   out = x * cos + rotate_half(x) * sin,  rotate_half([a, b]) = [-b, a]
 * Supports partial rotary: only the leading ``rotary_dim = cos.size(-1)``
 * channels are rotated and the trailing ``head_dim - rotary_dim`` channels are
 * passed through unchanged.
 */
#include <cmath>
#include <cstdint>
#include <tuple>
#include <type_traits>

#include <ATen/Dispatch.h>

#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

__device__ __forceinline__ float LoadAsFloat(const float* p) { return *p; }
__device__ __forceinline__ float LoadAsFloat(const at::Half* p) {
  return __half2float(*reinterpret_cast<const __half*>(p));
}
__device__ __forceinline__ float LoadAsFloat(const at::BFloat16* p) {
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(p));
}
__device__ __forceinline__ float LoadAsFloat(const double* p) {
  return static_cast<float>(*p);
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
template <typename q_t, typename cos_t>
void ApplyRopeCpu(const q_t* q, const q_t* k, const cos_t* cos, const cos_t* sin, q_t* q_out,
                  q_t* k_out, int64_t tokens, int64_t q_heads, int64_t k_heads, int64_t head_dim,
                  int64_t rotary_dim) {
  const int64_t half = rotary_dim / 2;
  auto apply = [&](const q_t* src, q_t* dst, int64_t heads) {
    for (int64_t t = 0; t < tokens; ++t) {
      const cos_t* c = cos + t * rotary_dim;
      const cos_t* s = sin + t * rotary_dim;
      for (int64_t h = 0; h < heads; ++h) {
        const q_t* xr = src + (t * heads + h) * head_dim;
        q_t* yr = dst + (t * heads + h) * head_dim;
        for (int64_t j = 0; j < half; ++j) {
          const float x0 = static_cast<float>(xr[j]);
          const float x1 = static_cast<float>(xr[j + half]);
          const float c0 = static_cast<float>(c[j]);
          const float s0 = static_cast<float>(s[j]);
          const float c1 = static_cast<float>(c[j + half]);
          const float s1 = static_cast<float>(s[j + half]);
          yr[j] = static_cast<q_t>(x0 * c0 - x1 * s0);
          yr[j + half] = static_cast<q_t>(x1 * c1 + x0 * s1);
        }
        for (int64_t j = rotary_dim; j < head_dim; ++j) {
          yr[j] = xr[j];
        }
      }
    }
  };
  apply(q, q_out, q_heads);
  apply(k, k_out, k_heads);
}

// ---------------------------------------------------------------------------
// CUDA: one block per (token, head) row; 128-bit vectorized over pairs + tail
// ---------------------------------------------------------------------------
template <typename q_t, typename cos_t, int kThreads>
__global__ void ApplyRopeKernel(const q_t* __restrict__ x, const cos_t* __restrict__ cos,
                                const cos_t* __restrict__ sin, q_t* __restrict__ out,
                                int64_t items, int64_t heads, int64_t head_dim,
                                int64_t rotary_dim, bool vectorized) {
  using Traits = RowVecTraits<q_t>;
  const int64_t half = rotary_dim / 2;
  const int64_t tail = head_dim - rotary_dim;
  const int tid = threadIdx.x;
  for (int64_t item = blockIdx.x; item < items; item += gridDim.x) {
    const int64_t t = item / heads;
    const q_t* xr = x + item * head_dim;
    q_t* yr = out + item * head_dim;
    const cos_t* c = cos + t * rotary_dim;
    const cos_t* s = sin + t * rotary_dim;
    if (vectorized) {
      const int64_t nvec = half / Traits::kElems;
      const typename Traits::Raw* xv0 = reinterpret_cast<const typename Traits::Raw*>(xr);
      const typename Traits::Raw* xv1 = reinterpret_cast<const typename Traits::Raw*>(xr + half);
      typename Traits::Raw* yv0 = reinterpret_cast<typename Traits::Raw*>(yr);
      typename Traits::Raw* yv1 = reinterpret_cast<typename Traits::Raw*>(yr + half);
      for (int64_t i = tid; i < nvec; i += kThreads) {
        const int64_t j = i * Traits::kElems;
        constexpr int kQElems = Traits::kElems;
        constexpr int kCosElems = RowVecTraits<cos_t>::kElems;
        float a[kQElems];
        float b[kQElems];
        Traits::Unpack(xv0[i], a);
        Traits::Unpack(xv1[i], b);
        float ca[kQElems];
        float sa[kQElems];
        float cb[kQElems];
        float sb[kQElems];
        if constexpr (kQElems % kCosElems == 0) {
          using CosTraits = RowVecTraits<cos_t>;
          constexpr int kChunks = kQElems / kCosElems;
          const typename CosTraits::Raw* cv0 =
              reinterpret_cast<const typename CosTraits::Raw*>(c + j);
          const typename CosTraits::Raw* sv0 =
              reinterpret_cast<const typename CosTraits::Raw*>(s + j);
          const typename CosTraits::Raw* cv1 =
              reinterpret_cast<const typename CosTraits::Raw*>(c + half + j);
          const typename CosTraits::Raw* sv1 =
              reinterpret_cast<const typename CosTraits::Raw*>(s + half + j);
#pragma unroll
          for (int ch = 0; ch < kChunks; ++ch) {
            CosTraits::Unpack(cv0[ch], ca + ch * kCosElems);
            CosTraits::Unpack(sv0[ch], sa + ch * kCosElems);
            CosTraits::Unpack(cv1[ch], cb + ch * kCosElems);
            CosTraits::Unpack(sv1[ch], sb + ch * kCosElems);
          }
        } else {
#pragma unroll
          for (int kk = 0; kk < kQElems; ++kk) {
            ca[kk] = LoadAsFloat(c + j + kk);
            sa[kk] = LoadAsFloat(s + j + kk);
            cb[kk] = LoadAsFloat(c + half + j + kk);
            sb[kk] = LoadAsFloat(s + half + j + kk);
          }
        }
        float oa[kQElems];
        float ob[kQElems];
#pragma unroll
        for (int kk = 0; kk < kQElems; ++kk) {
          oa[kk] = a[kk] * ca[kk] - b[kk] * sa[kk];
          ob[kk] = b[kk] * cb[kk] + a[kk] * sb[kk];
        }
        yv0[i] = Traits::Pack(oa);
        yv1[i] = Traits::Pack(ob);
      }
      const int64_t ntail_vec = tail / Traits::kElems;
      if (ntail_vec > 0) {
        const typename Traits::Raw* xt =
            reinterpret_cast<const typename Traits::Raw*>(xr + rotary_dim);
        typename Traits::Raw* yt = reinterpret_cast<typename Traits::Raw*>(yr + rotary_dim);
        for (int64_t i = tid; i < ntail_vec; i += kThreads) {
          yt[i] = xt[i];
        }
      }
    } else {
      for (int64_t j = tid; j < half; j += kThreads) {
        const float a = static_cast<float>(xr[j]);
        const float b = static_cast<float>(xr[j + half]);
        const float c0 = LoadAsFloat(c + j);
        const float s0 = LoadAsFloat(s + j);
        const float c1 = LoadAsFloat(c + half + j);
        const float s1 = LoadAsFloat(s + half + j);
        yr[j] = static_cast<q_t>(a * c0 - b * s0);
        yr[j + half] = static_cast<q_t>(b * c1 + a * s1);
      }
      for (int64_t j = rotary_dim + tid; j < head_dim; j += kThreads) {
        yr[j] = xr[j];
      }
    }
  }
}

template <typename q_t, typename cos_t>
void LaunchRopeOne(const q_t* x, const cos_t* cos, const cos_t* sin, q_t* out, int64_t items,
                   int64_t heads, int64_t head_dim, int64_t rotary_dim, int64_t work,
                   bool vectorized, cudaStream_t stream) {
  constexpr int64_t kMaxBlocks = 65535;
  const unsigned int blocks = static_cast<unsigned int>(items < kMaxBlocks ? items : kMaxBlocks);
  if (work <= 32) {
    ApplyRopeKernel<q_t, cos_t, 32><<<blocks, 32, 0, stream>>>(
        x, cos, sin, out, items, heads, head_dim, rotary_dim, vectorized);
  } else if (work <= 64) {
    ApplyRopeKernel<q_t, cos_t, 64><<<blocks, 64, 0, stream>>>(
        x, cos, sin, out, items, heads, head_dim, rotary_dim, vectorized);
  } else if (work <= 128) {
    ApplyRopeKernel<q_t, cos_t, 128><<<blocks, 128, 0, stream>>>(
        x, cos, sin, out, items, heads, head_dim, rotary_dim, vectorized);
  } else {
    ApplyRopeKernel<q_t, cos_t, 256><<<blocks, 256, 0, stream>>>(
        x, cos, sin, out, items, heads, head_dim, rotary_dim, vectorized);
  }
}

template <typename q_t, typename cos_t>
void LaunchApplyRopeCuda(const q_t* q, const q_t* k, const cos_t* cos, const cos_t* sin,
                         q_t* q_out, q_t* k_out, int64_t tokens, int64_t q_heads,
                         int64_t k_heads, int64_t head_dim, int64_t rotary_dim,
                         cudaStream_t stream) {
  if constexpr (!std::is_same_v<q_t, double> && !std::is_same_v<cos_t, double>) {
    constexpr int kElems = RowVecTraits<q_t>::kElems;
    const int64_t half = rotary_dim / 2;
    const int64_t tail = head_dim - rotary_dim;
    const bool vectorized = half % kElems == 0 && head_dim % kElems == 0 && IsAligned16(q) &&
                            IsAligned16(k) && IsAligned16(q_out) && IsAligned16(k_out) &&
                            IsAligned16(cos) && IsAligned16(sin);
    const int64_t work = vectorized ? (half + tail) / kElems : head_dim;
    const int64_t q_items = tokens * q_heads;
    const int64_t k_items = tokens * k_heads;
    if (q_items > 0) {
      LaunchRopeOne<q_t, cos_t>(q, cos, sin, q_out, q_items, q_heads, head_dim, rotary_dim, work,
                                vectorized, stream);
    }
    if (k_items > 0) {
      LaunchRopeOne<q_t, cos_t>(k, cos, sin, k_out, k_items, k_heads, head_dim, rotary_dim, work,
                                vectorized, stream);
    }
  }
}

void CheckRopeTensor(const torch::Tensor& t, const char* name, const torch::Device& device) {
  TORCH_CHECK(t.device() == device, "tinyops.apply_rope: ", name,
              " must be on the same device as q");
  TORCH_CHECK(t.scalar_type() == at::kFloat || t.scalar_type() == at::kHalf ||
                  t.scalar_type() == at::kBFloat16,
              "tinyops.apply_rope: ", name, " has unsupported dtype ", t.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(t.is_contiguous(), "tinyops.apply_rope: ", name, " must be contiguous");
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> ApplyRope(const torch::Tensor& q, const torch::Tensor& k,
                                                   const torch::Tensor& cos,
                                                   const torch::Tensor& sin) {
  TORCH_CHECK(q.is_cpu() || q.is_cuda(),
              "tinyops.apply_rope: expected a CPU or CUDA tensor, got device ", q.device());
  CheckRopeTensor(q, "q", q.device());
  CheckRopeTensor(k, "k", q.device());
  CheckRopeTensor(cos, "cos", q.device());
  CheckRopeTensor(sin, "sin", q.device());
  TORCH_CHECK(q.scalar_type() == k.scalar_type(),
              "tinyops.apply_rope: q and k must have the same dtype");
  TORCH_CHECK(cos.scalar_type() == sin.scalar_type(),
              "tinyops.apply_rope: cos and sin must have the same dtype");
  TORCH_CHECK(q.dim() >= 2, "tinyops.apply_rope: q must have at least 2 dimensions "
                            "(..., heads, head_dim), got ", q.sizes());
  TORCH_CHECK(k.dim() == q.dim(), "tinyops.apply_rope: q and k must have the same rank, got ",
              q.sizes(), " and ", k.sizes());
  const int64_t lead = q.dim() - 2;
  for (int64_t d = 0; d < lead; ++d) {
    TORCH_CHECK(q.size(d) == k.size(d),
                "tinyops.apply_rope: q and k must share leading dimensions, got ", q.sizes(),
                " and ", k.sizes());
  }
  const int64_t head_dim = q.size(-1);
  TORCH_CHECK(head_dim > 0, "tinyops.apply_rope: head dimension must be > 0");
  TORCH_CHECK(head_dim % 2 == 0, "tinyops.apply_rope: head dimension must be even, got ",
              head_dim);
  TORCH_CHECK(k.size(-1) == head_dim, "tinyops.apply_rope: q and k head dimensions must match, got ",
              head_dim, " and ", k.size(-1));
  TORCH_CHECK(cos.dim() == lead + 1,
              "tinyops.apply_rope: cos must have shape q.shape[:-2] + (rotary_dim,), got ",
              cos.sizes());
  TORCH_CHECK(sin.sizes().equals(cos.sizes()),
              "tinyops.apply_rope: sin shape must match cos shape, got ", sin.sizes(), " and ",
              cos.sizes());
  for (int64_t d = 0; d < lead; ++d) {
    TORCH_CHECK(cos.size(d) == q.size(d),
                "tinyops.apply_rope: cos must have shape q.shape[:-2] + (rotary_dim,), got ",
                cos.sizes());
  }
  const int64_t rotary_dim = cos.size(-1);
  TORCH_CHECK(rotary_dim > 0, "tinyops.apply_rope: cos last dim must be > 0");
  TORCH_CHECK(rotary_dim % 2 == 0, "tinyops.apply_rope: cos last dim must be even, got ",
              rotary_dim);
  TORCH_CHECK(rotary_dim <= head_dim,
              "tinyops.apply_rope: cos last dim must be <= head_dim ", head_dim, ", got ",
              rotary_dim);

  torch::Tensor q_out = torch::empty_like(q);
  torch::Tensor k_out = torch::empty_like(k);

  int64_t tokens = 1;
  for (int64_t d = 0; d < lead; ++d) {
    tokens *= q.size(d);
  }
  const int64_t q_heads = q.size(-2);
  const int64_t k_heads = k.size(-2);
  if (tokens == 0) {
    return {q_out, k_out};
  }

  if (q.is_cuda()) {
    const c10::cuda::CUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, q.scalar_type(), "apply_rope_cuda",
                                    [&] {
      using q_scalar_t = scalar_t;
      if constexpr (!std::is_same_v<q_scalar_t, double>) {
        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::kHalf, at::kBFloat16, cos.scalar_type(), "apply_rope_cos_cuda", [&] {
              using cos_scalar_t = scalar_t;
              LaunchApplyRopeCuda<q_scalar_t, cos_scalar_t>(
                  q.data_ptr<q_scalar_t>(), k.data_ptr<q_scalar_t>(),
                  cos.data_ptr<cos_scalar_t>(), sin.data_ptr<cos_scalar_t>(),
                  q_out.data_ptr<q_scalar_t>(), k_out.data_ptr<q_scalar_t>(), tokens, q_heads,
                  k_heads, head_dim, rotary_dim, stream);
            });
      }
    });
    TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
    return {q_out, k_out};
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, q.scalar_type(), "apply_rope_cpu", [&] {
    using q_scalar_t = scalar_t;
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, cos.scalar_type(), "apply_rope_cos_cpu", [&] {
          using cos_scalar_t = scalar_t;
          ApplyRopeCpu<q_scalar_t, cos_scalar_t>(
              q.data_ptr<q_scalar_t>(), k.data_ptr<q_scalar_t>(), cos.data_ptr<cos_scalar_t>(),
              sin.data_ptr<cos_scalar_t>(), q_out.data_ptr<q_scalar_t>(),
              k_out.data_ptr<q_scalar_t>(), tokens, q_heads, k_heads, head_dim, rotary_dim);
        });
  });
  return {q_out, k_out};
}

}  // namespace tinyops
