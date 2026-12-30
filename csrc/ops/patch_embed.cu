/*!
 * \file tinyops/ops/patch_embed.cu
 * \brief Vision patch embedding: non-overlapping Conv3d / Conv2d (kernel == stride)
 *        lowered to patch flattening + GEMM + bias.
 */
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include <ATen/Dispatch.h>

#include "tinyops/common.h"
#include "tinyops/convert.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

// ---------------------------------------------------------------------------
// CUDA: im2col for 2-D images with kernel == stride (patch-major output)
// ---------------------------------------------------------------------------
template <typename T>
__global__ void Im2Col2DKernel(const T* __restrict__ img, T* __restrict__ col,
                               int64_t total_patches, int C, int H, int W, int kh, int kw,
                               int out_h, int out_w) {
  const int64_t kK = static_cast<int64_t>(C) * kh * kw;
  const int64_t patches_per_img = static_cast<int64_t>(out_h) * out_w;
  const int64_t img_stride = static_cast<int64_t>(C) * H * W;
  for (int64_t p = blockIdx.x; p < total_patches; p += gridDim.x) {
    const int64_t b = p / patches_per_img;
    const int64_t rem = p - b * patches_per_img;
    const int ph = static_cast<int>(rem / out_w);
    const int pw = static_cast<int>(rem % out_w);
    const T* img_b = img + b * img_stride;
    T* dst = col + p * kK;
    for (int64_t k = threadIdx.x; k < kK; k += blockDim.x) {
      const int c = static_cast<int>(k / (kh * kw));
      const int r = static_cast<int>(k % (kh * kw));
      const int ih = ph * kh + r / kw;
      const int iw = pw * kw + r % kw;
      dst[k] = img_b[(static_cast<int64_t>(c) * H + ih) * W + iw];
    }
  }
}

template <typename T>
struct PatchVec;
template <>
struct PatchVec<float> {
  using Raw = float4;
  static constexpr int kElems = 4;
};
template <>
struct PatchVec<__half> {
  using Raw = uint4;
  static constexpr int kElems = 8;
};
template <>
struct PatchVec<__nv_bfloat16> {
  using Raw = uint4;
  static constexpr int kElems = 8;
};

// Vectorized im2col fast path: copies whole 128-bit chunks of each contiguous
// kernel-row segment instead of scalar elements.
template <typename T>
__global__ void Im2Col2DVecKernel(const T* __restrict__ img, T* __restrict__ col,
                                  int64_t total_patches, int C, int H, int W, int kh, int kw,
                                  int out_h, int out_w) {
  using Raw = typename PatchVec<T>::Raw;
  constexpr int kElems = PatchVec<T>::kElems;
  const int64_t kwv = kw / kElems;
  const int64_t kKv = static_cast<int64_t>(C) * kh * kwv;
  const int64_t patches_per_img = static_cast<int64_t>(out_h) * out_w;
  const int64_t img_stride = static_cast<int64_t>(C) * H * W;
  const int64_t kK = static_cast<int64_t>(C) * kh * kw;
  for (int64_t p = blockIdx.x; p < total_patches; p += gridDim.x) {
    const int64_t b = p / patches_per_img;
    const int64_t rem = p - b * patches_per_img;
    const int ph = static_cast<int>(rem / out_w);
    const int pw = static_cast<int>(rem % out_w);
    const T* img_b = img + b * img_stride;
    Raw* dstv = reinterpret_cast<Raw*>(col + p * kK);
    for (int64_t t = threadIdx.x; t < kKv; t += blockDim.x) {
      const int c = static_cast<int>(t / (kh * kwv));
      const int rem2 = static_cast<int>(t - static_cast<int64_t>(c) * kh * kwv);
      const int r = rem2 / kwv;
      const int q = rem2 - r * kwv;
      const int ih = ph * kh + r;
      const int iw = pw * kw + q * kElems;
      const Raw* srcv =
          reinterpret_cast<const Raw*>(img_b + (static_cast<int64_t>(c) * H + ih) * W + iw);
      dstv[t] = *srcv;
    }
  }
}

template <typename scalar_t>
void LaunchIm2Col2DCuda(const scalar_t* img, scalar_t* col, int64_t total_patches, int64_t C,
                        int64_t H, int64_t W, int64_t kh, int64_t kw, int64_t out_h,
                        int64_t out_w, cudaStream_t stream) {
  constexpr int kElems = PatchVec<scalar_t>::kElems;
  const bool vec = kw % kElems == 0 && W % kElems == 0 && IsAligned16(img) &&
                   IsAligned16(col);
  const int64_t kK = C * kh * kw;
  const int threads = kK <= 64 ? 64 : (kK <= 128 ? 128 : 256);
  const unsigned int blocks =
      static_cast<unsigned int>(total_patches < 65535 ? total_patches : 65535);
  if (vec) {
    Im2Col2DVecKernel<scalar_t><<<blocks, threads, 0, stream>>>(
        img, col, total_patches, static_cast<int>(C), static_cast<int>(H), static_cast<int>(W),
        static_cast<int>(kh), static_cast<int>(kw), static_cast<int>(out_h),
        static_cast<int>(out_w));
  } else {
    Im2Col2DKernel<scalar_t><<<blocks, threads, 0, stream>>>(
        img, col, total_patches, static_cast<int>(C), static_cast<int>(H), static_cast<int>(W),
        static_cast<int>(kh), static_cast<int>(kw), static_cast<int>(out_h),
        static_cast<int>(out_w));
  }
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
}

void CheckCommon(const torch::Tensor& x, const torch::Tensor& weight,
                 const std::optional<torch::Tensor>& bias, int64_t out_features) {
  TORCH_CHECK(x.is_cpu() || x.is_cuda(), "tinyops.patch_embed: expected a CPU or CUDA tensor, got ",
              x.device());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.patch_embed: unsupported dtype ", x.scalar_type(),
              " (expected float32, float16 or bfloat16)");
  TORCH_CHECK(weight.scalar_type() == x.scalar_type(),
              "tinyops.patch_embed: weight dtype ", weight.scalar_type(),
              " must match x dtype ", x.scalar_type());
  TORCH_CHECK(weight.device() == x.device(),
              "tinyops.patch_embed: weight must be on the same device as x");
  TORCH_CHECK(x.is_contiguous(), "tinyops.patch_embed: x must be contiguous");
  TORCH_CHECK(weight.is_contiguous(), "tinyops.patch_embed: weight must be contiguous");
  if (bias.has_value()) {
    TORCH_CHECK(bias->dim() == 1, "tinyops.patch_embed: bias must be 1-D (out,), got ",
                bias->sizes());
    TORCH_CHECK(bias->size(0) == out_features,
                "tinyops.patch_embed: bias length ", bias->size(0),
                " must match weight out features ", out_features);
    TORCH_CHECK(bias->scalar_type() == x.scalar_type(),
                "tinyops.patch_embed: bias dtype ", bias->scalar_type(),
                " must match x dtype ", x.scalar_type());
    TORCH_CHECK(bias->device() == x.device(),
                "tinyops.patch_embed: bias must be on the same device as x");
    TORCH_CHECK(bias->is_contiguous(), "tinyops.patch_embed: bias must be contiguous");
  }
}

}  // namespace

torch::Tensor PatchEmbed(const torch::Tensor& x, const torch::Tensor& weight,
                         const std::optional<torch::Tensor>& bias) {
  TORCH_CHECK(weight.dim() == 2 || weight.dim() == 4 || weight.dim() == 5,
              "tinyops.patch_embed: weight must be 2-D (out, K), 4-D (out, C, kh, kw) or "
              "5-D (out, C, kT, kH, kW), got ",
              weight.sizes());
  const int64_t out_features = weight.size(0);
  CheckCommon(x, weight, bias, out_features);

  // ---- 4-D image input: (B, C, H, W) with 4-D weight (out, C, kh, kw), kernel == stride ----
  if (x.dim() == 4) {
    TORCH_CHECK(weight.dim() == 4,
                "tinyops.patch_embed: 4-D image input requires a 4-D weight "
                "(out, C, kh, kw), got ",
                weight.sizes());
    const int64_t B = x.size(0);
    const int64_t C = x.size(1);
    const int64_t H = x.size(2);
    const int64_t W = x.size(3);
    const int64_t kh = weight.size(2);
    const int64_t kw = weight.size(3);
    TORCH_CHECK(weight.size(1) == C, "tinyops.patch_embed: weight in_channels ",
                weight.size(1), " must match x channels ", C);
    TORCH_CHECK(kh > 0 && kw > 0, "tinyops.patch_embed: kernel size must be positive");
    TORCH_CHECK(H % kh == 0 && W % kw == 0,
                "tinyops.patch_embed: image size (", H, ", ", W,
                ") must be divisible by kernel (", kh, ", ", kw, ")");
    const int64_t out_h = H / kh;
    const int64_t out_w = W / kw;
    const int64_t total_patches = B * out_h * out_w;
    const int64_t K = C * kh * kw;
    torch::Tensor col = torch::empty({total_patches, K}, x.options());
    if (total_patches > 0 && K > 0) {
      if (x.is_cuda()) {
        c10::cuda::CUDAGuard guard(x.device());
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                        "patch_embed_im2col", [&] {
                                          using raw_t = typename DeviceType<scalar_t>::Type;
                                          LaunchIm2Col2DCuda<raw_t>(
                                              reinterpret_cast<const raw_t*>(x.data_ptr<scalar_t>()),
                                              reinterpret_cast<raw_t*>(col.data_ptr<scalar_t>()),
                                              total_patches, C, H, W, kh, kw, out_h, out_w,
                                              stream);
                                        });
      } else {
        const char* src = reinterpret_cast<const char*>(x.data_ptr());
        char* dst = reinterpret_cast<char*>(col.data_ptr());
        const int64_t elem = x.element_size();
        const int64_t img_stride = C * H * W;
        const int64_t patches_per_img = out_h * out_w;
        for (int64_t p = 0; p < total_patches; ++p) {
          const int64_t b = p / patches_per_img;
          const int64_t rem = p - b * patches_per_img;
          const int64_t ph = rem / out_w;
          const int64_t pw = rem % out_w;
          for (int64_t c = 0; c < C; ++c) {
            for (int64_t r = 0; r < kh; ++r) {
              for (int64_t s = 0; s < kw; ++s) {
                const int64_t src_off =
                    b * img_stride + (c * H + ph * kh + r) * W + pw * kw + s;
                const int64_t dst_off = (p * K + (c * kh + r) * kw + s) * elem;
                std::memcpy(dst + dst_off, src + src_off * elem, static_cast<size_t>(elem));
              }
            }
          }
        }
      }
    }
    torch::Tensor y = Linear(col, weight.view({out_features, K}), bias);
    return y.view({B, out_h * out_w, out_features});
  }

  // ---- flattened patches: (N, K) or (N, C, kT, kH, kW) -> (N, out) ----
  TORCH_CHECK(x.dim() == 2 || x.dim() == 5,
              "tinyops.patch_embed: x must be 2-D (N, K), 4-D image (B, C, H, W) or "
              "5-D patches (N, C, kT, kH, kW), got ",
              x.sizes());
  TORCH_CHECK(weight.dim() == 2 || weight.dim() == 5,
              "tinyops.patch_embed: flattened patch input requires a 2-D (out, K) or "
              "5-D (out, C, kT, kH, kW) weight, got ",
              weight.sizes());
  const int64_t N = x.size(0);
  int64_t Kx = 1;
  for (int64_t i = 1; i < x.dim(); ++i) {
    Kx *= x.size(i);
  }
  int64_t Kw = 1;
  for (int64_t i = 1; i < weight.dim(); ++i) {
    Kw *= weight.size(i);
  }
  TORCH_CHECK(Kx == Kw, "tinyops.patch_embed: patch size ", Kx,
              " does not match weight in_features ", Kw);
  if (Kx == 0) {
    torch::Tensor y = torch::zeros({N, out_features}, x.options());
    if (bias.has_value()) {
      y += *bias;
    }
    return y;
  }
  torch::Tensor y = Linear(x.view({N, Kx}), weight.view({out_features, Kx}), bias);
  return y;
}

}  // namespace tinyops
