/*!
 * \file tinyops/ops/moe_fused_gate.cu
 * \brief Fused MoE router gate: scoring + optional correction bias (ranking
 * only) + grouped routing + top-k + optional renormalization / scaling.
 *
 * Supported scoring functions:
 *   softmax       activated = softmax(fp32(scores))
 *   sigmoid       activated = sigmoid(fp32(scores))
 *   sqrtsoftplus  activated = sqrt(softplus(fp32(scores)))
 *
 * Ranking score = activated + bias (the bias never enters the selected weight).
 * Grouped routing (num_expert_group > 1): each group's score is the sum of its
 * top-2 ranking values, the topk_group best groups are kept (ties -> lower
 * group id) and experts of dropped groups are masked out before the top-k.
 * Top-k selects the largest ranking values (ties -> lower expert id); the
 * weight is activated[expert], optionally renormalized to sum to 1 (sum <= 0
 * leaves the weights at 0) and multiplied by routed_scaling_factor.
 *
 * CUDA: one 256-thread block per row (grid-stride over rows), dynamic shared
 * memory holds one float per expert (+ two arrays per group when grouped
 * routing is used); the activated value of a selected expert is recomputed
 * from the logits instead of being stored.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <cuda_runtime.h>

#include "tinyops/awq.h"
#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

constexpr int kScoringSoftmax = 0;
constexpr int kScoringSigmoid = 1;
constexpr int kScoringSqrtSoftplus = 2;

int ParseScoring(const std::string& name) {
  if (name == "softmax") return kScoringSoftmax;
  if (name == "sigmoid") return kScoringSigmoid;
  if (name == "sqrtsoftplus") return kScoringSqrtSoftplus;
  TORCH_CHECK(false, "tinyops.moe_fused_gate: unknown scoring_func '", name,
              "' (expected 'softmax', 'sigmoid' or 'sqrtsoftplus')");
}

int BiasCodeForDtype(at::ScalarType dtype) {
  if (dtype == at::kFloat) return 0;
  if (dtype == at::kHalf) return 1;
  if (dtype == at::kBFloat16) return 2;
  TORCH_CHECK(false, "tinyops.moe_fused_gate: bias must be float32, float16 or bfloat16");
}

template <int kThreads>
__device__ __forceinline__ float BlockReduceMax(float val, float* shared) {
  static_assert(kThreads % 32 == 0 && kThreads <= 1024);
  constexpr int kWarps = kThreads / 32;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    shared[warp] = val;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kWarps) ? shared[lane] : -INFINITY;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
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

template <int kThreads>
__device__ __forceinline__ void BlockReduceArgMax(float val, int idx, float* shared_v,
                                                  int* shared_i, float& out_val, int& out_idx) {
  static_assert(kThreads % 32 == 0 && kThreads <= 1024);
  constexpr int kWarps = kThreads / 32;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, val, offset);
    const int oi = __shfl_down_sync(0xffffffffu, idx, offset);
    if (ov > val || (ov == val && oi < idx)) {
      val = ov;
      idx = oi;
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    shared_v[warp] = val;
    shared_i[warp] = idx;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kWarps) ? shared_v[lane] : -INFINITY;
    int i = (lane < kWarps) ? shared_i[lane] : 0x7fffffff;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, v, offset);
      const int oi = __shfl_down_sync(0xffffffffu, i, offset);
      if (ov > v || (ov == v && oi < i)) {
        v = ov;
        i = oi;
      }
    }
    if (lane == 0) {
      shared_v[0] = v;
      shared_i[0] = i;
    }
  }
  __syncthreads();
  out_val = shared_v[0];
  out_idx = shared_i[0];
  __syncthreads();
}

template <typename scalar_t, int kThreads>
__global__ void MoeFusedGateKernel(const scalar_t* __restrict__ scores,
                                   const void* __restrict__ bias, int bias_code,
                                   float* __restrict__ weights, int32_t* __restrict__ ids,
                                   int64_t rows, int64_t experts, int64_t topk, int scoring,
                                   bool normalize, float scale, int64_t num_groups,
                                   int64_t topk_group) {
  extern __shared__ float smem[];
  float* s_rank = smem;
  float* s_group = smem + experts;
  float* s_keep = s_group + num_groups;
  __shared__ float red_v[kThreads / 32];
  __shared__ int red_i[kThreads / 32];

  const int tid = static_cast<int>(threadIdx.x);
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const scalar_t* sr = scores + row * experts;
    float row_max = 0.0f;
    float inv_sum = 1.0f;
    if (scoring == kScoringSoftmax) {
      float local_max = -INFINITY;
      for (int64_t e = tid; e < experts; e += kThreads) {
        const float v = static_cast<float>(sr[e]);
        if (v > local_max) local_max = v;
      }
      row_max = BlockReduceMax<kThreads>(local_max, red_v);
      float local_sum = 0.0f;
      for (int64_t e = tid; e < experts; e += kThreads) {
        const float v = static_cast<float>(sr[e]);
        local_sum += (v == -INFINITY) ? 0.0f : expf(v - row_max);
      }
      const float total = BlockReduceSum<kThreads>(local_sum, red_v);
      inv_sum = total > 0.0f ? 1.0f / total : 0.0f;
    }

    for (int64_t e = tid; e < experts; e += kThreads) {
      const float v = static_cast<float>(sr[e]);
      float a;
      if (scoring == kScoringSoftmax) {
        a = (v == -INFINITY) ? 0.0f : expf(v - row_max) * inv_sum;
      } else if (scoring == kScoringSigmoid) {
        a = 1.0f / (1.0f + expf(-v));
      } else {
        const float sp = v > 20.0f ? v : log1pf(expf(v));
        a = sqrtf(sp);
      }
      const float b = (bias != nullptr) ? LoadBias1(bias, e, bias_code) : 0.0f;
      s_rank[e] = a + b;
    }
    __syncthreads();

    if (num_groups > 1) {
      if (tid == 0) {
        const int64_t epg = experts / num_groups;
        for (int64_t g = 0; g < num_groups; ++g) {
          float top1 = -INFINITY;
          float top2 = -INFINITY;
          for (int64_t e = g * epg; e < (g + 1) * epg; ++e) {
            const float v = s_rank[e];
            if (v > top1) {
              top2 = top1;
              top1 = v;
            } else if (v > top2) {
              top2 = v;
            }
          }
          s_group[g] = top1 + top2;
          s_keep[g] = 0.0f;
        }
        for (int64_t j = 0; j < topk_group; ++j) {
          int64_t best = -1;
          float best_val = -INFINITY;
          for (int64_t g = 0; g < num_groups; ++g) {
            if (s_keep[g] != 0.0f) continue;
            if (best < 0 || s_group[g] > best_val) {
              best = g;
              best_val = s_group[g];
            }
          }
          s_keep[best] = 1.0f;
        }
        for (int64_t e = 0; e < experts; ++e) {
          if (s_keep[e / epg] == 0.0f) {
            s_rank[e] = -INFINITY;
          }
        }
      }
      __syncthreads();
    }

    for (int64_t j = 0; j < topk; ++j) {
      float best_val = -INFINITY;
      int best_idx = 0x7fffffff;
      for (int64_t e = tid; e < experts; e += kThreads) {
        const float v = s_rank[e];
        const int ei = static_cast<int>(e);
        if (v > best_val || (v == best_val && ei < best_idx)) {
          best_val = v;
          best_idx = ei;
        }
      }
      float gv = -INFINITY;
      int gi = 0;
      BlockReduceArgMax<kThreads>(best_val, best_idx, red_v, red_i, gv, gi);
      if (tid == 0) {
        ids[row * topk + j] = gi;
        const float v = static_cast<float>(sr[gi]);
        float a;
        if (scoring == kScoringSoftmax) {
          a = (v == -INFINITY) ? 0.0f : expf(v - row_max) * inv_sum;
        } else if (scoring == kScoringSigmoid) {
          a = 1.0f / (1.0f + expf(-v));
        } else {
          const float sp = v > 20.0f ? v : log1pf(expf(v));
          a = sqrtf(sp);
        }
        weights[row * topk + j] = a;
        s_rank[gi] = -INFINITY;
      }
      __syncthreads();
    }

    if (tid == 0) {
      if (normalize) {
        float sum = 0.0f;
        for (int64_t j = 0; j < topk; ++j) {
          sum += weights[row * topk + j];
        }
        if (sum > 0.0f) {
          const float inv = 1.0f / sum;
          for (int64_t j = 0; j < topk; ++j) {
            weights[row * topk + j] *= inv;
          }
        }
      }
      if (scale != 1.0f) {
        for (int64_t j = 0; j < topk; ++j) {
          weights[row * topk + j] *= scale;
        }
      }
    }
    __syncthreads();
  }
}

template <typename scalar_t>
void MoeFusedGateCpu(const scalar_t* scores, const void* bias, int bias_code, float* weights,
                     int32_t* ids, int64_t rows, int64_t experts, int64_t topk, int scoring,
                     bool normalize, float scale, int64_t num_groups, int64_t topk_group) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  std::vector<float> act(static_cast<size_t>(experts));
  std::vector<float> rem(static_cast<size_t>(experts));
  std::vector<float> group_score(static_cast<size_t>(num_groups));
  std::vector<uint8_t> keep(static_cast<size_t>(num_groups));
  const int64_t epg = experts / num_groups;
  for (int64_t r = 0; r < rows; ++r) {
    const scalar_t* sr = scores + r * experts;
    if (scoring == kScoringSoftmax) {
      float row_max = neg_inf;
      for (int64_t e = 0; e < experts; ++e) {
        const float v = static_cast<float>(sr[e]);
        if (v > row_max) row_max = v;
      }
      double sum = 0.0;
      for (int64_t e = 0; e < experts; ++e) {
        const float v = static_cast<float>(sr[e]);
        const double p =
            (v == neg_inf) ? 0.0 : std::exp(static_cast<double>(v) - static_cast<double>(row_max));
        act[static_cast<size_t>(e)] = static_cast<float>(p);
        sum += p;
      }
      const double inv_sum = sum > 0.0 ? 1.0 / sum : 0.0;
      for (int64_t e = 0; e < experts; ++e) {
        act[static_cast<size_t>(e)] =
            static_cast<float>(static_cast<double>(act[static_cast<size_t>(e)]) * inv_sum);
      }
    } else if (scoring == kScoringSigmoid) {
      for (int64_t e = 0; e < experts; ++e) {
        const double v = static_cast<double>(static_cast<float>(sr[e]));
        act[static_cast<size_t>(e)] = static_cast<float>(1.0 / (1.0 + std::exp(-v)));
      }
    } else {
      for (int64_t e = 0; e < experts; ++e) {
        const double v = static_cast<double>(static_cast<float>(sr[e]));
        const double sp = v > 20.0 ? v : std::log1p(std::exp(v));
        act[static_cast<size_t>(e)] = static_cast<float>(std::sqrt(sp));
      }
    }
    for (int64_t e = 0; e < experts; ++e) {
      const float b = (bias != nullptr) ? HostLoadBiasValue(bias, e, bias_code) : 0.0f;
      rem[static_cast<size_t>(e)] = act[static_cast<size_t>(e)] + b;
    }
    if (num_groups > 1) {
      for (int64_t g = 0; g < num_groups; ++g) {
        float top1 = neg_inf;
        float top2 = neg_inf;
        for (int64_t e = g * epg; e < (g + 1) * epg; ++e) {
          const float v = rem[static_cast<size_t>(e)];
          if (v > top1) {
            top2 = top1;
            top1 = v;
          } else if (v > top2) {
            top2 = v;
          }
        }
        group_score[static_cast<size_t>(g)] = top1 + top2;
        keep[static_cast<size_t>(g)] = 0;
      }
      for (int64_t j = 0; j < topk_group; ++j) {
        int64_t best = -1;
        float best_val = neg_inf;
        for (int64_t g = 0; g < num_groups; ++g) {
          if (keep[static_cast<size_t>(g)]) continue;
          const float v = group_score[static_cast<size_t>(g)];
          if (best < 0 || v > best_val) {
            best = g;
            best_val = v;
          }
        }
        keep[static_cast<size_t>(best)] = 1;
      }
      for (int64_t e = 0; e < experts; ++e) {
        if (!keep[static_cast<size_t>(e / epg)]) {
          rem[static_cast<size_t>(e)] = neg_inf;
        }
      }
    }
    for (int64_t j = 0; j < topk; ++j) {
      int64_t best = -1;
      float best_val = neg_inf;
      for (int64_t e = 0; e < experts; ++e) {
        const float v = rem[static_cast<size_t>(e)];
        if (best < 0 || v > best_val) {
          best = e;
          best_val = v;
        }
      }
      ids[r * topk + j] = static_cast<int32_t>(best);
      weights[r * topk + j] = act[static_cast<size_t>(best)];
      rem[static_cast<size_t>(best)] = neg_inf;
    }
    if (normalize) {
      float sum = 0.0f;
      for (int64_t j = 0; j < topk; ++j) {
        sum += weights[r * topk + j];
      }
      if (sum > 0.0f) {
        const float inv = 1.0f / sum;
        for (int64_t j = 0; j < topk; ++j) {
          weights[r * topk + j] *= inv;
        }
      }
    }
    if (scale != 1.0f) {
      for (int64_t j = 0; j < topk; ++j) {
        weights[r * topk + j] *= scale;
      }
    }
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> MoeFusedGate(
    const torch::Tensor& scores, int64_t topk, const std::optional<torch::Tensor>& bias,
    const std::string& scoring_func, bool normalize, double routed_scaling_factor,
    int64_t num_expert_group, int64_t topk_group) {
  TORCH_CHECK(scores.dim() >= 1, "tinyops.moe_fused_gate: scores must have at least 1 dim");
  TORCH_CHECK(scores.is_floating_point(), "tinyops.moe_fused_gate: scores must be floating point");
  TORCH_CHECK(scores.scalar_type() == at::kFloat || scores.scalar_type() == at::kHalf ||
                  scores.scalar_type() == at::kBFloat16,
              "tinyops.moe_fused_gate: scores must be float32, float16 or bfloat16");
  TORCH_CHECK(scores.is_contiguous(), "tinyops.moe_fused_gate: scores must be contiguous");
  const int64_t experts = scores.size(-1);
  TORCH_CHECK(experts > 0, "tinyops.moe_fused_gate: experts must be > 0");
  TORCH_CHECK(topk >= 1 && topk <= experts,
              "tinyops.moe_fused_gate: topk must be in [1, experts], got ", topk);
  const int scoring = ParseScoring(scoring_func);
  TORCH_CHECK(num_expert_group >= 1, "tinyops.moe_fused_gate: num_expert_group must be >= 1");
  TORCH_CHECK(experts % num_expert_group == 0,
              "tinyops.moe_fused_gate: experts (", experts, ") must be divisible by num_expert_group (",
              num_expert_group, ")");
  TORCH_CHECK(topk_group >= 1 && topk_group <= num_expert_group,
              "tinyops.moe_fused_gate: topk_group must be in [1, num_expert_group]");
  TORCH_CHECK(std::isfinite(routed_scaling_factor),
              "tinyops.moe_fused_gate: routed_scaling_factor must be finite");

  const void* bias_ptr = nullptr;
  int bias_code = 0;
  if (bias.has_value()) {
    const torch::Tensor& b = *bias;
    TORCH_CHECK(b.dim() == 1 && b.size(0) == experts,
                "tinyops.moe_fused_gate: bias must have shape (experts,)");
    TORCH_CHECK(b.device() == scores.device(), "tinyops.moe_fused_gate: bias must be on scores' device");
    TORCH_CHECK(b.is_contiguous(), "tinyops.moe_fused_gate: bias must be contiguous");
    bias_code = BiasCodeForDtype(b.scalar_type());
    bias_ptr = b.data_ptr();
  }

  const int64_t rows = scores.numel() / experts;
  std::vector<int64_t> out_shape(scores.sizes().begin(), scores.sizes().end() - 1);
  out_shape.push_back(topk);
  auto weights = torch::empty(out_shape, scores.options().dtype(at::kFloat));
  auto ids = torch::empty(out_shape, scores.options().dtype(at::kInt));
  if (rows == 0) {
    return {weights, ids};
  }

  const float scale = static_cast<float>(routed_scaling_factor);
  if (scores.is_cpu()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, scores.scalar_type(), "moe_fused_gate_cpu", [&] {
          MoeFusedGateCpu<scalar_t>(scores.data_ptr<scalar_t>(), bias_ptr, bias_code,
                                    weights.data_ptr<float>(), ids.data_ptr<int32_t>(), rows,
                                    experts, topk, scoring, normalize, scale, num_expert_group,
                                    topk_group);
        });
    return {weights, ids};
  }

  TORCH_CHECK(scores.is_cuda(), "tinyops.moe_fused_gate: scores must be on CPU or CUDA");
  const int64_t shared_floats = experts + (num_expert_group > 1 ? 2 * num_expert_group : 0);
  TORCH_CHECK(shared_floats <= 12288,
              "tinyops.moe_fused_gate: experts + group state exceeds shared memory limit");
  const c10::cuda::CUDAGuard device_guard(scores.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr int kThreads = 256;
  const unsigned int blocks = NumBlocks(rows, 1);
  const size_t smem = static_cast<size_t>(shared_floats) * sizeof(float);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, scores.scalar_type(), "moe_fused_gate_cuda", [&] {
        if constexpr (!std::is_same_v<scalar_t, double>) {
          MoeFusedGateKernel<scalar_t, kThreads><<<blocks, kThreads, smem, stream>>>(
              scores.data_ptr<scalar_t>(), bias_ptr, bias_code, weights.data_ptr<float>(),
              ids.data_ptr<int32_t>(), rows, experts, topk, scoring, normalize, scale,
              num_expert_group, topk_group);
          TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
        }
      });
  return {weights, ids};
}

}  // namespace tinyops
