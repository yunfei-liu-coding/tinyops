/*!
 * \file tinyops/ops/moe_cache.cu
 * \brief GPU LRU slot cache for host-resident MoE experts.
 *
 * ``moe_cache_remap`` maps a batch of expert ids to GPU slot ids, updates the
 * per-layer LRU cache state in place and records the missing experts that must
 * be fetched. ``moe_cache_fill`` copies those experts from pinned host memory
 * into the GPU slot pool. Both kernels read all dynamic state from device
 * memory, so they can be captured and replayed inside a CUDA graph without any
 * host synchronization.
 *
 * Cache state tensors (all contiguous on the GPU):
 *   expert_slot (E,) int32   expert id -> slot id (-1 when not cached)
 *   slot_expert (S,) int32   slot id -> expert id (-1 when free)
 *   slot_stamp  (S,) int32   last-use clock of each slot
 *   ctl         (4,) int32   [clock, live_slots, job_count, reserved]
 *   job_expert  (S,) int32   missing experts to fetch
 *   job_slot    (S,) int32   destination slots for the fetch
 *   stats       (2,) int64   optional [hits, misses] counters
 */
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <optional>

#include "tinyops/common.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

constexpr int kCacheThreads = 256;
constexpr int kFillUnroll = 4;
constexpr int kFillBlocks = 64;
constexpr int kMaxExperts = 1024;
constexpr uint64_t kPinnedKey = ~uint64_t{0};

__device__ __forceinline__ int64_t ReadId(const void* ptr, int64_t i, bool ids64) {
  return ids64 ? reinterpret_cast<const int64_t*>(ptr)[i]
               : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

__device__ __forceinline__ int BlockRank(bool flag, int* warp_base, int& total) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps = static_cast<int>(blockDim.x) >> 5;
  const unsigned ballot = __ballot_sync(0xffffffffu, flag);
  if (lane == 0) warp_base[warp] = __popc(ballot);
  __syncthreads();
  if (warp == 0) {
    const int v = lane < warps ? warp_base[lane] : 0;
    int incl = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += u;
    }
    if (lane < warps) warp_base[lane] = incl - v;
    if (lane == 31) warp_base[32] = incl;
  }
  __syncthreads();
  total = warp_base[32];
  const int rank = warp_base[warp] + __popc(ballot & ((1u << lane) - 1u));
  __syncthreads();
  return rank;
}

__global__ void __launch_bounds__(kMaxExperts)
RemapKernel(const void* __restrict__ ids_ptr, bool ids64, int64_t n,
            int32_t* __restrict__ expert_slot, int32_t* __restrict__ slot_expert,
            uint32_t* __restrict__ slot_stamp, uint32_t* __restrict__ ctl,
            int32_t* __restrict__ job_expert, int32_t* __restrict__ job_slot,
            int64_t* __restrict__ stats, int32_t* __restrict__ out_slot, int experts, int slots) {
  extern __shared__ __align__(16) unsigned char smem[];
  uint64_t* key = reinterpret_cast<uint64_t*>(smem);
  int32_t* slot_of = reinterpret_cast<int32_t*>(key + experts);
  int32_t* victim = slot_of + experts;
  int32_t* state = victim + experts;
  int32_t* warp_base = state + experts;

  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x);
  const uint32_t clock = ctl[0] + 1u;
  const int live = static_cast<int>(ctl[1]);

  for (int e = tid; e < experts; e += stride) state[e] = 0;
  for (int s = tid; s < live; s += stride) {
    const int se = slot_expert[s];
    key[s] = se < 0 ? 0ULL : ((static_cast<uint64_t>(slot_stamp[s] + 1u) << 32) |
                              static_cast<uint32_t>(s));
  }
  __syncthreads();

  for (int64_t i = tid; i < n; i += stride) {
    const int e = static_cast<int>(ReadId(ids_ptr, i, ids64));
    state[e] = 1;
  }
  __syncthreads();

  bool hit = false;
  bool miss = false;
  int slot = -1;
  if (tid < experts) {
    slot = expert_slot[tid];
    const bool want = state[tid] != 0;
    slot_of[tid] = slot;
    hit = want && slot >= 0;
    miss = want && slot < 0;
    if (hit) {
      key[slot] = kPinnedKey;
      slot_stamp[slot] = clock;
    }
  }
  int hits = 0;
  (void)BlockRank(hit, warp_base, hits);
  int misses = 0;
  const int rank = BlockRank(miss, warp_base, misses);
  const int accepted = min(misses, live - hits);
  if (accepted > 0) {
    if (tid < live && key[tid] != kPinnedKey) {
      const uint64_t k = key[tid];
      int r = 0;
      for (int j = 0; j < live; ++j) r += key[j] < k ? 1 : 0;
      if (r < accepted) victim[r] = tid;
    }
    __syncthreads();
    if (tid < experts && miss && rank < accepted) {
      const int v = victim[rank];
      const int old = slot_expert[v];
      if (old >= 0) {
        expert_slot[old] = -1;
        slot_of[old] = -1;
      }
      expert_slot[tid] = v;
      slot_expert[v] = tid;
      slot_stamp[v] = clock;
      job_slot[rank] = v;
      job_expert[rank] = tid;
      slot_of[tid] = v;
    }
  }
  __syncthreads();

  for (int64_t i = tid; i < n; i += stride) {
    const int e = static_cast<int>(ReadId(ids_ptr, i, ids64));
    out_slot[i] = slot_of[e];
  }
  if (tid == 0) {
    ctl[0] = clock;
    ctl[2] = static_cast<uint32_t>(accepted);
    if (stats != nullptr) {
      stats[0] += hits;
      stats[1] += accepted;
    }
  }
}

struct FillPlane {
  const void* src;
  void* dst;
  size_t stride;
};

__device__ __forceinline__ void CopyPlane(const FillPlane& pl, size_t jobs,
                                          const int32_t* __restrict__ job_expert,
                                          const int32_t* __restrict__ job_slot) {
  const size_t tid = threadIdx.x;
  const bool vec_ok = ((pl.stride & 15u) == 0) &&
                      ((reinterpret_cast<uintptr_t>(pl.src) & 15u) == 0) &&
                      ((reinterpret_cast<uintptr_t>(pl.dst) & 15u) == 0);
  if (vec_ok) {
    const size_t vec = pl.stride >> 4;
    constexpr size_t kChunk = static_cast<size_t>(kCacheThreads) * kFillUnroll;
    const size_t chunks = (vec + kChunk - 1) / kChunk;
    const size_t items = chunks * jobs;
    for (size_t it = blockIdx.x; it < items; it += gridDim.x) {
      const size_t job = it / chunks;
      const size_t v0 = (it - job * chunks) * kChunk + tid;
      const size_t e = static_cast<size_t>(job_expert[job]);
      const size_t s = static_cast<size_t>(job_slot[job]);
      const uint4* src = reinterpret_cast<const uint4*>(
          static_cast<const char*>(pl.src) + e * pl.stride);
      uint4* dst = reinterpret_cast<uint4*>(static_cast<char*>(pl.dst) + s * pl.stride);
      uint4 r[kFillUnroll];
#pragma unroll
      for (int u = 0; u < kFillUnroll; ++u) {
        const size_t v = v0 + static_cast<size_t>(u) * kCacheThreads;
        if (v < vec) r[u] = __ldcs(src + v);
      }
#pragma unroll
      for (int u = 0; u < kFillUnroll; ++u) {
        const size_t v = v0 + static_cast<size_t>(u) * kCacheThreads;
        if (v < vec) dst[v] = r[u];
      }
    }
  } else {
    for (size_t job = blockIdx.x; job < jobs; job += gridDim.x) {
      const size_t e = static_cast<size_t>(job_expert[job]);
      const size_t s = static_cast<size_t>(job_slot[job]);
      const char* src = static_cast<const char*>(pl.src) + e * pl.stride;
      char* dst = static_cast<char*>(pl.dst) + s * pl.stride;
      for (size_t b = tid; b < pl.stride; b += blockDim.x) dst[b] = src[b];
    }
  }
}

__global__ void __launch_bounds__(kCacheThreads)
FillKernel(FillPlane gu_q, FillPlane gu_s, FillPlane dn_q, FillPlane dn_s,
           const int32_t* __restrict__ job_expert, const int32_t* __restrict__ job_slot,
           const uint32_t* __restrict__ ctl, int plane_mask) {
  const size_t jobs = ctl[2];
  if (jobs == 0) return;
  if (plane_mask & 1) {
    CopyPlane(gu_q, jobs, job_expert, job_slot);
    CopyPlane(gu_s, jobs, job_expert, job_slot);
  }
  if (plane_mask & 2) {
    CopyPlane(dn_q, jobs, job_expert, job_slot);
    CopyPlane(dn_s, jobs, job_expert, job_slot);
  }
}

void CheckGpuContiguous(const torch::Tensor& t, const char* name, c10::ScalarType dtype,
                        int64_t dim, const torch::Device& device) {
  TORCH_CHECK(t.is_cuda() && t.device() == device, "tinyops.moe_cache: ", name,
              " must be on the same CUDA device");
  TORCH_CHECK(t.scalar_type() == dtype, "tinyops.moe_cache: ", name, " has wrong dtype");
  TORCH_CHECK(t.dim() == dim, "tinyops.moe_cache: ", name, " must be ", dim, "-D");
  TORCH_CHECK(t.is_contiguous(), "tinyops.moe_cache: ", name, " must be contiguous");
}

}  // namespace

torch::Tensor MoeCacheRemap(const torch::Tensor& ids, const torch::Tensor& expert_slot,
                            const torch::Tensor& slot_expert, const torch::Tensor& slot_stamp,
                            const torch::Tensor& ctl, const torch::Tensor& job_expert,
                            const torch::Tensor& job_slot,
                            const std::optional<torch::Tensor>& stats) {
  TORCH_CHECK(ids.is_cuda(), "tinyops.moe_cache_remap: ids must be a CUDA tensor");
  const torch::Device device = ids.device();
  c10::cuda::CUDAGuard guard(device);
  TORCH_CHECK(ids.dim() == 1 && ids.is_contiguous(), "tinyops.moe_cache_remap: ids must be 1-D");
  const bool ids64 = ids.scalar_type() == at::kLong;
  TORCH_CHECK(ids64 || ids.scalar_type() == at::kInt,
              "tinyops.moe_cache_remap: ids must be int32 or int64");
  CheckGpuContiguous(expert_slot, "expert_slot", at::kInt, 1, device);
  CheckGpuContiguous(slot_expert, "slot_expert", at::kInt, 1, device);
  CheckGpuContiguous(slot_stamp, "slot_stamp", at::kInt, 1, device);
  CheckGpuContiguous(ctl, "ctl", at::kInt, 1, device);
  CheckGpuContiguous(job_expert, "job_expert", at::kInt, 1, device);
  CheckGpuContiguous(job_slot, "job_slot", at::kInt, 1, device);
  const int64_t experts = expert_slot.size(0);
  const int64_t slots = slot_expert.size(0);
  TORCH_CHECK(experts > 0 && experts <= kMaxExperts, "tinyops.moe_cache_remap: experts out of range");
  TORCH_CHECK(slots > 0 && slots <= experts, "tinyops.moe_cache_remap: slots out of range");
  TORCH_CHECK(slot_stamp.size(0) == slots, "tinyops.moe_cache_remap: slot_stamp size mismatch");
  TORCH_CHECK(ctl.size(0) == 4, "tinyops.moe_cache_remap: ctl must have 4 elements");
  TORCH_CHECK(job_expert.size(0) >= slots && job_slot.size(0) >= slots,
              "tinyops.moe_cache_remap: job arrays must have at least slots elements");
  TORCH_CHECK(ids.numel() <= slots,
              "tinyops.moe_cache_remap: batch size (", ids.numel(), ") exceeds slots (", slots, ")");
  int64_t* stats_ptr = nullptr;
  if (stats.has_value()) {
    const torch::Tensor& st = *stats;
    CheckGpuContiguous(st, "stats", at::kLong, 1, device);
    TORCH_CHECK(st.size(0) >= 2, "tinyops.moe_cache_remap: stats must have at least 2 elements");
    stats_ptr = st.data_ptr<int64_t>();
  }
  torch::Tensor out = torch::empty({ids.numel()}, ids.options().dtype(at::kInt));
  if (ids.numel() == 0) return out;

  const int threads = static_cast<int>(((experts + 31) / 32) * 32);
  const size_t smem = static_cast<size_t>(experts) * (sizeof(uint64_t) + 3 * sizeof(int32_t)) +
                      33 * sizeof(int32_t);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  RemapKernel<<<1, threads, smem, stream>>>(
      ids.data_ptr(), ids64, ids.numel(), expert_slot.data_ptr<int32_t>(),
      slot_expert.data_ptr<int32_t>(), reinterpret_cast<uint32_t*>(slot_stamp.data_ptr<int32_t>()),
      reinterpret_cast<uint32_t*>(ctl.data_ptr<int32_t>()), job_expert.data_ptr<int32_t>(),
      job_slot.data_ptr<int32_t>(), stats_ptr, out.data_ptr<int32_t>(),
      static_cast<int>(experts), static_cast<int>(slots));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void MoeCacheFill(const torch::Tensor& host_gate_up_qweight,
                  const torch::Tensor& host_gate_up_scales,
                  const torch::Tensor& host_down_qweight, const torch::Tensor& host_down_scales,
                  const torch::Tensor& gate_up_qweight, const torch::Tensor& gate_up_scales,
                  const torch::Tensor& down_qweight, const torch::Tensor& down_scales,
                  const torch::Tensor& job_expert, const torch::Tensor& job_slot,
                  const torch::Tensor& ctl, int64_t plane_mask) {
  TORCH_CHECK(host_gate_up_qweight.device().is_cpu() && host_gate_up_qweight.is_contiguous() &&
                  host_gate_up_qweight.scalar_type() == at::kInt &&
                  host_gate_up_qweight.dim() == 3,
              "tinyops.moe_cache_fill: host_gate_up_qweight must be contiguous CPU int32 3-D");
  TORCH_CHECK(host_gate_up_qweight.is_pinned(),
              "tinyops.moe_cache_fill: host_gate_up_qweight must be pinned memory");
  TORCH_CHECK(host_gate_up_scales.device().is_cpu() && host_gate_up_scales.is_contiguous() &&
                  host_gate_up_scales.scalar_type() == at::kFloat &&
                  host_gate_up_scales.dim() == 2 && host_gate_up_scales.is_pinned(),
              "tinyops.moe_cache_fill: host_gate_up_scales must be contiguous pinned float32 2-D");
  TORCH_CHECK(host_down_qweight.device().is_cpu() && host_down_qweight.is_contiguous() &&
                  host_down_qweight.scalar_type() == at::kInt && host_down_qweight.dim() == 3 &&
                  host_down_qweight.is_pinned(),
              "tinyops.moe_cache_fill: host_down_qweight must be contiguous pinned int32 3-D");
  TORCH_CHECK(host_down_scales.device().is_cpu() && host_down_scales.is_contiguous() &&
                  host_down_scales.scalar_type() == at::kFloat && host_down_scales.dim() == 2 &&
                  host_down_scales.is_pinned(),
              "tinyops.moe_cache_fill: host_down_scales must be contiguous pinned float32 2-D");
  TORCH_CHECK(gate_up_qweight.is_cuda(), "tinyops.moe_cache_fill: gate_up_qweight must be CUDA");
  const torch::Device device = gate_up_qweight.device();
  CheckGpuContiguous(gate_up_qweight, "gate_up_qweight", at::kInt, 3, device);
  CheckGpuContiguous(gate_up_scales, "gate_up_scales", at::kFloat, 3, device);
  CheckGpuContiguous(down_qweight, "down_qweight", at::kInt, 3, device);
  CheckGpuContiguous(down_scales, "down_scales", at::kFloat, 3, device);
  CheckGpuContiguous(job_expert, "job_expert", at::kInt, 1, device);
  CheckGpuContiguous(job_slot, "job_slot", at::kInt, 1, device);
  CheckGpuContiguous(ctl, "ctl", at::kInt, 1, device);
  const int64_t experts = host_gate_up_qweight.size(0);
  const int64_t hidden = host_gate_up_qweight.size(1);
  const int64_t gu_words = host_gate_up_qweight.size(2);
  const int64_t inter = host_down_qweight.size(1);
  const int64_t dn_words = host_down_qweight.size(2);
  const int64_t slots = gate_up_qweight.size(0);
  TORCH_CHECK(experts > 0 && hidden > 0 && gu_words > 0 && inter > 0 && dn_words > 0,
              "tinyops.moe_cache_fill: invalid host weight shapes");
  TORCH_CHECK(host_gate_up_scales.size(0) == experts && host_gate_up_scales.size(1) == gu_words * 8,
              "tinyops.moe_cache_fill: host_gate_up_scales shape mismatch");
  TORCH_CHECK(host_down_qweight.size(0) == experts && host_down_qweight.size(1) == inter &&
                  host_down_qweight.size(2) == dn_words,
              "tinyops.moe_cache_fill: host_down_qweight shape mismatch");
  TORCH_CHECK(host_down_scales.size(0) == experts && host_down_scales.size(1) == dn_words * 8,
              "tinyops.moe_cache_fill: host_down_scales shape mismatch");
  TORCH_CHECK(gate_up_qweight.size(0) == slots && gate_up_qweight.size(1) == hidden &&
                  gate_up_qweight.size(2) == gu_words,
              "tinyops.moe_cache_fill: gate_up_qweight shape mismatch");
  TORCH_CHECK(gate_up_scales.size(0) == slots && gate_up_scales.size(1) == 1 &&
                  gate_up_scales.size(2) == gu_words * 8,
              "tinyops.moe_cache_fill: gate_up_scales shape mismatch");
  TORCH_CHECK(down_qweight.size(0) == slots && down_qweight.size(1) == inter &&
                  down_qweight.size(2) == dn_words,
              "tinyops.moe_cache_fill: down_qweight shape mismatch");
  TORCH_CHECK(down_scales.size(0) == slots && down_scales.size(1) == 1 &&
                  down_scales.size(2) == dn_words * 8,
              "tinyops.moe_cache_fill: down_scales shape mismatch");
  TORCH_CHECK(ctl.size(0) == 4, "tinyops.moe_cache_fill: ctl must have 4 elements");
  TORCH_CHECK(job_expert.size(0) >= slots && job_slot.size(0) >= slots,
              "tinyops.moe_cache_fill: job arrays must have at least slots elements");
  TORCH_CHECK(plane_mask >= 1 && plane_mask <= 3,
              "tinyops.moe_cache_fill: plane_mask must be 1 (gate_up), 2 (down) or 3 (both)");

  c10::cuda::CUDAGuard guard(device);
  FillPlane gu_q{host_gate_up_qweight.data_ptr(), gate_up_qweight.data_ptr(),
                 static_cast<size_t>(hidden * gu_words) * sizeof(int32_t)};
  FillPlane gu_s{host_gate_up_scales.data_ptr(), gate_up_scales.data_ptr(),
                 static_cast<size_t>(gu_words * 8) * sizeof(float)};
  FillPlane dn_q{host_down_qweight.data_ptr(), down_qweight.data_ptr(),
                 static_cast<size_t>(inter * dn_words) * sizeof(int32_t)};
  FillPlane dn_s{host_down_scales.data_ptr(), down_scales.data_ptr(),
                 static_cast<size_t>(dn_words * 8) * sizeof(float)};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  FillKernel<<<kFillBlocks, kCacheThreads, 0, stream>>>(
      gu_q, gu_s, dn_q, dn_s, job_expert.data_ptr<int32_t>(), job_slot.data_ptr<int32_t>(),
      reinterpret_cast<const uint32_t*>(ctl.data_ptr<int32_t>()), static_cast<int>(plane_mask));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace tinyops
