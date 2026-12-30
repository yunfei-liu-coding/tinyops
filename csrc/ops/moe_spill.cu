/*!
 * \file tinyops/ops/moe_spill.cu
 * \brief Spill MoE: asynchronous CPU evaluation of off-card experts with a
 * GPU ring/merge handshake over pinned host memory.
 *
 * The GPU ring kernel classifies top-k assignments against the resident slot
 * table, masks miss assignments out of the GPU grouped GEMM (dummy slot 0,
 * weight 0) and streams the token activations to pinned host memory before
 * signalling a persistent CPU worker thread (system-scope bell). The CPU
 * worker evaluates the off-card experts from the pinned host weights with
 * ``AwqMoeExpertRowKjCpu`` and writes the weighted per-token result back to
 * pinned memory. The GPU merge kernel spins on the done bell and adds the CPU
 * contribution to the GPU MoE output. Both kernels are CUDA-graph capturable;
 * all host buffers are persistent and reset by the kernels themselves.
 */
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define TINYOPS_CPU_PAUSE() _mm_pause()
#else
#define TINYOPS_CPU_PAUSE() std::this_thread::yield()
#endif

#include "tinyops/common.h"
#include "tinyops/ops.h"
#include "tinyops/row_norm.h"

namespace tinyops {
namespace {

constexpr int kRingThreads = 512;
constexpr int kFinalizeThreads = 256;
constexpr uint32_t kTicketMask = 0x3FFFFFFFu;

__device__ __forceinline__ uint32_t bell_load_acquire_sys(const uint32_t* ptr) {
  uint32_t val = 0u;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ void bell_store_release_sys(uint32_t* ptr, uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void sys_store_relaxed_i32(int32_t* ptr, int32_t val) {
  asm volatile("st.relaxed.sys.global.s32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void sys_store_relaxed_u32(uint32_t* ptr, uint32_t val) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void sys_store_relaxed_f32(float* ptr, float val) {
  asm volatile("st.relaxed.sys.global.f32 [%0], %1;" ::"l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ float sys_load_relaxed_f32(const float* ptr) {
  float val = 0.0f;
  asm volatile("ld.relaxed.sys.global.f32 %0, [%1];" : "=f"(val) : "l"(ptr) : "memory");
  return val;
}

struct RingArgs {
  const int32_t* ids;
  const uint16_t* x_bf16;
  const float* weights;
  const int32_t* slot_table;
  int32_t* mapped_out;
  float* weights_out;
  int32_t* ids_host;
  float* x_host;
  float* w_host;
  uint32_t* bell;
  int32_t* seq_dev;
  int32_t* ticket_dev;
  int32_t* pending_dev;
  int64_t* stats;
  int32_t layer;
  int32_t rows;
  int32_t topk;
  int32_t experts;
  int64_t hidden;
};

__global__ void __launch_bounds__(kRingThreads)
SpillRingKernel(RingArgs a) {
  const int tid = static_cast<int>(threadIdx.x);
  const int total_pairs = a.rows * a.topk;
  __shared__ int sh_miss;
  __shared__ uint32_t sh_ticket;
  if (tid == 0) sh_miss = 0;
  __syncthreads();
  for (int i = tid; i < total_pairs; i += kRingThreads) {
    const int32_t e = a.ids[i];
    const bool valid = (e >= 0 && e < a.experts);
    const int32_t slot = valid ? a.slot_table[e] : -1;
    const bool miss = slot < 0;
    if (miss) atomicAdd(&sh_miss, 1);
    a.mapped_out[i] = miss ? 0 : slot;
    a.weights_out[i] = miss ? -1.0f : a.weights[i];
  }
  __syncthreads();
  if (tid == 0 && sh_miss > 0 && a.stats != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(a.stats + 1),
              static_cast<unsigned long long>(sh_miss));
  }
  if (sh_miss == 0) {
    if (tid == 0) *a.pending_dev = 0;
    return;
  }
  if (tid == 0) {
    uint32_t seq = (static_cast<uint32_t>(*a.seq_dev) + 1u) & kTicketMask;
    if (seq == 0u) seq = 1u;
    *a.seq_dev = static_cast<int32_t>(seq);
    *a.ticket_dev = static_cast<int32_t>(seq);
    *a.pending_dev = 1;
    sh_ticket = seq;
  }
  __syncthreads();
  for (int i = tid; i < total_pairs; i += kRingThreads) {
    const int32_t e = a.ids[i];
    const bool valid = (e >= 0 && e < a.experts);
    const int32_t slot = valid ? a.slot_table[e] : -1;
    sys_store_relaxed_i32(a.ids_host + i, slot < 0 ? e : -1);
    sys_store_relaxed_f32(a.w_host + i, a.weights[i]);
  }
  const int64_t total = static_cast<int64_t>(a.rows) * a.hidden;
  for (int64_t i = tid; i < total; i += kRingThreads) {
    const float v = __uint_as_float(static_cast<uint32_t>(a.x_bf16[i]) << 16);
    sys_store_relaxed_f32(a.x_host + i, v);
  }
  __threadfence_system();
  __syncthreads();
  if (tid == 0) {
    sys_store_relaxed_u32(&a.bell[2], static_cast<uint32_t>(a.layer));
    sys_store_relaxed_u32(&a.bell[3], static_cast<uint32_t>(a.rows));
    sys_store_relaxed_u32(&a.bell[4], static_cast<uint32_t>(a.topk));
    __threadfence_system();
    bell_store_release_sys(&a.bell[0], sh_ticket);
  }
}

template <typename T, int kThreads>
__global__ void __launch_bounds__(kThreads)
SpillMoeFinalizeKernel(const T* __restrict__ down, const float* __restrict__ weights,
                       const float* __restrict__ orig_weights,
                       const float* __restrict__ assign_host, const T* __restrict__ shared,
                       const T* __restrict__ x, const T* __restrict__ gate_w,
                       T* __restrict__ out, uint32_t* bell,
                       const int32_t* __restrict__ pending_dev,
                       const int32_t* __restrict__ ticket_dev, int64_t H, int64_t topk) {
  __shared__ float red[kThreads / 32];
  const int64_t t = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t h = static_cast<int64_t>(blockIdx.y) * kThreads + tid;
  const int32_t pending = __ldcg(pending_dev);
  const uint32_t ticket = static_cast<uint32_t>(__ldcg(ticket_dev));
  if (pending != 0) {
    if (tid == 0) {
      while (bell_load_acquire_sys(&bell[1]) != ticket) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
      }
    }
    __syncthreads();
  }
  const T* xr = x + t * H;
  const T* sr = shared + t * H;
  const float* wr = weights + t * topk;
  const float* wo = orig_weights + t * topk;
  T* orow = out + t * H;
  float dot = 0.0f;
  for (int64_t i = tid; i < H; i += kThreads) {
    dot += static_cast<float>(xr[i]) * static_cast<float>(gate_w[i]);
  }
  const float total = BlockReduceSum<kThreads>(dot, red);
  const float gate = 1.0f / (1.0f + expf(-total));
  if (h < H) {
    float acc = 0.0f;
    for (int64_t j = 0; j < topk; ++j) {
      const float w_gpu = wr[j];
      float w;
      float d;
      if (w_gpu < 0.0f) {
        w = wo[j];
        d = sys_load_relaxed_f32(assign_host + (t * topk + j) * H + h);
      } else {
        w = w_gpu;
        d = static_cast<float>(down[(t * topk + j) * H + h]);
      }
      acc += w * d;
    }
    const T routed = static_cast<T>(acc);
    const T shared_g = static_cast<T>(static_cast<float>(sr[h]) * gate);
    orow[h] = static_cast<T>(static_cast<float>(routed) + static_cast<float>(shared_g));
  }
}

// ---------------------------------------------------------------------------
// Host-side registry + worker
// ---------------------------------------------------------------------------
struct SpillLayerCtx {
  const int32_t* gu_qw = nullptr;
  const float* gu_sc = nullptr;
  const int32_t* dn_qw = nullptr;
  const float* dn_sc = nullptr;
  int32_t* ids_host = nullptr;
  float* x_host = nullptr;
  float* w_host = nullptr;
  float* assign_host = nullptr;
  int64_t hidden = 0;
  int64_t inter = 0;
  int64_t topk = 0;
  int64_t max_rows = 0;
};

std::mutex g_ctx_mutex;
std::vector<std::unique_ptr<SpillLayerCtx>> g_ctxs;

uint32_t* g_bell = nullptr;         // pinned host: [0]=ring, [1]=done, [2..4]=meta
int32_t* g_seq_dev = nullptr;       // device int32
int32_t* g_ticket_dev = nullptr;    // device int32
int32_t* g_pending_dev = nullptr;   // device int32
bool g_globals_ready = false;
bool g_worker_started = false;

void EnsureSpillGlobals() {
  if (g_globals_ready) return;
  uint32_t* bell = nullptr;
  TINYOPS_CHECK_CUDA_ERROR(cudaHostAlloc(reinterpret_cast<void**>(&bell), 64,
                                         cudaHostAllocMapped));
  std::memset(bell, 0, 64);
  int32_t* seq = nullptr;
  TINYOPS_CHECK_CUDA_ERROR(cudaMalloc(&seq, 3 * sizeof(int32_t)));
  TINYOPS_CHECK_CUDA_ERROR(cudaMemset(seq, 0, 3 * sizeof(int32_t)));
  g_bell = bell;
  g_seq_dev = seq;
  g_ticket_dev = seq + 1;
  g_pending_dev = seq + 2;
  g_globals_ready = true;
}

void SpillWorkerLoop() {
  uint32_t last_ticket = 0u;
  std::vector<float> xq;
  std::vector<float> x_scale;
  for (;;) {
    uint32_t ticket = 0u;
    for (;;) {
      ticket = *reinterpret_cast<volatile uint32_t*>(g_bell);
      if (ticket != last_ticket) break;
      TINYOPS_CPU_PAUSE();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const int64_t layer = static_cast<int64_t>(*reinterpret_cast<volatile uint32_t*>(g_bell + 2));
    const int64_t rows = static_cast<int64_t>(*reinterpret_cast<volatile uint32_t*>(g_bell + 3));
    const int64_t topk = static_cast<int64_t>(*reinterpret_cast<volatile uint32_t*>(g_bell + 4));
    try {
      SpillLayerCtx ctx;
      {
        std::lock_guard<std::mutex> lock(g_ctx_mutex);
        if (layer >= 0 && layer < static_cast<int64_t>(g_ctxs.size())) {
          ctx = *g_ctxs[static_cast<size_t>(layer)];
        }
      }
      if (ctx.hidden > 0 && rows > 0 && rows <= ctx.max_rows && topk == ctx.topk) {
        const int64_t hidden = ctx.hidden;
        const int64_t inter = ctx.inter;
        const int64_t j_gu = 2 * inter / 8;
        const int64_t j_dn = hidden / 8;
        xq.resize(static_cast<size_t>(rows * hidden));
        x_scale.resize(static_cast<size_t>(rows));
        for (int64_t t = 0; t < rows; ++t) {
          const float* xr = ctx.x_host + t * hidden;
          float amax = 0.0f;
          for (int64_t c = 0; c < hidden; ++c) amax = std::max(amax, std::fabs(xr[c]));
          const float s = amax / 127.0f;
          x_scale[static_cast<size_t>(t)] = s;
          float* qr = xq.data() + t * hidden;
          if (s == 0.0f) {
            std::fill(qr, qr + hidden, 0.0f);
          } else {
            for (int64_t c = 0; c < hidden; ++c) {
              const int iv = static_cast<int>(std::nearbyint(xr[c] / s));
              qr[c] = static_cast<float>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
            }
          }
        }
        const int64_t pairs = rows * topk;
        for (int64_t a = 0; a < pairs; ++a) {
          const int32_t e = ctx.ids_host[a];
          if (e < 0) continue;
          const int64_t t = a / topk;
          const float* qr = xq.data() + t * hidden;
          const float xs = x_scale[static_cast<size_t>(t)];
          AwqMoeExpertRowKjCpu(
              qr, xs, hidden, inter, ctx.gu_qw + static_cast<int64_t>(e) * hidden * j_gu,
              ctx.gu_sc + static_cast<int64_t>(e) * (2 * inter),
              ctx.dn_qw + static_cast<int64_t>(e) * inter * j_dn,
              ctx.dn_sc + static_cast<int64_t>(e) * hidden, ctx.assign_host + a * hidden);
        }
      }
    } catch (...) {
      // Never leave the GPU spinning on the done bell.
    }
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile uint32_t*>(g_bell + 1) = ticket;
    last_ticket = ticket;
  }
}

SpillLayerCtx LookupCtx(int64_t token, const char* name) {
  std::lock_guard<std::mutex> lock(g_ctx_mutex);
  TORCH_CHECK(token >= 0 && token < static_cast<int64_t>(g_ctxs.size()), name,
              ": unknown spill layer token ", token);
  return *g_ctxs[static_cast<size_t>(token)];
}

}  // namespace

int64_t SpillMoeRegister(const torch::Tensor& host_gate_up_qweight,
                         const torch::Tensor& host_gate_up_scales,
                         const torch::Tensor& host_down_qweight,
                         const torch::Tensor& host_down_scales,
                         const torch::Tensor& ids_host, const torch::Tensor& x_host,
                         const torch::Tensor& w_host, const torch::Tensor& assign_host,
                         int64_t hidden, int64_t inter, int64_t topk, int64_t max_rows) {
  TORCH_CHECK(host_gate_up_qweight.is_cpu() && host_gate_up_qweight.is_pinned() &&
                  host_gate_up_qweight.scalar_type() == at::kInt && host_gate_up_qweight.is_contiguous(),
              "tinyops.spill_moe_register: host_gate_up_qweight must be pinned contiguous int32");
  TORCH_CHECK(host_gate_up_scales.is_cpu() && host_gate_up_scales.is_pinned() &&
                  host_gate_up_scales.scalar_type() == at::kFloat && host_gate_up_scales.is_contiguous(),
              "tinyops.spill_moe_register: host_gate_up_scales must be pinned contiguous float32");
  TORCH_CHECK(host_down_qweight.is_cpu() && host_down_qweight.is_pinned() &&
                  host_down_qweight.scalar_type() == at::kInt && host_down_qweight.is_contiguous(),
              "tinyops.spill_moe_register: host_down_qweight must be pinned contiguous int32");
  TORCH_CHECK(host_down_scales.is_cpu() && host_down_scales.is_pinned() &&
                  host_down_scales.scalar_type() == at::kFloat && host_down_scales.is_contiguous(),
              "tinyops.spill_moe_register: host_down_scales must be pinned contiguous float32");
  TORCH_CHECK(ids_host.is_cpu() && ids_host.is_pinned() && ids_host.scalar_type() == at::kInt &&
                  ids_host.is_contiguous() && ids_host.numel() >= max_rows * topk,
              "tinyops.spill_moe_register: ids_host workspace invalid");
  TORCH_CHECK(x_host.is_cpu() && x_host.is_pinned() && x_host.scalar_type() == at::kFloat &&
                  x_host.is_contiguous() && x_host.numel() >= max_rows * hidden,
              "tinyops.spill_moe_register: x_host workspace invalid");
  TORCH_CHECK(w_host.is_cpu() && w_host.is_pinned() && w_host.scalar_type() == at::kFloat &&
                  w_host.is_contiguous() && w_host.numel() >= max_rows * topk,
              "tinyops.spill_moe_register: w_host workspace invalid");
  TORCH_CHECK(assign_host.is_cpu() && assign_host.is_pinned() &&
                  assign_host.scalar_type() == at::kFloat && assign_host.is_contiguous() &&
                  assign_host.numel() >= max_rows * topk * hidden,
              "tinyops.spill_moe_register: assign_host workspace invalid");
  TORCH_CHECK(hidden > 0 && inter > 0 && topk > 0 && max_rows > 0 &&
                  hidden % 8 == 0 && inter % 8 == 0,
              "tinyops.spill_moe_register: invalid dimensions");
  EnsureSpillGlobals();
  auto ctx = std::make_unique<SpillLayerCtx>();
  ctx->gu_qw = host_gate_up_qweight.data_ptr<int32_t>();
  ctx->gu_sc = host_gate_up_scales.data_ptr<float>();
  ctx->dn_qw = host_down_qweight.data_ptr<int32_t>();
  ctx->dn_sc = host_down_scales.data_ptr<float>();
  ctx->ids_host = ids_host.data_ptr<int32_t>();
  ctx->x_host = x_host.data_ptr<float>();
  ctx->w_host = w_host.data_ptr<float>();
  ctx->assign_host = assign_host.data_ptr<float>();
  ctx->hidden = hidden;
  ctx->inter = inter;
  ctx->topk = topk;
  ctx->max_rows = max_rows;
  std::lock_guard<std::mutex> lock(g_ctx_mutex);
  const int64_t token = static_cast<int64_t>(g_ctxs.size());
  g_ctxs.push_back(std::move(ctx));
  if (!g_worker_started) {
    std::thread(SpillWorkerLoop).detach();
    g_worker_started = true;
  }
  return token;
}

void SpillMoeRing(int64_t token, const torch::Tensor& ids, const torch::Tensor& x,
                  const torch::Tensor& weights, const torch::Tensor& slot_table,
                  const torch::Tensor& mapped_out, const torch::Tensor& weights_out,
                  const torch::Tensor& stats) {
  const SpillLayerCtx ctx = LookupCtx(token, "tinyops.spill_moe_ring");
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == at::kInt && ids.is_contiguous() &&
                  ids.dim() == 2,
              "tinyops.spill_moe_ring: ids must be contiguous int32 (T, topk) CUDA");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() &&
                  x.dim() == 2 && x.size(1) == ctx.hidden,
              "tinyops.spill_moe_ring: x must be contiguous bf16 (T, hidden) CUDA");
  TORCH_CHECK(weights.is_cuda() && weights.scalar_type() == at::kFloat &&
                  weights.is_contiguous() && weights.dim() == 2 &&
                  weights.sizes() == ids.sizes(),
              "tinyops.spill_moe_ring: weights must be contiguous float32 (T, topk) CUDA");
  TORCH_CHECK(slot_table.is_cuda() && slot_table.scalar_type() == at::kInt &&
                  slot_table.is_contiguous() && slot_table.dim() == 1,
              "tinyops.spill_moe_ring: slot_table must be contiguous int32 (E,) CUDA");
  TORCH_CHECK(mapped_out.is_cuda() && mapped_out.scalar_type() == at::kInt &&
                  mapped_out.is_contiguous() && mapped_out.numel() >= ids.numel(),
              "tinyops.spill_moe_ring: mapped_out buffer invalid");
  TORCH_CHECK(weights_out.is_cuda() && weights_out.scalar_type() == at::kFloat &&
                  weights_out.is_contiguous() && weights_out.numel() >= ids.numel(),
              "tinyops.spill_moe_ring: weights_out buffer invalid");
  const int64_t rows = ids.size(0);
  const int64_t topk = ids.size(1);
  TORCH_CHECK(rows >= 1 && rows <= ctx.max_rows && topk == ctx.topk,
              "tinyops.spill_moe_ring: rows/topk out of range");
  const torch::Device device = ids.device();
  TORCH_CHECK(x.device() == device && weights.device() == device &&
                  slot_table.device() == device && mapped_out.device() == device &&
                  weights_out.device() == device,
              "tinyops.spill_moe_ring: device mismatch");
  const bool has_stats = stats.defined() && stats.numel() > 0;
  TORCH_CHECK(!has_stats || (stats.is_cuda() && stats.scalar_type() == at::kLong &&
                             stats.is_contiguous() && stats.numel() >= 2 &&
                             stats.device() == device),
              "tinyops.spill_moe_ring: stats must be contiguous int64 (>=2,) CUDA");
  const c10::cuda::CUDAGuard guard(device);
  RingArgs args{};
  args.ids = ids.data_ptr<int32_t>();
  args.x_bf16 = reinterpret_cast<const uint16_t*>(x.data_ptr());
  args.weights = weights.data_ptr<float>();
  args.slot_table = slot_table.data_ptr<int32_t>();
  args.mapped_out = mapped_out.data_ptr<int32_t>();
  args.weights_out = weights_out.data_ptr<float>();
  args.ids_host = ctx.ids_host;
  args.x_host = ctx.x_host;
  args.w_host = ctx.w_host;
  args.bell = g_bell;
  args.seq_dev = g_seq_dev;
  args.ticket_dev = g_ticket_dev;
  args.pending_dev = g_pending_dev;
  args.stats = has_stats ? stats.data_ptr<int64_t>() : nullptr;
  args.layer = static_cast<int32_t>(token);
  args.rows = static_cast<int32_t>(rows);
  args.topk = static_cast<int32_t>(topk);
  args.experts = static_cast<int32_t>(slot_table.size(0));
  args.hidden = ctx.hidden;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  SpillRingKernel<<<1, kRingThreads, 0, stream>>>(args);
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
}

torch::Tensor SpillMoeFinalize(const torch::Tensor& down, const torch::Tensor& weights,
                               const torch::Tensor& orig_weights, const torch::Tensor& shared,
                               const torch::Tensor& x, const torch::Tensor& gate_w,
                               int64_t token, int64_t topk, int64_t num_tokens) {
  const SpillLayerCtx ctx = LookupCtx(token, "tinyops.spill_moe_finalize");
  TORCH_CHECK(down.is_cuda() && down.is_contiguous() && down.dim() == 2 &&
                  down.size(1) == ctx.hidden && down.size(0) == num_tokens * topk,
              "tinyops.spill_moe_finalize: down must be contiguous (num_tokens*topk, H) CUDA");
  TORCH_CHECK(weights.is_cuda() && weights.scalar_type() == at::kFloat &&
                  weights.is_contiguous() && weights.numel() >= num_tokens * topk,
              "tinyops.spill_moe_finalize: weights buffer invalid");
  TORCH_CHECK(orig_weights.is_cuda() && orig_weights.scalar_type() == at::kFloat &&
                  orig_weights.is_contiguous() && orig_weights.numel() >= num_tokens * topk,
              "tinyops.spill_moe_finalize: orig_weights invalid");
  TORCH_CHECK(shared.is_cuda() && shared.is_contiguous() && shared.dim() == 2 &&
                  shared.size(0) == num_tokens && shared.size(1) == ctx.hidden,
              "tinyops.spill_moe_finalize: shared must be contiguous (T, H) CUDA");
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 && x.size(0) == num_tokens &&
                  x.size(1) == ctx.hidden,
              "tinyops.spill_moe_finalize: x must be contiguous (T, H) CUDA");
  TORCH_CHECK(gate_w.is_cuda() && gate_w.is_contiguous() && gate_w.dim() == 1 &&
                  gate_w.size(0) == ctx.hidden,
              "tinyops.spill_moe_finalize: gate_w must be contiguous (H,) CUDA");
  TORCH_CHECK(num_tokens >= 1 && num_tokens <= ctx.max_rows && topk == ctx.topk,
              "tinyops.spill_moe_finalize: rows/topk out of range");
  TORCH_CHECK(shared.scalar_type() == down.scalar_type() &&
                  x.scalar_type() == down.scalar_type() && gate_w.scalar_type() == down.scalar_type(),
              "tinyops.spill_moe_finalize: dtype mismatch");
  const c10::cuda::CUDAGuard guard(down.device());
  torch::Tensor out = torch::empty_like(x);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned>(num_tokens),
                  static_cast<unsigned>((ctx.hidden + kFinalizeThreads - 1) / kFinalizeThreads));
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, down.scalar_type(), "spill_moe_finalize_cuda", [&] {
        if constexpr (!std::is_same_v<scalar_t, double>) {
          SpillMoeFinalizeKernel<scalar_t, kFinalizeThreads>
              <<<grid, kFinalizeThreads, 0, stream>>>(
                  down.data_ptr<scalar_t>(), weights.data_ptr<float>(),
                  orig_weights.data_ptr<float>(), ctx.assign_host,
                  shared.data_ptr<scalar_t>(), x.data_ptr<scalar_t>(),
                  gate_w.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), g_bell, g_pending_dev,
                  g_ticket_dev, ctx.hidden, topk);
        }
      });
  TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError());
  return out;
}

}  // namespace tinyops
