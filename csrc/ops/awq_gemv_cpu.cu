/*!
 * \file tinyops/ops/awq_gemv_cpu.cu
 * \brief CPU W4A8 AWQ GEMV and fused MoE expert for host-resident experts.
 *
 * Weights are stored transposed relative to the GPU layout so that the 8
 * output channels packed in one int32 word read contiguously over K:
 *
 *   x          (M, K)        float32 / float16 / bfloat16, contiguous
 *   qweight_t  (N / 8, K)    int32, contiguous, AWQ nibble order, zero point 8
 *   scales     (N,)          float32, contiguous (per output channel)
 *
 *   y[m, n] = scales[n] * sum_k x[m, k] * (q[n, k] - 8)
 *
 * ``awq_gemv_cpu`` runs one linear; ``awq_moe_cpu`` fuses
 * gate_up -> SiLU(gate) * up -> down -> weighted scatter-add for a batch of
 * (token, expert) assignments from a multi-expert host weight table. The
 * k-loop reads contiguous int32 words and accumulates 8 output channels per
 * word with SSE2. Work is split over the N / 8 column groups with a small
 * spin-waiting thread pool because the host code of this CUDA extension is not
 * compiled with OpenMP.
 */
#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <torch/types.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define TINYOPS_AWQ_GEMV_SSE2 1
#endif

#include "tinyops/activation.h"
#include "tinyops/awq.h"
#include "tinyops/ops.h"

namespace tinyops {
namespace {

inline void CpuRelax() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#else
  std::this_thread::yield();
#endif
}

class GemvThreadPool {
 public:
  static GemvThreadPool& instance() {
    // Intentionally leaked so detached worker threads outlive static teardown.
    static GemvThreadPool* pool = new GemvThreadPool();
    return *pool;
  }

  void run(int64_t total, const std::function<void(int64_t, int64_t)>& fn) {
    const int max_threads = static_cast<int>(at::get_num_threads());
    if (max_threads <= 1 || total <= 1) {
      fn(0, total);
      return;
    }
    const int n = static_cast<int>(std::min<int64_t>(max_threads, total));
    const int num_workers = n - 1;
    ensure_workers(num_workers);
    const int64_t chunk = (total + n - 1) / n;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      task_ = &fn;
      total_ = total;
      num_active_ = num_workers;
      generation_.fetch_add(1, std::memory_order_release);
    }
    cv_start_.notify_all();
    fn(0, std::min(total, chunk));
    while (finished_.load(std::memory_order_acquire) != num_workers) {
      CpuRelax();
    }
    finished_.store(0, std::memory_order_relaxed);
  }

 private:
  static constexpr int kSpinIters = 30000;

  GemvThreadPool() = default;

  void ensure_workers(int wanted) {
    std::lock_guard<std::mutex> lock(mutex_);
    while (static_cast<int>(workers_.size()) < wanted) {
      const int id = static_cast<int>(workers_.size());
      const uint64_t seen = generation_.load(std::memory_order_acquire);
      workers_.emplace_back([this, id, seen] { worker_loop(id, seen); });
      workers_.back().detach();
    }
  }

  void worker_loop(int id, uint64_t seen) {
    while (true) {
      uint64_t cur = generation_.load(std::memory_order_acquire);
      for (int spins = 0; cur == seen && spins < kSpinIters; ++spins) {
        CpuRelax();
        cur = generation_.load(std::memory_order_acquire);
      }
      if (cur == seen) {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_start_.wait(lock, [&] {
          return generation_.load(std::memory_order_acquire) != seen || stop_.load();
        });
        if (stop_.load()) {
          return;
        }
        cur = generation_.load(std::memory_order_acquire);
      }
      seen = cur;
      const std::function<void(int64_t, int64_t)>* fn = task_;
      const int64_t total = total_;
      const int num_workers = num_active_;
      if (fn != nullptr && id < num_workers) {
        const int n = num_workers + 1;
        const int64_t chunk = (total + n - 1) / n;
        const int64_t begin = chunk * (id + 1);
        const int64_t end = std::min(total, begin + chunk);
        if (begin < end) {
          (*fn)(begin, end);
        }
        finished_.fetch_add(1, std::memory_order_release);
      }
    }
  }

  std::mutex mutex_;
  std::condition_variable cv_start_;
  std::vector<std::thread> workers_;
  const std::function<void(int64_t, int64_t)>* task_ = nullptr;
  int64_t total_ = 0;
  int num_active_ = 0;
  std::atomic<int> finished_{0};
  std::atomic<uint64_t> generation_{0};
  std::atomic<bool> stop_{false};
};

// Dot product of one packed 8-channel group over K: out8[c] = sum_k x[k] * (q[c,k] - 8).
inline void AwqDotGroup8(const int32_t* row, const float* x, int64_t K, float* out8) {
#ifdef TINYOPS_AWQ_GEMV_SSE2
  const __m128i eight = _mm_set1_epi32(8);
  const __m128i mask = _mm_set1_epi8(0x0F);
  const __m128i zero = _mm_setzero_si128();
  __m128 acc_lo = _mm_setzero_ps();
  __m128 acc_hi = _mm_setzero_ps();
  for (int64_t k = 0; k < K; ++k) {
    const uint32_t w = static_cast<uint32_t>(row[k]);
    const __m128 xv = _mm_set1_ps(x[k]);
    // w bytes: b0=(c0,c2), b1=(c4,c6), b2=(c1,c3), b3=(c5,c7) (AWQ nibble order).
    const __m128i v = _mm_cvtsi32_si128(static_cast<int>(w));
    const __m128i lo = _mm_and_si128(v, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
    // u bytes: [c0,c2,c4,c6,c1,c3,c5,c7]; widen to 16-bit words.
    const __m128i words = _mm_unpacklo_epi8(_mm_unpacklo_epi8(lo, hi), zero);
    const __m128i a = _mm_unpacklo_epi16(words, zero);  // c0,c2,c4,c6
    const __m128i b = _mm_unpackhi_epi16(words, zero);  // c1,c3,c5,c7
    const __m128i q_lo = _mm_unpacklo_epi32(a, b);      // c0,c1,c2,c3
    const __m128i q_hi = _mm_unpackhi_epi32(a, b);      // c4,c5,c6,c7
    acc_lo = _mm_add_ps(acc_lo, _mm_mul_ps(xv, _mm_cvtepi32_ps(_mm_sub_epi32(q_lo, eight))));
    acc_hi = _mm_add_ps(acc_hi, _mm_mul_ps(xv, _mm_cvtepi32_ps(_mm_sub_epi32(q_hi, eight))));
  }
  alignas(16) float acc[8];
  _mm_store_ps(acc, acc_lo);
  _mm_store_ps(acc + 4, acc_hi);
  for (int c = 0; c < 8; ++c) {
    out8[c] = acc[c];
  }
#else
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int64_t k = 0; k < K; ++k) {
    const uint32_t w = static_cast<uint32_t>(row[k]);
    const float xv = x[k];
    for (int c = 0; c < 8; ++c) {
      const int shift = AwqNibbleShift(c);
      acc[c] += xv * static_cast<float>(static_cast<int>((w >> shift) & 0xF) - 8);
    }
  }
  for (int c = 0; c < 8; ++c) {
    out8[c] = acc[c];
  }
#endif
}

// Same dot product for the GPU AWQ layout (K, J): q_kj[k * J + j] holds the
// packed 8-channel group j of row k.
inline void AwqDotGroup8Kj(const int32_t* q_kj, int64_t J, int64_t j, const float* x, int64_t K,
                           float* out8) {
#ifdef TINYOPS_AWQ_GEMV_SSE2
  const __m128i eight = _mm_set1_epi32(8);
  const __m128i mask = _mm_set1_epi8(0x0F);
  const __m128i zero = _mm_setzero_si128();
  __m128 acc_lo = _mm_setzero_ps();
  __m128 acc_hi = _mm_setzero_ps();
  const int32_t* col = q_kj + j;
  for (int64_t k = 0; k < K; ++k) {
    const uint32_t w = static_cast<uint32_t>(col[k * J]);
    const __m128 xv = _mm_set1_ps(x[k]);
    const __m128i v = _mm_cvtsi32_si128(static_cast<int>(w));
    const __m128i lo = _mm_and_si128(v, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
    const __m128i words = _mm_unpacklo_epi8(_mm_unpacklo_epi8(lo, hi), zero);
    const __m128i a = _mm_unpacklo_epi16(words, zero);
    const __m128i b = _mm_unpackhi_epi16(words, zero);
    const __m128i q_lo = _mm_unpacklo_epi32(a, b);
    const __m128i q_hi = _mm_unpackhi_epi32(a, b);
    acc_lo = _mm_add_ps(acc_lo, _mm_mul_ps(xv, _mm_cvtepi32_ps(_mm_sub_epi32(q_lo, eight))));
    acc_hi = _mm_add_ps(acc_hi, _mm_mul_ps(xv, _mm_cvtepi32_ps(_mm_sub_epi32(q_hi, eight))));
  }
  alignas(16) float acc[8];
  _mm_store_ps(acc, acc_lo);
  _mm_store_ps(acc + 4, acc_hi);
  for (int c = 0; c < 8; ++c) {
    out8[c] = acc[c];
  }
#else
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int32_t* col = q_kj + j;
  for (int64_t k = 0; k < K; ++k) {
    const uint32_t w = static_cast<uint32_t>(col[k * J]);
    const float xv = x[k];
    for (int c = 0; c < 8; ++c) {
      const int shift = AwqNibbleShift(c);
      acc[c] += xv * static_cast<float>(static_cast<int>((w >> shift) & 0xF) - 8);
    }
  }
  for (int c = 0; c < 8; ++c) {
    out8[c] = acc[c];
  }
#endif
}

template <typename scalar_t>
void AwqGemvCpuImpl(const float* x, const int32_t* qweight_t, const float* scales,
                    scalar_t* y, int64_t M, int64_t K, int64_t J) {
  const int64_t N = J * 8;
  GemvThreadPool::instance().run(J, [&](int64_t j0, int64_t j1) {
    for (int64_t j = j0; j < j1; ++j) {
      const int32_t* row = qweight_t + j * K;
      const float* sc = scales + j * 8;
      for (int64_t m = 0; m < M; ++m) {
        float acc[8];
        AwqDotGroup8(row, x + m * K, K, acc);
        scalar_t* yr = y + m * N + j * 8;
        for (int c = 0; c < 8; ++c) {
          yr[c] = static_cast<scalar_t>(acc[c] * sc[c]);
        }
      }
    }
  });
}

}  // namespace

torch::Tensor AwqGemvCpu(const torch::Tensor& x, const torch::Tensor& qweight_t,
                         const torch::Tensor& scales) {
  TORCH_CHECK(x.is_cpu() && qweight_t.is_cpu() && scales.is_cpu(),
              "tinyops.awq_gemv_cpu: x, qweight_t and scales must be on CPU");
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous(),
              "tinyops.awq_gemv_cpu: x must be a contiguous 2-D (M, K) tensor");
  TORCH_CHECK(qweight_t.dim() == 2 && qweight_t.is_contiguous(),
              "tinyops.awq_gemv_cpu: qweight_t must be a contiguous 2-D (N // 8, K) tensor");
  TORCH_CHECK(qweight_t.scalar_type() == at::kInt,
              "tinyops.awq_gemv_cpu: qweight_t must be int32");
  TORCH_CHECK(scales.dim() == 1 && scales.is_contiguous(),
              "tinyops.awq_gemv_cpu: scales must be a contiguous 1-D (N,) tensor");
  TORCH_CHECK(scales.scalar_type() == at::kFloat,
              "tinyops.awq_gemv_cpu: scales must be float32");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t J = qweight_t.size(0);
  const int64_t N = J * 8;
  TORCH_CHECK(qweight_t.size(1) == K,
              "tinyops.awq_gemv_cpu: qweight_t K (", qweight_t.size(1), ") != x K (", K, ")");
  TORCH_CHECK(scales.size(0) == N,
              "tinyops.awq_gemv_cpu: scales length (", scales.size(0), ") != N (", N, ")");
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.awq_gemv_cpu: x must be float32, float16 or bfloat16, got ",
              x.scalar_type());
  torch::Tensor y = torch::empty({M, N}, x.options());
  if (M == 0 || N == 0) {
    return y;
  }
  torch::Tensor x_float = x.scalar_type() == at::kFloat ? x : x.to(at::kFloat);
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "awq_gemv_cpu",
                                  [&] {
    AwqGemvCpuImpl<scalar_t>(x_float.data_ptr<float>(), qweight_t.data_ptr<int32_t>(),
                             scales.data_ptr<float>(), y.data_ptr<scalar_t>(), M, K, J);
  });
  return y;
}

namespace {

template <typename scalar_t>
void ComputeExpertRow(const float* xq_row, float xs, const int32_t* gu_base, const float* gu_s,
                      const int32_t* dn_base, const float* dn_s, int64_t hidden, int64_t inter,
                      GemvThreadPool& pool, std::vector<float>& gu_buf,
                      std::vector<float>& act_buf, float* out_row) {
  const int64_t j_gu = 2 * inter / 8;
  const int64_t j_dn = hidden / 8;
  pool.run(j_gu, [&](int64_t j0, int64_t j1) {
    for (int64_t j = j0; j < j1; ++j) {
      float acc[8];
      AwqDotGroup8(gu_base + j * hidden, xq_row, hidden, acc);
      for (int c = 0; c < 8; ++c) {
        const float val = acc[c] * (xs * gu_s[j * 8 + c]);
        gu_buf[static_cast<size_t>(j * 8 + c)] = RoundToDtype<scalar_t>(val);
      }
    }
  });
  // SwiGLU with the same rounding and deterministic SiLU as the GPU
  // silu_and_mul_quant kernel, followed by per-token int8 quantization.
  float act_max = 0.0f;
  for (int64_t i = 0; i < inter; ++i) {
    const float g = gu_buf[static_cast<size_t>(i)];
    const float y = SiluMulQuantValueDet<scalar_t>(g, gu_buf[static_cast<size_t>(inter + i)]);
    act_buf[static_cast<size_t>(i)] = y;
    act_max = std::max(act_max, std::fabs(y));
  }
  const float act_s = act_max / 127.0f;
  if (act_s == 0.0f) {
    std::fill(act_buf.begin(), act_buf.end(), 0.0f);
  } else {
    for (int64_t i = 0; i < inter; ++i) {
      const int iv = static_cast<int>(std::nearbyint(act_buf[static_cast<size_t>(i)] / act_s));
      act_buf[static_cast<size_t>(i)] =
          static_cast<float>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
    }
  }
  pool.run(j_dn, [&](int64_t j0, int64_t j1) {
    for (int64_t j = j0; j < j1; ++j) {
      float acc[8];
      AwqDotGroup8(dn_base + j * inter, act_buf.data(), inter, acc);
      for (int c = 0; c < 8; ++c) {
        const float val = acc[c] * (act_s * dn_s[j * 8 + c]);
        out_row[j * 8 + c] = RoundToDtype<scalar_t>(val);
      }
    }
  });
}

template <typename scalar_t>
void QuantizeInputRows(const scalar_t* xp, int64_t T, int64_t hidden, std::vector<float>& xq,
                       std::vector<float>& x_scale) {
  xq.resize(static_cast<size_t>(T * hidden));
  x_scale.resize(static_cast<size_t>(T));
  // Per-token symmetric int8 activation quantization, mirroring the GPU W4A8
  // path (quantize_per_token / moe_permute_quant).
  for (int64_t t = 0; t < T; ++t) {
    const scalar_t* xr = xp + t * hidden;
    float max_abs = 0.0f;
    for (int64_t c = 0; c < hidden; ++c) {
      max_abs = std::max(max_abs, std::fabs(static_cast<float>(xr[c])));
    }
    const float s = max_abs / 127.0f;
    x_scale[static_cast<size_t>(t)] = s;
    float* qr = xq.data() + t * hidden;
    if (s == 0.0f) {
      std::fill(qr, qr + hidden, 0.0f);
    } else {
      for (int64_t c = 0; c < hidden; ++c) {
        const int iv = static_cast<int>(std::nearbyint(static_cast<float>(xr[c]) / s));
        qr[c] = static_cast<float>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
      }
    }
  }
}

template <typename scalar_t>
void AwqMoeCpuAssignImpl(const scalar_t* xp, const int32_t* gu_qw, const float* gu_sc,
                         const int32_t* dn_qw, const float* dn_sc, const void* tok_ptr,
                         bool long_tok, const void* exp_ptr, bool long_exp, int64_t T,
                         int64_t hidden, int64_t inter, int64_t E, int64_t assignments,
                         float* op) {
  const int64_t j_gu = 2 * inter / 8;
  const int64_t j_dn = hidden / 8;
  auto& pool = GemvThreadPool::instance();
  std::vector<float> gu_buf(static_cast<size_t>(2 * inter));
  std::vector<float> act_buf(static_cast<size_t>(inter));
  std::vector<float> xq;
  std::vector<float> x_scale;
  QuantizeInputRows(xp, T, hidden, xq, x_scale);
  for (int64_t a = 0; a < assignments; ++a) {
    const int64_t tok = long_tok ? static_cast<const int64_t*>(tok_ptr)[a]
                                 : static_cast<const int32_t*>(tok_ptr)[a];
    const int64_t e = long_exp ? static_cast<const int64_t*>(exp_ptr)[a]
                               : static_cast<const int32_t*>(exp_ptr)[a];
    TORCH_CHECK(tok >= 0 && tok < T, "tinyops.awq_moe_cpu: token id out of range");
    TORCH_CHECK(e >= 0 && e < E, "tinyops.awq_moe_cpu: expert id out of range");
    ComputeExpertRow<scalar_t>(
        xq.data() + tok * hidden, x_scale[static_cast<size_t>(tok)],
        gu_qw + e * j_gu * hidden, gu_sc + e * (2 * inter), dn_qw + e * j_dn * inter,
        dn_sc + e * hidden, hidden, inter, pool, gu_buf, act_buf, op + a * hidden);
  }
}

void CheckMoeCpuCommon(const torch::Tensor& x, const torch::Tensor& gate_up_qweight_t,
                       const torch::Tensor& gate_up_scales, const torch::Tensor& down_qweight_t,
                       const torch::Tensor& down_scales, const torch::Tensor& token_ids,
                       const torch::Tensor& expert_ids, const char* name) {
  TORCH_CHECK(x.is_cpu() && gate_up_qweight_t.is_cpu() && gate_up_scales.is_cpu() &&
                  down_qweight_t.is_cpu() && down_scales.is_cpu() && token_ids.is_cpu() &&
                  expert_ids.is_cpu(),
              name, ": all tensors must be on CPU");
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), name,
              ": x must be a contiguous 2-D (T, hidden) tensor");
  TORCH_CHECK(gate_up_qweight_t.dim() == 3 && gate_up_qweight_t.is_contiguous() &&
                  gate_up_qweight_t.scalar_type() == at::kInt,
              name, ": gate_up_qweight_t must be a contiguous int32 (E, 2*I/8, hidden) tensor");
  TORCH_CHECK(gate_up_scales.dim() == 2 && gate_up_scales.is_contiguous() &&
                  gate_up_scales.scalar_type() == at::kFloat,
              name, ": gate_up_scales must be a contiguous float32 (E, 2*I) tensor");
  TORCH_CHECK(down_qweight_t.dim() == 3 && down_qweight_t.is_contiguous() &&
                  down_qweight_t.scalar_type() == at::kInt,
              name, ": down_qweight_t must be a contiguous int32 (E, hidden/8, I) tensor");
  TORCH_CHECK(down_scales.dim() == 2 && down_scales.is_contiguous() &&
                  down_scales.scalar_type() == at::kFloat,
              name, ": down_scales must be a contiguous float32 (E, hidden) tensor");
  TORCH_CHECK(token_ids.dim() == 1 && token_ids.is_contiguous() &&
                  (token_ids.scalar_type() == at::kLong || token_ids.scalar_type() == at::kInt),
              name, ": token_ids must be a contiguous 1-D int tensor");
  TORCH_CHECK(expert_ids.dim() == 1 && expert_ids.is_contiguous() &&
                  (expert_ids.scalar_type() == at::kLong || expert_ids.scalar_type() == at::kInt),
              name, ": expert_ids must be a contiguous 1-D int tensor");
  const int64_t hidden = x.size(1);
  const int64_t E = gate_up_qweight_t.size(0);
  const int64_t inter = gate_up_scales.size(1) / 2;
  TORCH_CHECK(gate_up_scales.size(0) == E && gate_up_scales.size(1) % 2 == 0,
              name, ": gate_up_scales shape mismatch");
  TORCH_CHECK(gate_up_qweight_t.size(1) == 2 * inter / 8 &&
                  gate_up_qweight_t.size(2) == hidden,
              name, ": gate_up_qweight_t shape mismatch");
  TORCH_CHECK(down_qweight_t.size(0) == E && down_qweight_t.size(1) == hidden / 8 &&
                  down_qweight_t.size(2) == inter,
              name, ": down_qweight_t shape mismatch");
  TORCH_CHECK(down_scales.size(0) == E && down_scales.size(1) == hidden,
              name, ": down_scales shape mismatch");
  const int64_t assignments = token_ids.numel();
  TORCH_CHECK(expert_ids.numel() == assignments,
              name, ": token_ids and expert_ids must have the same length");
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              name, ": x must be float32, float16 or bfloat16, got ", x.scalar_type());
}

}  // namespace

torch::Tensor AwqMoeCpuAssign(const torch::Tensor& x, const torch::Tensor& gate_up_qweight_t,
                              const torch::Tensor& gate_up_scales,
                              const torch::Tensor& down_qweight_t,
                              const torch::Tensor& down_scales, const torch::Tensor& token_ids,
                              const torch::Tensor& expert_ids) {
  CheckMoeCpuCommon(x, gate_up_qweight_t, gate_up_scales, down_qweight_t, down_scales, token_ids,
                    expert_ids, "tinyops.awq_moe_cpu_assign");
  const int64_t T = x.size(0);
  const int64_t hidden = x.size(1);
  const int64_t E = gate_up_qweight_t.size(0);
  const int64_t inter = gate_up_scales.size(1) / 2;
  const int64_t assignments = token_ids.numel();
  torch::Tensor out = torch::empty({assignments, hidden}, x.options().dtype(at::kFloat));
  if (assignments == 0 || T == 0) {
    return out;
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                  "awq_moe_cpu_assign", [&] {
                                    AwqMoeCpuAssignImpl<scalar_t>(
                                        x.data_ptr<scalar_t>(),
                                        gate_up_qweight_t.data_ptr<int32_t>(),
                                        gate_up_scales.data_ptr<float>(),
                                        down_qweight_t.data_ptr<int32_t>(),
                                        down_scales.data_ptr<float>(), token_ids.data_ptr(),
                                        token_ids.scalar_type() == at::kLong,
                                        expert_ids.data_ptr(),
                                        expert_ids.scalar_type() == at::kLong, T, hidden, inter,
                                        E, assignments, out.data_ptr<float>());
                                  });
  return out;
}

torch::Tensor AwqMoeCpu(const torch::Tensor& x, const torch::Tensor& gate_up_qweight_t,
                        const torch::Tensor& gate_up_scales, const torch::Tensor& down_qweight_t,
                        const torch::Tensor& down_scales, const torch::Tensor& token_ids,
                        const torch::Tensor& expert_ids, const torch::Tensor& weights) {
  CheckMoeCpuCommon(x, gate_up_qweight_t, gate_up_scales, down_qweight_t, down_scales, token_ids,
                    expert_ids, "tinyops.awq_moe_cpu");
  TORCH_CHECK(weights.is_cpu() && weights.dim() == 1 && weights.is_contiguous() &&
                  weights.scalar_type() == at::kFloat,
              "tinyops.awq_moe_cpu: weights must be a contiguous float32 1-D CPU tensor");
  TORCH_CHECK(weights.numel() == token_ids.numel(),
              "tinyops.awq_moe_cpu: token_ids, expert_ids and weights must have the same length");
  const int64_t T = x.size(0);
  const int64_t hidden = x.size(1);
  const int64_t assignments = token_ids.numel();
  torch::Tensor out = torch::zeros({T, hidden}, x.options().dtype(at::kFloat));
  if (assignments == 0 || T == 0) {
    return out;
  }
  torch::Tensor assign = AwqMoeCpuAssign(x, gate_up_qweight_t, gate_up_scales, down_qweight_t,
                                         down_scales, token_ids, expert_ids);
  const float* ap = assign.data_ptr<float>();
  const float* w_ptr = weights.data_ptr<float>();
  float* op = out.data_ptr<float>();
  const bool long_tok = token_ids.scalar_type() == at::kLong;
  const void* tok_ptr = token_ids.data_ptr();
  for (int64_t a = 0; a < assignments; ++a) {
    const int64_t tok = long_tok ? static_cast<const int64_t*>(tok_ptr)[a]
                                 : static_cast<const int32_t*>(tok_ptr)[a];
    TORCH_CHECK(tok >= 0 && tok < T, "tinyops.awq_moe_cpu: token id out of range");
    const float w = w_ptr[a];
    const float* src = ap + a * hidden;
    float* dst = op + tok * hidden;
    for (int64_t h = 0; h < hidden; ++h) {
      dst[h] += w * src[h];
    }
  }
  return out;
}

torch::Tensor AwqMoeHybridCpu(const torch::Tensor& hot_assign, const torch::Tensor& x,
                              const torch::Tensor& gate_up_qweight_t,
                              const torch::Tensor& gate_up_scales,
                              const torch::Tensor& down_qweight_t,
                              const torch::Tensor& down_scales, const torch::Tensor& expert_ids,
                              const torch::Tensor& weights, const torch::Tensor& slot_of_id,
                              const torch::Tensor& hit_counts) {
  TORCH_CHECK(x.is_cpu() && gate_up_qweight_t.is_cpu() && gate_up_scales.is_cpu() &&
                  down_qweight_t.is_cpu() && down_scales.is_cpu() && expert_ids.is_cpu() &&
                  weights.is_cpu() && slot_of_id.is_cpu() && hit_counts.is_cpu() &&
                  hot_assign.is_cpu(),
              "tinyops.awq_moe_hybrid_cpu: all tensors must be on CPU");
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous(),
              "tinyops.awq_moe_hybrid_cpu: x must be a contiguous 2-D (T, hidden) tensor");
  TORCH_CHECK(hot_assign.dim() == 3 && hot_assign.is_contiguous() &&
                  hot_assign.scalar_type() == at::kFloat,
              "tinyops.awq_moe_hybrid_cpu: hot_assign must be a contiguous float32 "
              "(T, top_k, hidden) tensor");
  TORCH_CHECK(gate_up_qweight_t.dim() == 3 && gate_up_qweight_t.is_contiguous() &&
                  gate_up_qweight_t.scalar_type() == at::kInt,
              "tinyops.awq_moe_hybrid_cpu: gate_up_qweight_t must be int32 contiguous");
  TORCH_CHECK(gate_up_scales.dim() == 2 && gate_up_scales.is_contiguous() &&
                  gate_up_scales.scalar_type() == at::kFloat,
              "tinyops.awq_moe_hybrid_cpu: gate_up_scales must be float32 contiguous");
  TORCH_CHECK(down_qweight_t.dim() == 3 && down_qweight_t.is_contiguous() &&
                  down_qweight_t.scalar_type() == at::kInt,
              "tinyops.awq_moe_hybrid_cpu: down_qweight_t must be int32 contiguous");
  TORCH_CHECK(down_scales.dim() == 2 && down_scales.is_contiguous() &&
                  down_scales.scalar_type() == at::kFloat,
              "tinyops.awq_moe_hybrid_cpu: down_scales must be float32 contiguous");
  const int64_t T = x.size(0);
  const int64_t hidden = x.size(1);
  const int64_t E = gate_up_qweight_t.size(0);
  const int64_t inter = gate_up_scales.size(1) / 2;
  const int64_t top_k = hot_assign.size(1);
  TORCH_CHECK(hot_assign.size(0) == T && hot_assign.size(2) == hidden,
              "tinyops.awq_moe_hybrid_cpu: hot_assign shape mismatch");
  TORCH_CHECK(gate_up_scales.size(0) == E && gate_up_scales.size(1) % 2 == 0 &&
                  gate_up_qweight_t.size(1) == 2 * inter / 8 &&
                  gate_up_qweight_t.size(2) == hidden,
              "tinyops.awq_moe_hybrid_cpu: gate_up weight shape mismatch");
  TORCH_CHECK(down_qweight_t.size(0) == E && down_qweight_t.size(1) == hidden / 8 &&
                  down_qweight_t.size(2) == inter && down_scales.size(0) == E &&
                  down_scales.size(1) == hidden,
              "tinyops.awq_moe_hybrid_cpu: down weight shape mismatch");
  TORCH_CHECK(expert_ids.dim() == 2 && expert_ids.is_contiguous() &&
                  expert_ids.size(0) == T && expert_ids.size(1) == top_k &&
                  (expert_ids.scalar_type() == at::kLong || expert_ids.scalar_type() == at::kInt),
              "tinyops.awq_moe_hybrid_cpu: expert_ids must be a contiguous (T, top_k) int tensor");
  TORCH_CHECK(weights.dim() == 2 && weights.is_contiguous() &&
                  weights.scalar_type() == at::kFloat && weights.size(0) == T &&
                  weights.size(1) == top_k,
              "tinyops.awq_moe_hybrid_cpu: weights must be a contiguous float32 (T, top_k) tensor");
  TORCH_CHECK(slot_of_id.dim() == 1 && slot_of_id.is_contiguous() &&
                  slot_of_id.scalar_type() == at::kInt && slot_of_id.size(0) == E,
              "tinyops.awq_moe_hybrid_cpu: slot_of_id must be a contiguous int32 (E,) tensor");
  TORCH_CHECK(hit_counts.dim() == 1 && hit_counts.is_contiguous() &&
                  hit_counts.scalar_type() == at::kLong && hit_counts.size(0) == E,
              "tinyops.awq_moe_hybrid_cpu: hit_counts must be a contiguous int64 (E,) tensor");
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "tinyops.awq_moe_hybrid_cpu: x must be float32, float16 or bfloat16, got ",
              x.scalar_type());
  torch::Tensor out = torch::empty({T, hidden}, x.options());
  if (T == 0 || top_k == 0) {
    return out;
  }
  const int32_t* gu_qw = gate_up_qweight_t.data_ptr<int32_t>();
  const float* gu_sc = gate_up_scales.data_ptr<float>();
  const int32_t* dn_qw = down_qweight_t.data_ptr<int32_t>();
  const float* dn_sc = down_scales.data_ptr<float>();
  const int32_t* slot_p = slot_of_id.data_ptr<int32_t>();
  int64_t* hit_p = hit_counts.data_ptr<int64_t>();
  const float* hot_p = hot_assign.data_ptr<float>();
  const float* w_p = weights.data_ptr<float>();
  const bool long_exp = expert_ids.scalar_type() == at::kLong;
  const void* exp_p = expert_ids.data_ptr();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, x.scalar_type(), "awq_moe_hybrid_cpu", [&] {
        auto& pool = GemvThreadPool::instance();
        std::vector<float> xq;
        std::vector<float> x_scale;
        QuantizeInputRows(x.data_ptr<scalar_t>(), T, hidden, xq, x_scale);
        std::vector<float> gu_buf(static_cast<size_t>(2 * inter));
        std::vector<float> act_buf(static_cast<size_t>(inter));
        std::vector<float> cold_row(static_cast<size_t>(hidden));
        std::vector<float> acc(static_cast<size_t>(hidden));
        const int64_t j_gu = 2 * inter / 8;
        const int64_t j_dn = hidden / 8;
        scalar_t* op = out.data_ptr<scalar_t>();
        for (int64_t t = 0; t < T; ++t) {
          std::fill(acc.begin(), acc.end(), 0.0f);
          const float* xr = xq.data() + t * hidden;
          const float xs = x_scale[static_cast<size_t>(t)];
          for (int64_t k = 0; k < top_k; ++k) {
            const int64_t a = t * top_k + k;
            const int64_t e = long_exp ? static_cast<const int64_t*>(exp_p)[a]
                                       : static_cast<const int32_t*>(exp_p)[a];
            TORCH_CHECK(e >= 0 && e < E, "tinyops.awq_moe_hybrid_cpu: expert id out of range");
            hit_p[e] += 1;
            const float w = w_p[a];
            const float* src;
            if (slot_p[e] >= 0) {
              src = hot_p + a * hidden;
            } else {
              ComputeExpertRow<scalar_t>(
                  xr, xs, gu_qw + e * j_gu * hidden, gu_sc + e * (2 * inter),
                  dn_qw + e * j_dn * inter, dn_sc + e * hidden, hidden, inter, pool, gu_buf,
                  act_buf, cold_row.data());
              src = cold_row.data();
            }
            for (int64_t h = 0; h < hidden; ++h) {
              acc[h] = acc[h] + w * src[h];
            }
          }
          scalar_t* out_row = op + t * hidden;
          for (int64_t h = 0; h < hidden; ++h) {
            out_row[h] = static_cast<scalar_t>(acc[h]);
          }
        }
      });
  return out;
}

void AwqMoeExpertRowKjCpu(const float* xq_row, float xs, int64_t hidden, int64_t inter,
                          const int32_t* gu_qw_kj, const float* gu_sc,
                          const int32_t* dn_qw_kj, const float* dn_sc, float* out_row) {
  const int64_t j_gu = 2 * inter / 8;
  const int64_t j_dn = hidden / 8;
  auto& pool = GemvThreadPool::instance();
  std::vector<float> gu_buf(static_cast<size_t>(2 * inter));
  std::vector<float> act_buf(static_cast<size_t>(inter));
  pool.run(j_gu, [&](int64_t j0, int64_t j1) {
    for (int64_t j = j0; j < j1; ++j) {
      float acc[8];
      AwqDotGroup8Kj(gu_qw_kj, j_gu, j, xq_row, hidden, acc);
      for (int c = 0; c < 8; ++c) {
        const float val = acc[c] * (xs * gu_sc[j * 8 + c]);
        gu_buf[static_cast<size_t>(j * 8 + c)] = RoundToDtype<at::BFloat16>(val);
      }
    }
  });
  float act_max = 0.0f;
  for (int64_t i = 0; i < inter; ++i) {
    const float g = gu_buf[static_cast<size_t>(i)];
    const float y =
        SiluMulQuantValueDet<at::BFloat16>(g, gu_buf[static_cast<size_t>(inter + i)]);
    act_buf[static_cast<size_t>(i)] = y;
    act_max = std::max(act_max, std::fabs(y));
  }
  const float act_s = act_max / 127.0f;
  if (act_s == 0.0f) {
    std::fill(act_buf.begin(), act_buf.end(), 0.0f);
  } else {
    for (int64_t i = 0; i < inter; ++i) {
      const int iv = static_cast<int>(std::nearbyint(act_buf[static_cast<size_t>(i)] / act_s));
      act_buf[static_cast<size_t>(i)] =
          static_cast<float>(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
    }
  }
  pool.run(j_dn, [&](int64_t j0, int64_t j1) {
    for (int64_t j = j0; j < j1; ++j) {
      float acc[8];
      AwqDotGroup8Kj(dn_qw_kj, j_dn, j, act_buf.data(), inter, acc);
      for (int c = 0; c < 8; ++c) {
        const float val = acc[c] * (act_s * dn_sc[j * 8 + c]);
        out_row[j * 8 + c] = RoundToDtype<at::BFloat16>(val);
      }
    }
  });
}

}  // namespace tinyops
