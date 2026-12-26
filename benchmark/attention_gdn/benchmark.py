"""Benchmark tinyops.attention_gdn against a PyTorch composite on CUDA.

Qwen3.5-style GDN shapes: ``num_heads = num_value_heads = 16``, ``head_dim = 128``.
Prefill: padded ``batch = 1`` with ``seq in {16, 64, 256, 1024}`` compared against
a chunked (chunk = 64) PyTorch reference built from matmuls and triangular solves.
Decode: ``seq = 1`` with a state pool over ``batch in {1, 8, 32, 64}`` compared
against a single-step eager PyTorch recurrent update.

Run with::

    python benchmark/attention_gdn/benchmark.py [--device cuda:0]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parents[1]
for _p in (str(ROOT), str(BENCH_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tinyops  # noqa: E402
from _bench_common import (  # noqa: E402
    DTYPES,
    TOLERANCES,
    bench_ms,
    peak_fp32_tflops,
    peak_memory_bandwidth_gbs,
    plot_bandwidth,
    plot_tflops,
    write_results,
)

NUM_HEADS = 16
NUM_VALUE_HEADS = 16
HEAD_DIM = 128
CHUNK = 64
PREFILL_SEQS = [16, 64, 256, 1024]
DECODE_BATCHES = [1, 8, 32, 64]
# Per token per head: decay (V*K) + S@k (2*V*K) + state update (2*V*K) + S@q (2*V*K).
FLOPS_PER_TOKEN = 7 * NUM_VALUE_HEADS * HEAD_DIM * HEAD_DIM


def torch_chunk_gdn(
    q, k, v, a, b, a_log, dt_bias, scale, use_qk_l2norm=True, l2norm_eps=1e-6,
    initial_state=None,
):
    """Vectorized chunked gated delta rule in fp32 (benchmark baseline)."""
    batch, seq, num_heads, head_dim = q.shape
    num_v_heads = v.shape[2]
    group = num_v_heads // num_heads
    qf = q.float()
    kf = k.float()
    vf = v.float()
    if use_qk_l2norm:
        qf = qf * torch.rsqrt(qf.square().sum(-1, keepdim=True) + l2norm_eps)
        kf = kf * torch.rsqrt(kf.square().sum(-1, keepdim=True) + l2norm_eps)
    qf = qf.repeat_interleave(group, dim=2)
    kf = kf.repeat_interleave(group, dim=2)
    g = -a_log.float().exp().view(1, 1, num_v_heads) * F.softplus(
        a.float() + dt_bias.float().view(1, 1, num_v_heads)
    )
    beta = b.float().sigmoid()
    state = (
        initial_state.float().clone()
        if initial_state is not None
        else torch.zeros(
            batch, num_v_heads, head_dim, head_dim, device=q.device, dtype=torch.float32
        )
    )
    out = torch.empty(batch, seq, num_v_heads, head_dim, device=q.device, dtype=torch.float32)
    eye = torch.eye(CHUNK, device=q.device, dtype=torch.float32)
    for start in range(0, seq, CHUNK):
        end = min(start + CHUNK, seq)
        length = end - start
        qc = qf[:, start:end].permute(0, 2, 1, 3)
        kc = kf[:, start:end].permute(0, 2, 1, 3)
        vc = vf[:, start:end].permute(0, 2, 1, 3)
        gc = g[:, start:end].permute(0, 2, 1)
        bc = beta[:, start:end].permute(0, 2, 1)
        cum = gc.cumsum(-1)
        diff = cum.unsqueeze(-1) - cum.unsqueeze(-2)
        lower = torch.tril(torch.ones(length, length, device=q.device, dtype=torch.bool), -1)
        causal = torch.tril(torch.ones(length, length, device=q.device, dtype=torch.bool), 0)
        dec_strict = torch.where(lower, diff, torch.zeros_like(diff)).exp() * lower
        dec_causal = torch.where(causal, diff, torch.zeros_like(diff)).exp() * causal
        kk = torch.matmul(kc, kc.transpose(-1, -2))
        mat = eye[:length, :length] + kk * dec_strict * bc.unsqueeze(-1)
        w = torch.linalg.solve_triangular(
            mat, kc * (bc * cum.exp()).unsqueeze(-1), upper=False, unitriangular=True
        )
        u = torch.linalg.solve_triangular(
            mat, vc * bc.unsqueeze(-1), upper=False, unitriangular=True
        )
        state_t = state.transpose(-1, -2)
        v_new = u - torch.matmul(w, state_t)
        qk = torch.matmul(qc, kc.transpose(-1, -2))
        o = torch.matmul(qc, state_t) * cum.exp().unsqueeze(-1) + torch.matmul(
            qk * dec_causal, v_new
        )
        out[:, start:end] = o.permute(0, 2, 1, 3) * scale
        cum_last = cum[..., -1]
        v_new_scaled = v_new * (cum_last.unsqueeze(-1) - cum).exp().unsqueeze(-1)
        state = state * cum_last.exp().unsqueeze(-1).unsqueeze(-1) + torch.matmul(
            v_new_scaled.transpose(-1, -2), kc
        )
    return out.to(q.dtype)


def torch_decode_gdn(q, k, v, a, b, a_log, dt_bias, state, scale, use_qk_l2norm=True, l2norm_eps=1e-6):
    """Single-token eager recurrent update in fp32 (decode baseline)."""
    num_v_heads = v.shape[2]
    qf = q.float().squeeze(1)
    kf = k.float().squeeze(1)
    vf = v.float().squeeze(1)
    if use_qk_l2norm:
        qf = qf * torch.rsqrt(qf.square().sum(-1, keepdim=True) + l2norm_eps)
        kf = kf * torch.rsqrt(kf.square().sum(-1, keepdim=True) + l2norm_eps)
    group = num_v_heads // qf.shape[1]
    qf = qf.repeat_interleave(group, dim=1)
    kf = kf.repeat_interleave(group, dim=1)
    g = -a_log.float().exp().view(1, num_v_heads) * F.softplus(
        a.float().squeeze(1) + dt_bias.float().view(1, num_v_heads)
    )
    beta = b.float().squeeze(1).sigmoid()
    h = state * g.exp().unsqueeze(-1).unsqueeze(-1)
    memory = torch.einsum("bhvk,bhk->bhv", h, kf)
    delta = (vf - memory) * beta.unsqueeze(-1)
    h = h + delta.unsqueeze(-1) * kf.unsqueeze(-2)
    out = torch.einsum("bhvk,bhk->bhv", h, qf) * scale
    return out.unsqueeze(1).to(q.dtype), h


def _make_inputs(device, dtype, shape):
    torch.manual_seed(0)
    q = torch.randn((*shape, NUM_HEADS, HEAD_DIM), device=device, dtype=torch.float32).to(dtype)
    k = torch.randn_like(q, dtype=torch.float32).to(dtype)
    v = torch.randn(
        (*shape, NUM_VALUE_HEADS, HEAD_DIM), device=device, dtype=torch.float32
    ).to(dtype)
    a = torch.randn((*shape, NUM_VALUE_HEADS), device=device, dtype=torch.float32).to(dtype)
    b = torch.randn_like(a, dtype=torch.float32).to(dtype)
    a_log = torch.randn(NUM_VALUE_HEADS, device=device, dtype=torch.float32) * 0.5
    dt_bias = torch.randn(NUM_VALUE_HEADS, device=device, dtype=torch.float32).to(dtype)
    return q, k, v, a, b, a_log, dt_bias


def measure_prefill(device: torch.device, dtype: torch.dtype, seq: int) -> dict:
    batch = 1
    q, k, v, a, b, a_log, dt_bias = _make_inputs(device, dtype, (batch, seq))
    initial_state = torch.randn(
        batch, NUM_VALUE_HEADS, HEAD_DIM, HEAD_DIM, device=device, dtype=torch.float32
    ) * 0.05
    output_state = torch.empty_like(initial_state)
    scale = 1.0 / math.sqrt(HEAD_DIM)

    ours, _ = tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias,
        initial_state=initial_state, output_state=output_state,
    )
    ref = torch_chunk_gdn(
        q, k, v, a, b, a_log, dt_bias, scale, initial_state=initial_state
    )
    torch.testing.assert_close(ours, ref, **TOLERANCES[dtype])

    elem = q.element_size()
    tokens = batch * seq
    bytes_moved = (
        tokens * (2 * NUM_HEADS * HEAD_DIM + NUM_VALUE_HEADS * HEAD_DIM + 2 * NUM_VALUE_HEADS)
        * elem
        + tokens * NUM_VALUE_HEADS * HEAD_DIM * elem
        + 2 * batch * NUM_VALUE_HEADS * HEAD_DIM * HEAD_DIM * 4
    )
    flops = tokens * FLOPS_PER_TOKEN
    rep = max(5, min(200, 2000 // seq))
    t_ours = bench_ms(
        lambda: tinyops.attention_gdn(
            q, k, v, a, b, a_log, dt_bias,
            initial_state=initial_state, output_state=output_state,
        ),
        5,
        rep,
    )
    t_torch = bench_ms(
        lambda: torch_chunk_gdn(
            q, k, v, a, b, a_log, dt_bias, scale, initial_state=initial_state
        ),
        3,
        max(2, rep // 4),
    )

    def metrics(t_ms: float) -> tuple[float, float]:
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tf_ours = metrics(t_ours)
    bw_torch, tf_torch = metrics(t_torch)
    return dict(
        seq=seq,
        tokens=tokens,
        numel=tokens,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw_ours,
        tf_ours=tf_ours,
        t_torch=t_torch,
        bw_torch=bw_torch,
        tf_torch=tf_torch,
        speedup=t_torch / t_ours,
    )


def measure_decode(device: torch.device, dtype: torch.dtype, batch: int) -> dict:
    q, k, v, a, b, a_log, dt_bias = _make_inputs(device, dtype, (batch, 1))
    pool = torch.randn(
        batch, NUM_VALUE_HEADS, HEAD_DIM, HEAD_DIM, device=device, dtype=torch.float32
    ) * 0.05
    state_indices = torch.arange(batch, device=device, dtype=torch.int32)
    scale = 1.0 / math.sqrt(HEAD_DIM)

    ours, _ = tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias,
        initial_state=pool.clone(), state_indices=state_indices,
    )
    ref, _ = torch_decode_gdn(q, k, v, a, b, a_log, dt_bias, pool, scale)
    torch.testing.assert_close(ours, ref, **TOLERANCES[dtype])

    elem = q.element_size()
    bytes_moved = (
        batch * (2 * NUM_HEADS * HEAD_DIM + NUM_VALUE_HEADS * HEAD_DIM + 2 * NUM_VALUE_HEADS)
        * elem
        + batch * NUM_VALUE_HEADS * HEAD_DIM * elem
        + 2 * batch * NUM_VALUE_HEADS * HEAD_DIM * HEAD_DIM * 4
    )
    flops = batch * FLOPS_PER_TOKEN
    rep = max(20, min(500, 2000 // batch))
    t_ours = bench_ms(
        lambda: tinyops.attention_gdn(
            q, k, v, a, b, a_log, dt_bias,
            initial_state=pool, state_indices=state_indices,
        ),
        10,
        rep,
    )
    t_torch = bench_ms(
        lambda: torch_decode_gdn(q, k, v, a, b, a_log, dt_bias, pool, scale), 10, rep
    )

    def metrics(t_ms: float) -> tuple[float, float]:
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tf_ours = metrics(t_ours)
    bw_torch, tf_torch = metrics(t_torch)
    return dict(
        batch=batch,
        tokens=batch,
        numel=batch,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw_ours,
        tf_ours=tf_ours,
        t_torch=t_torch,
        bw_torch=bw_torch,
        tf_torch=tf_torch,
        speedup=t_torch / t_ours,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)
    peak_tflops = peak_fp32_tflops(props)
    # The GDN kernels are fp32 SIMT recurrent updates (no Tensor Core), so the
    # FP32 FMA roof applies to every dtype.
    peak_by_dtype = {name: peak_tflops for name, _ in DTYPES}
    peak_labels = {name: "FP32 SIMT FMA" for name, _ in DTYPES}

    prefill_results: dict[str, list[dict]] = {}
    decode_results: dict[str, list[dict]] = {}
    for name, dtype in DTYPES:
        prefill_results[name] = []
        for seq in PREFILL_SEQS:
            r = measure_prefill(device, dtype, seq)
            prefill_results[name].append(r)
            print(
                f"[prefill {name}] seq={seq:>5,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s, {r['tf_ours']:5.2f} TFLOPS = "
                f"{100.0 * r['tf_ours'] / peak_tflops:4.1f}% roof)  "
                f"torch={r['t_torch']:.4f} ms ({r['bw_torch']:7.1f} GB/s)  "
                f"speedup={r['speedup']:.2f}x"
            )
        decode_results[name] = []
        for batch in DECODE_BATCHES:
            r = measure_decode(device, dtype, batch)
            decode_results[name].append(r)
            print(
                f"[decode  {name}] batch={batch:>3,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s, {r['tf_ours']:5.2f} TFLOPS = "
                f"{100.0 * r['tf_ours'] / peak_tflops:4.1f}% roof)  "
                f"torch={r['t_torch']:.4f} ms ({r['bw_torch']:7.1f} GB/s)  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "GDN Prefill (recurrent fused kernel)",
        props,
        peak_bw,
        peak_tflops,
        FLOPS_PER_TOKEN,
        "q/k/v/a/b/out + initial/output state (fp32) read+write",
        prefill_results,
        "seq",
        "seq",
        peak_by_dtype=peak_by_dtype,
        peak_labels=peak_labels,
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "GDN prefill benchmark (heads=16, head_dim=128, batch=1)",
        props,
        prefill_results,
        "tokens",
        "tokens",
        "tinyops.attention_gdn",
        "torch chunked GDN",
    )
    plot_tflops(
        BENCH_DIR / "benchmark_tflops.png",
        "GDN prefill benchmark (heads=16, head_dim=128, batch=1)",
        props,
        prefill_results,
        "tokens",
        "tokens",
        "tinyops.attention_gdn",
        "torch chunked GDN",
        peak_by_dtype=peak_by_dtype,
    )
    write_results(
        BENCH_DIR / "benchmark_results_decode.md",
        "GDN Decode (state pool)",
        props,
        peak_bw,
        peak_tflops,
        FLOPS_PER_TOKEN,
        "q/k/v/a/b/out + state pool read+write (fp32)",
        decode_results,
        "batch",
        "batch",
        peak_by_dtype=peak_by_dtype,
        peak_labels=peak_labels,
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark_decode.png",
        "GDN decode benchmark (heads=16, head_dim=128, seq=1)",
        props,
        decode_results,
        "batch",
        "batch",
        "tinyops.attention_gdn",
        "torch eager recurrent",
    )
    plot_tflops(
        BENCH_DIR / "benchmark_decode_tflops.png",
        "GDN decode benchmark (heads=16, head_dim=128, seq=1)",
        props,
        decode_results,
        "batch",
        "batch",
        "tinyops.attention_gdn",
        "torch eager recurrent",
        peak_by_dtype=peak_by_dtype,
    )
    print(
        f"wrote {BENCH_DIR / 'benchmark.png'}, {BENCH_DIR / 'benchmark_tflops.png'}, "
        f"{BENCH_DIR / 'benchmark_decode.png'}, "
        f"{BENCH_DIR / 'benchmark_decode_tflops.png'} and results tables"
    )


if __name__ == "__main__":
    main()
