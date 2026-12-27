"""Benchmark tinyops.fused_qk_gemma_rmsnorm_rope_gate against a torch baseline.

Qwen4 fused QK path: ``num_q_heads=16`` (+ gate), ``num_kv_heads=4``,
``head_dim=128``, partial NeoX RoPE ``rotary_dim=64``, cos/sin cache 4096.
Tokens are swept from 64 to 1024 against an unfused torch composition.

Run with::

    python benchmark/fused_qwen4/benchmark.py [--device cuda:0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parents[1]
for _p in (str(ROOT), str(BENCH_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tinyops  # noqa: E402
from _bench_common import (  # noqa: E402
    DTYPES,
    bench_ms,
    peak_fp32_tflops,
    peak_memory_bandwidth_gbs,
    plot_bandwidth,
    write_results,
)

NQ = 16
NK = 4
DIM = 128
ROT = 64
CAP = 4096
TOKENS = [64, 256, 1024]
TOL = {
    torch.float32: 1e-4,
    torch.float16: 3e-3,
    torch.bfloat16: 2e-2,
}


def _ref(q_gate, k, qw, kw, cs, positions, eps, nq, nk, dim, rot, axis_map):
    dtype = q_gate.dtype
    tokens = q_gate.shape[0]
    half = rot // 2

    def rnd(x):
        return x if dtype == torch.float32 else x.to(dtype).float()

    def norm_rope(x, w):
        nf = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = rnd(x * nf * (1.0 + w.float()))
        out = normed.clone()
        x1 = normed[..., :half]
        x2 = normed[..., half:rot]
        out[..., :half] = rnd(rnd(x1 * c) - rnd(x2 * s))
        out[..., half:rot] = rnd(rnd(x2 * c) + rnd(x1 * s))
        return out.to(dtype)

    amap = axis_map.long()
    j = torch.arange(half, device=q_gate.device)
    pos = positions if positions.dim() == 2 else positions.unsqueeze(0).expand(3, -1)
    cos = torch.empty(tokens, half, device=q_gate.device)
    sin = torch.empty(tokens, half, device=q_gate.device)
    for a in range(3):
        m = amap == a
        cos[:, m] = cs[pos[a]][:, j[m]]
        sin[:, m] = cs[pos[a]][:, half + j[m]]
    c = rnd(cos).unsqueeze(1)
    s = rnd(sin).unsqueeze(1)
    qg = q_gate.view(tokens, nq, 2 * dim).float()
    q_out = norm_rope(qg[..., :dim], qw)
    gate_out = qg[..., dim:].to(dtype)
    k_out = norm_rope(k.view(tokens, nk, dim).float(), kw)
    return q_out.reshape(tokens, nq * dim), k_out.reshape(tokens, nk * dim), gate_out


def measure(device, dtype, tokens):
    torch.manual_seed(0)
    q_gate = torch.randn(tokens, NQ * 2 * DIM, device=device, dtype=dtype)
    k = torch.randn(tokens, NK * DIM, device=device, dtype=dtype)
    qw = torch.randn(DIM, device=device, dtype=dtype)
    kw = torch.randn(DIM, device=device, dtype=dtype)
    cs = torch.randn(CAP, ROT, device=device)
    positions = torch.randint(0, CAP, (tokens,), device=device, dtype=torch.int64)
    axis_map = torch.randint(0, 3, (ROT // 2,), device=device, dtype=torch.int32)

    def fn_ours():
        return tinyops.fused_qk_gemma_rmsnorm_rope_gate(
            q_gate, k, qw, kw, cs, positions, 1e-6, NQ, NK, DIM, ROT, True, axis_map
        )

    def fn_ref():
        return _ref(q_gate, k, qw, kw, cs, positions, 1e-6, NQ, NK, DIM, ROT, axis_map)

    out = fn_ours()
    ref = fn_ref()
    num = sum((a.float() - b.float()).pow(2).sum() for a, b in zip(out, ref))
    den = sum(b.float().pow(2).sum() for b in ref)
    rel_l2 = float(torch.sqrt(num / den.clamp_min(1e-6)))
    assert rel_l2 < TOL[dtype], f"rel_l2={rel_l2:.5f}"

    es = q_gate.element_size()
    bytes_moved = (
        tokens * (NQ * 2 * DIM + NK * DIM) * es  # q_gate + k read
        + tokens * (NQ * DIM + NK * DIM + NQ * DIM) * es  # q_out + k_out + gate_out write
        + tokens * (NQ + NK) * ROT * 4  # cos/sin cache reads
        + (NQ + 1) * DIM * es
    )
    flops = tokens * (NQ + NK) * DIM * 6
    rep = max(2, min(20, 200_000 // max(tokens, 1)))
    t_ours = bench_ms(fn_ours, 3, rep)
    t_ref = bench_ms(fn_ref, 3, rep)

    def bw(t_ms):
        return bytes_moved / (t_ms * 1e-3) / 1e9

    def tf(t_ms):
        return flops / (t_ms * 1e-3) / 1e12

    return dict(
        n=tokens,
        numel=tokens * (NQ + NK) * DIM,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw(t_ours),
        tf_ours=tf(t_ours),
        t_torch=t_ref,
        bw_torch=bw(t_ref),
        tf_torch=tf(t_ref),
        speedup=t_ref / t_ours,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)
    peak_tflops = peak_fp32_tflops(props)

    results = {}
    for name, dtype in DTYPES:
        results[name] = []
        for tokens in TOKENS:
            r = measure(device, dtype, tokens)
            results[name].append(r)
            print(
                f"[{name}] tokens={tokens:>4,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:6.1f} GB/s)  torch={r['t_torch']:.4f} ms "
                f"({r['bw_torch']:6.1f} GB/s)  speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "fused_qk_gemma_rmsnorm_rope_gate (nq=16, nkv=4, D=128, rot=64, gate=True)",
        props,
        peak_bw,
        peak_tflops,
        6,
        "q_gate/k read + q_out/k_out/gate_out write + cos/sin cache reads "
        "(baseline: unfused torch norm + M-RoPE + gate split)",
        results,
        "n",
        "tokens",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "fused_qk_gemma_rmsnorm_rope_gate (nq=16, nkv=4, D=128, rot=64)",
        props,
        results,
        "n",
        "tokens",
        "tinyops.fused_qk_gemma_rmsnorm_rope_gate",
        "unfused torch baseline",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
