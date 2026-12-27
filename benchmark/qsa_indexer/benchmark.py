"""Benchmark tinyops.qsa_index_q_norm_rope_store against an unfused torch baseline.

Qwen4 QSA indexer shape: ``num_q_heads=16`` (+1 raw key head), ``head_dim=128``,
partial M-RoPE ``rotary_dim=64``, cos/sin cache capacity 4096. Tokens are swept
from a small prefill chunk (64) to a large chunk (1024).

Run with::

    python benchmark/qsa_indexer/benchmark.py [--device cuda:0]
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
DIM = 128
ROT = 64
CAP = 4096
TOKENS = [64, 256, 1024]
TOL = {
    torch.float32: dict(rtol=1e-4, atol=1e-4),
    torch.float16: dict(rtol=3e-3, atol=3e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=2e-2),
}


def _ref(qk, positions, cs, axis, weight, loc, ks, rp, nq, rot, eps):
    dtype = qk.dtype
    tokens = qk.shape[0]
    dim = weight.shape[0]
    half = rot // 2

    def rnd(x):
        return x if dtype == torch.float32 else x.to(dtype).float()

    qk3 = qk.view(tokens, nq + 1, dim).float()
    x = qk3[:, :nq]
    nf = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = rnd(x * nf * (1.0 + weight.float()))
    pos3 = positions if positions.dim() == 2 else positions.unsqueeze(0).expand(3, -1)
    amap = axis.long()
    j = torch.arange(half, device=qk.device)
    cos = torch.empty(tokens, half, device=qk.device)
    sin = torch.empty(tokens, half, device=qk.device)
    for a in range(3):
        m = amap == a
        cos[:, m] = cs[pos3[a]][:, j[m]]
        sin[:, m] = cs[pos3[a]][:, half + j[m]]
    c = rnd(cos).unsqueeze(1)
    s = rnd(sin).unsqueeze(1)
    out = normed.clone()
    x1 = normed[..., :half]
    x2 = normed[..., half:rot]
    out[..., :half] = rnd(rnd(x1 * c) - rnd(x2 * s))
    out[..., half:rot] = rnd(rnd(x2 * c) + rnd(x1 * s))
    ks.index_copy_(0, loc, qk.view(tokens, nq + 1, dim)[:, nq])
    rp.index_copy_(0, loc, pos3.T.contiguous())
    return out.to(dtype)


def measure(device, dtype, tokens):
    torch.manual_seed(0)
    qk = torch.randn(tokens, (NQ + 1) * DIM, device=device, dtype=dtype)
    positions = torch.randint(0, CAP, (3, tokens), device=device, dtype=torch.int64)
    cs = torch.randn(CAP, ROT, device=device)
    axis = torch.randint(0, 3, (ROT // 2,), device=device, dtype=torch.int32)
    weight = torch.randn(DIM, device=device, dtype=dtype)
    loc = torch.arange(tokens, device=device, dtype=torch.int64)
    ks = torch.empty(tokens, DIM, device=device, dtype=dtype)
    rp = torch.empty(tokens, 3, device=device, dtype=torch.int64)

    def fn_ours():
        return tinyops.qsa_index_q_norm_rope_store(
            qk, positions, cs, axis, weight, loc, ks, rp, NQ, ROT, 1e-6
        )

    def fn_ref():
        return _ref(qk, positions, cs, axis, weight, loc, ks, rp, NQ, ROT, 1e-6)

    out = fn_ours()
    ref = fn_ref()
    torch.testing.assert_close(out, ref, **TOL[dtype])

    es = qk.element_size()
    bytes_moved = (
        tokens * (NQ + 1) * DIM * es  # qk read
        + tokens * NQ * DIM * es  # q_out write
        + tokens * DIM * es * 2  # raw key state store
        + tokens * (NQ + 1) * ROT * 4  # cos/sin cache reads
        + DIM * es
    )
    flops = tokens * NQ * DIM * 6
    rep = max(2, min(20, 200_000 // max(tokens, 1)))
    t_ours = bench_ms(fn_ours, 3, rep)
    t_ref = bench_ms(fn_ref, 3, rep)

    def bw(t_ms):
        return bytes_moved / (t_ms * 1e-3) / 1e9

    def tf(t_ms):
        return flops / (t_ms * 1e-3) / 1e12

    return dict(
        n=tokens,
        numel=tokens * NQ * DIM,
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
        "qsa_index_q_norm_rope_store (nq=16, D=128, rot=64, M-RoPE, raw-K/pos store)",
        props,
        peak_bw,
        peak_tflops,
        6,
        "qk read + q_out write + raw key state store + cos/sin cache reads + weight "
        "(baseline: unfused torch norm + M-RoPE + store)",
        results,
        "n",
        "tokens",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "qsa_index_q_norm_rope_store (nq=16, D=128, rot=64)",
        props,
        results,
        "n",
        "tokens",
        "tinyops.qsa_index_q_norm_rope_store",
        "unfused torch baseline",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
