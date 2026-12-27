"""Benchmark tinyops.fused_add_rmsnorm and tinyops.fused_qk_norm_rope on CUDA.

Two sweeps are measured for float32 / float16 / bfloat16:

1. ``fused_add_rmsnorm``: hidden=4096, rows in {1, 16, 128, 1024, 4096, 16384},
   compared against a PyTorch composite (add + RMSNorm).
2. ``fused_qk_norm_rope``: Qwen3-style GQA (16 query heads, 8 kv heads,
   head_dim=128, rotary_dim=128), tokens in {1, 16, 64, 256, 1024}, compared
   against a PyTorch composite (RMSNorm + NeoX RoPE).

Writes ``benchmark_results.md``, ``benchmark.png`` and ``benchmark_qk.png``.

Run with::

    python benchmark/fused_norm/benchmark.py [--device cuda:0]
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
    TOLERANCES,
    bench_ms,
    peak_fp32_tflops,
    peak_memory_bandwidth_gbs,
    plot_bandwidth,
    write_results,
)

EPS = 1e-6
HIDDEN = 4096
ADD_ROWS = [1, 16, 128, 1024, 4096, 16384]
Hq, Hk, DIM = 16, 8, 128
QK_TOKENS = [1, 16, 64, 256, 1024]
FLOPS_PER_ADD_ELEM = 5
FLOPS_PER_QK_ELEM = 6


def torch_add_rmsnorm(x, residual, weight, eps=EPS):
    s = x.float() + residual.float()
    res_out = s.to(x.dtype)
    inv = torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = (s * inv * weight.float()).to(x.dtype)
    return normed, res_out


def torch_qk_norm_rope(q, k, qw, kw, cs, positions, eps=EPS, neox=True):
    dtype = q.dtype
    rot = cs.shape[1]
    half = rot // 2
    cs_pos = cs[positions.long()]  # (T, rot)
    cs_pair = cs_pos[:, None, :]

    def norm_rope(x, w):
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = (xf * inv * w.float()).to(dtype).float()
        out = normed.clone()
        if neox:
            n1 = normed[..., :half]
            n2 = normed[..., half:rot]
            out[..., :half] = n1 * cs_pair[..., :half] - n2 * cs_pair[..., half:rot]
            out[..., half:rot] = n2 * cs_pair[..., :half] + n1 * cs_pair[..., half:rot]
        else:
            n1 = normed[..., 0:rot:2]
            n2 = normed[..., 1:rot:2]
            out[..., 0:rot:2] = n1 * cs_pair[..., :half] - n2 * cs_pair[..., half:rot]
            out[..., 1:rot:2] = n2 * cs_pair[..., :half] + n1 * cs_pair[..., half:rot]
        return out.to(dtype)

    return norm_rope(q, qw), norm_rope(k, kw)


def measure_add(device, dtype, rows):
    torch.manual_seed(0)
    x = torch.randn(rows, HIDDEN, device=device, dtype=dtype)
    r = torch.randn(rows, HIDDEN, device=device, dtype=dtype)
    w = torch.randn(HIDDEN, device=device, dtype=dtype)
    ours_n, ours_r = tinyops.fused_add_rmsnorm(x, r, w, EPS)
    ref_n, ref_r = torch_add_rmsnorm(x, r, w)
    torch.testing.assert_close(ours_n, ref_n, **TOLERANCES[dtype])
    torch.testing.assert_close(ours_r, ref_r, **TOLERANCES[dtype])

    numel = rows * HIDDEN
    elem = x.element_size()
    bytes_moved = (4 * numel + HIDDEN) * elem
    flops = numel * FLOPS_PER_ADD_ELEM
    rep = max(20, min(2000, 200_000_000 // numel))
    t_ours = bench_ms(lambda: tinyops.fused_add_rmsnorm(x, r, w, EPS), 10, rep)
    t_torch = bench_ms(lambda: torch_add_rmsnorm(x, r, w), 10, rep)

    def metrics(t_ms):
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_o, tf_o = metrics(t_ours)
    bw_t, tf_t = metrics(t_torch)
    return dict(
        rows=rows,
        numel=numel,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw_o,
        tf_ours=tf_o,
        t_torch=t_torch,
        bw_torch=bw_t,
        tf_torch=tf_t,
        speedup=t_torch / t_ours,
    )


def measure_qk(device, dtype, tokens):
    torch.manual_seed(1)
    q = torch.randn(tokens, Hq, DIM, device=device, dtype=dtype)
    k = torch.randn(tokens, Hk, DIM, device=device, dtype=dtype)
    qw = torch.randn(DIM, device=device, dtype=dtype)
    kw = torch.randn(DIM, device=device, dtype=dtype)
    cs = torch.randn(tokens, DIM, device=device)
    pos = torch.arange(tokens, device=device, dtype=torch.int64)
    ours_q, ours_k = tinyops.fused_qk_norm_rope(q, k, qw, kw, cs, pos, EPS, True, DIM)
    ref_q, ref_k = torch_qk_norm_rope(q, k, qw, kw, cs, pos)
    torch.testing.assert_close(ours_q, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(ours_k, ref_k, **TOLERANCES[dtype])

    numel = tokens * (Hq + Hk) * DIM
    elem = q.element_size()
    bytes_moved = (2 * numel) * elem + (2 * DIM + tokens * DIM) * 4
    flops = numel * FLOPS_PER_QK_ELEM
    rep = max(20, min(2000, 200_000_000 // max(numel, 1)))
    t_ours = bench_ms(
        lambda: tinyops.fused_qk_norm_rope(q, k, qw, kw, cs, pos, EPS, True, DIM), 10, rep
    )
    t_torch = bench_ms(lambda: torch_qk_norm_rope(q, k, qw, kw, cs, pos), 10, rep)

    def metrics(t_ms):
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_o, tf_o = metrics(t_ours)
    bw_t, tf_t = metrics(t_torch)
    return dict(
        tokens=tokens,
        numel=numel,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw_o,
        tf_ours=tf_o,
        t_torch=t_torch,
        bw_torch=bw_t,
        tf_torch=tf_t,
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

    add_results = {}
    qk_results = {}
    for name, dtype in DTYPES:
        add_results[name] = []
        for rows in ADD_ROWS:
            r = measure_add(device, dtype, rows)
            add_results[name].append(r)
            print(
                f"[add_rmsnorm {name}] rows={rows:>6,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms "
                f"({r['bw_torch']:7.1f} GB/s)  speedup={r['speedup']:.2f}x"
            )
        qk_results[name] = []
        for tokens in QK_TOKENS:
            r = measure_qk(device, dtype, tokens)
            qk_results[name].append(r)
            print(
                f"[qk_norm_rope {name}] tokens={tokens:>5,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms "
                f"({r['bw_torch']:7.1f} GB/s)  speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "fused_add_rmsnorm (hidden=4096)",
        props,
        peak_bw,
        peak_tflops,
        FLOPS_PER_ADD_ELEM,
        "x + residual read, normed + residual_out write, weight (baseline: add + RMSNorm composite)",
        add_results,
        "rows",
        "rows",
    )
    # Append the QK norm + RoPE sweep to the same results file.
    qk_lines = [
        "",
        "## fused_qk_norm_rope (Hq=16, Hk=8, head_dim=128, rotary_dim=128)",
        "",
    ]
    for name, _ in DTYPES:
        qk_lines += [
            f"### {name}",
            "",
            "| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS "
            "| torch (ms) | torch GB/s | speedup |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in qk_results[name]:
            qk_lines.append(
                f"| {r['tokens']:,} | {r['numel']:,} | {r['mb']:.3f} "
                f"| {r['t_ours']:.4f} | {r['bw_ours']:.1f} | {r['tf_ours']:.2f} "
                f"| {r['t_torch']:.4f} | {r['bw_torch']:.1f} | {r['speedup']:.2f}x |"
            )
        qk_lines.append("")
    md_path = BENCH_DIR / "benchmark_results.md"
    md_path.write_text(md_path.read_text(encoding="utf-8") + "\n".join(qk_lines) + "\n", encoding="utf-8")

    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "fused_add_rmsnorm benchmark (hidden=4096)",
        props,
        add_results,
        "rows",
        "rows",
        "tinyops.fused_add_rmsnorm",
        "torch composite (add + RMSNorm)",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark_qk.png",
        "fused_qk_norm_rope benchmark (Hq=16, Hk=8, head_dim=128)",
        props,
        qk_results,
        "tokens",
        "tokens",
        "tinyops.fused_qk_norm_rope",
        "torch composite (RMSNorm + RoPE)",
    )
    print(f"wrote {md_path}, benchmark.png and benchmark_qk.png")


if __name__ == "__main__":
    main()
