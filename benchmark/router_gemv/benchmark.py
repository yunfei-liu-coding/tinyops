"""Benchmark tinyops.router_gemv against torch eager GEMV on CUDA.

Shape follows Qwen4-35B-A3B decode routing: ``K=2560``, ``N=128`` experts,
token rows swept from decode (1) to small prefill (64).

Run with::

    python benchmark/router_gemv/benchmark.py [--device cuda:0]
"""
from __future__ import annotations

import argparse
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
from _bench_common import DTYPES, bench_ms, peak_memory_bandwidth_gbs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

HIDDEN = 2560
EXPERTS = 128
TOKENS = [1, 2, 4, 8, 16, 32, 64]


def measure(device, dtype, tokens):
    torch.manual_seed(0)
    x = (torch.randn(tokens, HIDDEN, device=device) * 0.5).to(dtype)
    weight = (torch.randn(EXPERTS, HIDDEN, device=device) * 0.5).to(dtype)

    def fn_ours():
        return tinyops.router_gemv(x, weight)

    def fn_torch():
        return F.linear(x, weight).float()

    y_ours = fn_ours()
    y_ref = fn_torch()
    tol = {
        torch.float32: dict(rtol=1e-4, atol=2e-4),
        torch.float16: dict(rtol=3e-3, atol=3e-2),
        torch.bfloat16: dict(rtol=3e-2, atol=1e-1),
    }[dtype]
    torch.testing.assert_close(y_ours, y_ref, **tol)

    elem = x.element_size()
    bytes_moved = (EXPERTS * HIDDEN * elem) + (tokens * HIDDEN * elem) + (tokens * EXPERTS * 4)
    rep = max(20, min(2000, 5_000_000 // (EXPERTS * HIDDEN)))
    t_ours = bench_ms(fn_ours, 10, rep)
    t_torch = bench_ms(fn_torch, 10, rep)
    return dict(
        n=tokens,
        t_ours=t_ours,
        t_torch=t_torch,
        bw_ours=bytes_moved / (t_ours * 1e-3) / 1e9,
        bw_torch=bytes_moved / (t_torch * 1e-3) / 1e9,
        speedup=t_torch / t_ours,
        mb=bytes_moved / 1e6,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)

    results = {}
    for dtype_name, dtype in DTYPES:
        rows = []
        for tokens in TOKENS:
            r = measure(device, dtype, tokens)
            rows.append(r)
            print(
                f"[{dtype_name}] M={tokens:>3,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms "
                f"({r['bw_torch']:7.1f} GB/s)  speedup={r['speedup']:.2f}x"
            )
        results[dtype_name] = rows

    lines = [
        f"# router_gemv Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak bandwidth: {peak_bw:.1f} GB/s",
        f"- Shape: `K={HIDDEN}`, `N={EXPERTS}`, M in `{TOKENS}`, float32 output",
        "- Baseline: torch eager `F.linear(x, weight).float()`",
        "- Bytes moved: `N*K*elem + M*K*elem + M*N*4`",
    ]
    for dtype_name, _ in DTYPES:
        lines += [
            "",
            f"## {dtype_name}",
            "",
            "| M | tinyops (ms) | torch (ms) | speedup | tinyops GB/s | torch GB/s |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for r in results[dtype_name]:
            lines.append(
                f"| {r['n']:,} | {r['t_ours']:.4f} | {r['t_torch']:.4f} | {r['speedup']:.2f}x "
                f"| {r['bw_ours']:.1f} | {r['bw_torch']:.1f} |"
            )
    (BENCH_DIR / "benchmark_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, len(DTYPES), figsize=(4.8 * len(DTYPES), 4.2), squeeze=False)
    for col, (dtype_name, _) in enumerate(DTYPES):
        rows = results[dtype_name]
        xs = [r["n"] for r in rows]
        ax = axes[0][col]
        ax.plot(xs, [r["bw_ours"] for r in rows], "o-", label="tinyops.router_gemv")
        ax.plot(xs, [r["bw_torch"] for r in rows], "s--", label="torch F.linear + .float()")
        ax.axhline(peak_bw, color="gray", linestyle=":", label=f"HBM peak ({peak_bw:.0f} GB/s)")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("M (token rows)")
        ax.set_ylabel("achieved bandwidth (GB/s)")
        ax.set_title(f"{dtype_name}: router GEMV bandwidth")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="lower right")
    fig.suptitle(f"router_gemv on {props.name} (K={HIDDEN}, N={EXPERTS})")
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "benchmark.png", dpi=150)
    plt.close(fig)
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
