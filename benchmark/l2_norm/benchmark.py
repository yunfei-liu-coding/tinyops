"""Benchmark tinyops.l2_norm against a torch composite on CUDA.

Run with::

    python benchmark/l2_norm/benchmark.py [--device cuda:0]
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

# Per element: x^2 mul, add into sum, rsqrt amortized, scale mul.
FLOPS_PER_ELEMENT = 4
HIDDEN = 128
EPS = 1e-6
ROWS = [64, 256, 1024, 4096, 16384]


def torch_l2_norm(x, eps=EPS):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


def measure(device: torch.device, dtype: torch.dtype, rows: int) -> dict:
    x = (torch.randn(rows, HIDDEN, dtype=torch.float32, device=device) * 2.0).to(dtype)

    y = tinyops.l2_norm(x, EPS)
    torch.testing.assert_close(y, torch_l2_norm(x), **TOLERANCES[dtype])

    elem = x.element_size()
    numel = rows * HIDDEN
    bytes_moved = 2 * numel * elem
    flops = numel * FLOPS_PER_ELEMENT
    rep = max(20, min(2000, 200_000_000 // numel))
    t_ours = bench_ms(lambda: tinyops.l2_norm(x, EPS), 10, rep)
    t_torch = bench_ms(lambda: torch_l2_norm(x), 10, rep)

    def metrics(t_ms: float) -> tuple[float, float]:
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tf_ours = metrics(t_ours)
    bw_torch, tf_torch = metrics(t_torch)
    return dict(
        rows=rows,
        numel=numel,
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

    results: dict[str, list[dict]] = {}
    for name, dtype in DTYPES:
        results[name] = []
        for rows in ROWS:
            r = measure(device, dtype, rows)
            results[name].append(r)
            print(
                f"[{name}] rows={rows:>6,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s, {r['tf_ours']:5.2f} TFLOPS)  "
                f"torch={r['t_torch']:.4f} ms ({r['bw_torch']:7.1f} GB/s)  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "L2 Norm",
        props,
        peak_bw,
        peak_tflops,
        FLOPS_PER_ELEMENT,
        "2 * numel * elem_size",
        results,
        "rows",
        "rows",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "L2 Norm benchmark (hidden=128)",
        props,
        results,
        "rows",
        "rows (heads)",
        "tinyops.l2_norm",
        "torch composite",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
