"""Benchmark tinyops.gemma_rmsnorm against a torch reference on CUDA.

Run with::

    python benchmark/gemma_rmsnorm/benchmark.py [--device cuda:0]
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

# Per element: x*x, sum add, *inv_rms, *(1 + weight).
FLOPS_PER_ELEMENT = 4
EPS = 1e-6
HIDDEN = 4096
ROWS = [1, 16, 128, 256, 1024, 4096, 16384]


def torch_gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    x_f = x.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + EPS)
    return (x_f * inv_rms * (1.0 + weight.float())).to(x.dtype)


def measure(device: torch.device, dtype: torch.dtype, rows: int) -> dict:
    x = (torch.randn(rows, HIDDEN, dtype=torch.float32, device=device) * 2.0).to(dtype)
    weight = (torch.randn(HIDDEN, dtype=torch.float32, device=device) * 0.1).to(dtype)
    torch.testing.assert_close(
        tinyops.gemma_rmsnorm(x, weight, EPS),
        torch_gemma_rmsnorm(x, weight),
        **TOLERANCES[dtype],
    )
    numel = rows * HIDDEN
    elem = x.element_size()
    bytes_moved = (2 * numel + HIDDEN) * elem
    flops = numel * FLOPS_PER_ELEMENT
    rep = max(20, min(2000, 200_000_000 // numel))
    t_ours = bench_ms(lambda: tinyops.gemma_rmsnorm(x, weight, EPS), 10, rep)
    t_torch = bench_ms(lambda: torch_gemma_rmsnorm(x, weight), 10, rep)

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
                f"[{name}] rows={rows:>6,d} hidden={HIDDEN}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s, {r['tf_ours']:5.2f} TFLOPS)  "
                f"torch={r['t_torch']:.4f} ms ({r['bw_torch']:7.1f} GB/s)  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "Gemma RMSNorm",
        props,
        peak_bw,
        peak_tflops,
        FLOPS_PER_ELEMENT,
        "(2 * numel + hidden) * elem_size",
        results,
        "rows",
        "rows",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        f"Gemma RMSNorm benchmark (hidden={HIDDEN})",
        props,
        results,
        "numel",
        f"total elements (rows x {HIDDEN})",
        "tinyops.gemma_rmsnorm",
        "torch reference",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
