"""Benchmark tinyops.silu_and_mul against torch F.silu(gate) * up on CUDA.

Run with::

    python benchmark/silu_and_mul/benchmark.py [--device cuda:0]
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
from _bench_common import (  # noqa: E402
    DTYPES,
    TOLERANCES,
    bench_ms,
    peak_fp32_tflops,
    peak_memory_bandwidth_gbs,
    plot_bandwidth,
    write_results,
)

# Approximate cost per output element: exp, add, reciprocal/mul, mul.
FLOPS_PER_ELEMENT = 6
SIZES = [4096, 65536, 262144, 1048576, 4194304, 16777216, 67108864]


def reference(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def measure(device: torch.device, dtype: torch.dtype, n: int) -> dict:
    gate = (torch.randn(n, dtype=torch.float32, device=device) * 2.0).to(dtype)
    up = (torch.randn(n, dtype=torch.float32, device=device) * 2.0).to(dtype)
    torch.testing.assert_close(tinyops.silu_and_mul(gate, up), reference(gate, up),
                               **TOLERANCES[dtype])
    elem = gate.element_size()
    bytes_moved = 3 * n * elem
    flops = n * FLOPS_PER_ELEMENT
    rep = max(20, min(2000, 200_000_000 // n))
    t_ours = bench_ms(lambda: tinyops.silu_and_mul(gate, up), 10, rep)
    t_torch = bench_ms(lambda: reference(gate, up), 10, rep)

    def metrics(t_ms: float) -> tuple[float, float]:
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tf_ours = metrics(t_ours)
    bw_torch, tf_torch = metrics(t_torch)
    return dict(
        n=n,
        numel=n,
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
        for n in SIZES:
            r = measure(device, dtype, n)
            results[name].append(r)
            print(
                f"[{name}] n={n:>10,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s, {r['tf_ours']:5.2f} TFLOPS)  "
                f"torch={r['t_torch']:.4f} ms ({r['bw_torch']:7.1f} GB/s)  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "SiLU And Mul",
        props,
        peak_bw,
        peak_tflops,
        FLOPS_PER_ELEMENT,
        "3 * numel * elem_size",
        results,
        "n",
        "n",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "SiLU And Mul benchmark",
        props,
        results,
        "n",
        "total elements",
        "tinyops.silu_and_mul",
        "torch F.silu(gate) * up",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
