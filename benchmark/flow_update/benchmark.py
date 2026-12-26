"""Benchmark tinyops.flow_update (y = x + dt * v) against torch eager.

Run with::

    python benchmark/flow_update/benchmark.py [--device cuda:0]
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

NUMELS = [4096, 65536, 1048576, 16777216]
DT = 0.1


def measure(device: torch.device, dtype: torch.dtype, numel: int) -> dict:
    torch.manual_seed(0)
    x = torch.randn(numel, dtype=torch.float32, device=device).to(dtype)
    v = torch.randn(numel, dtype=torch.float32, device=device).to(dtype)
    torch.testing.assert_close(
        tinyops.flow_update(x, v, DT), x + DT * v, rtol=1e-2 if dtype == torch.bfloat16 else 2e-3,
        atol=1e-2 if dtype == torch.bfloat16 else 2e-3,
    )
    elem = x.element_size()
    bytes_moved = 3 * numel * elem
    rep = max(20, min(500, 4_000_000 // numel))
    t_ours = bench_ms(lambda: tinyops.flow_update(x, v, DT), 10, rep)
    t_torch = bench_ms(lambda: x + DT * v, 10, rep)

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    def tflops(t_ms: float) -> float:
        return 2 * numel / (t_ms * 1e-3) / 1e12

    return dict(
        n=numel,
        numel=numel,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw(t_ours),
        tf_ours=tflops(t_ours),
        t_torch=t_torch,
        bw_torch=bw(t_torch),
        tf_torch=tflops(t_torch),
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
        for numel in NUMELS:
            r = measure(device, dtype, numel)
            results[name].append(r)
            print(
                f"[{name}] numel={numel:>9,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms  "
                f"speedup={r['speedup']:.2f}x"
            )
    write_results(
        BENCH_DIR / "benchmark_results.md",
        "Flow Update (x + dt * v)",
        props,
        peak_bw,
        peak_tflops,
        2,
        "read x + read v + write y: 3 * numel * elem_size",
        results,
        "n",
        "numel",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "Flow update y = x + dt * v",
        props,
        results,
        "n",
        "numel",
        "tinyops.flow_update",
        "torch x + dt * v",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
