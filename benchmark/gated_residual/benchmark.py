"""Benchmark tinyops.gated_residual against torch.addcmul on CUDA.

Runs two configurations:

* same-shape: 1-D ``residual`` / ``out`` / ``gate`` of ``n`` elements;
* broadcast: ``residual=(1, seq, 4096)``, ``out=(1, seq, 4096)``,
  ``gate=(1, 1, 4096)`` (pi0.5 AdaRMS gate broadcast over seq).

Run with::

    python benchmark/gated_residual/benchmark.py [--device cuda:0]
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

# Per element: one multiply + one add.
FLOPS_PER_ELEMENT = 2
SAME_SIZES = [4096, 65536, 262144, 1048576, 4194304, 16777216, 67108864]
BROADCAST_HIDDEN = 4096
BROADCAST_SEQS = [16, 64, 256, 1024, 4096, 16384]


def reference_fp32(residual, out, gate):
    return (residual.float() + out.float() * gate.float()).to(residual.dtype)


def measure_same(device: torch.device, dtype: torch.dtype, n: int) -> dict:
    r = (torch.randn(n, dtype=torch.float32, device=device) * 2.0).to(dtype)
    o = (torch.randn(n, dtype=torch.float32, device=device) * 2.0).to(dtype)
    g = (torch.randn(n, dtype=torch.float32, device=device) * 2.0).to(dtype)
    torch.testing.assert_close(
        tinyops.gated_residual(r, o, g), reference_fp32(r, o, g), **TOLERANCES[dtype]
    )
    elem = r.element_size()
    bytes_moved = 4 * n * elem
    flops = n * FLOPS_PER_ELEMENT
    rep = max(20, min(2000, 200_000_000 // n))
    t_ours = bench_ms(lambda: tinyops.gated_residual(r, o, g), 10, rep)
    t_torch = bench_ms(lambda: torch.addcmul(r, o, g), 10, rep)
    return _row("n", n, n, bytes_moved, flops, t_ours, t_torch)


def measure_broadcast(device: torch.device, dtype: torch.dtype, seq: int) -> dict:
    r = (torch.randn(1, seq, BROADCAST_HIDDEN, dtype=torch.float32, device=device) * 2.0).to(dtype)
    o = (torch.randn(1, seq, BROADCAST_HIDDEN, dtype=torch.float32, device=device) * 2.0).to(dtype)
    g = (torch.randn(1, 1, BROADCAST_HIDDEN, dtype=torch.float32, device=device) * 2.0).to(dtype)
    torch.testing.assert_close(
        tinyops.gated_residual(r, o, g), reference_fp32(r, o, g), **TOLERANCES[dtype]
    )
    elem = r.element_size()
    numel = seq * BROADCAST_HIDDEN
    bytes_moved = (3 * numel + BROADCAST_HIDDEN) * elem
    flops = numel * FLOPS_PER_ELEMENT
    rep = max(20, min(2000, 200_000_000 // numel))
    t_ours = bench_ms(lambda: tinyops.gated_residual(r, o, g), 10, rep)
    t_torch = bench_ms(lambda: torch.addcmul(r, o, g), 10, rep)
    return _row("seq", seq, numel, bytes_moved, flops, t_ours, t_torch)


def _row(key_name: str, key: int, numel: int, bytes_moved: int, flops: int, t_ours: float,
         t_torch: float) -> dict:
    def metrics(t_ms: float) -> tuple[float, float]:
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tf_ours = metrics(t_ours)
    bw_torch, tf_torch = metrics(t_torch)
    return dict(
        **{key_name: key},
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


def run_config(device: torch.device, props, name: str, mode: str, keys: list[int],
               results_name: str, plot_name: str, x_key: str, x_label: str,
               bytes_desc: str) -> None:
    peak_bw = peak_memory_bandwidth_gbs(props)
    peak_tflops = peak_fp32_tflops(props)
    results: dict[str, list[dict]] = {}
    for dname, dtype in DTYPES:
        results[dname] = []
        for key in keys:
            r = measure_same(device, dtype, key) if mode == "same" else measure_broadcast(
                device, dtype, key
            )
            results[dname].append(r)
            print(
                f"[{name}][{dname}] {x_key}={key:>10,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s, {r['tf_ours']:5.2f} TFLOPS)  "
                f"torch={r['t_torch']:.4f} ms ({r['bw_torch']:7.1f} GB/s)  "
                f"speedup={r['speedup']:.2f}x"
            )
    write_results(
        BENCH_DIR / results_name,
        f"Gated Residual ({name})",
        props,
        peak_bw,
        peak_tflops,
        FLOPS_PER_ELEMENT,
        bytes_desc,
        results,
        x_key,
        x_label,
    )
    plot_bandwidth(
        BENCH_DIR / plot_name,
        f"Gated Residual benchmark ({name})",
        props,
        results,
        "numel",
        "output elements",
        "tinyops.gated_residual",
        "torch.addcmul",
    )
    print(f"wrote {BENCH_DIR / plot_name} and {BENCH_DIR / results_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    run_config(
        device, props, "same", "same", SAME_SIZES,
        "benchmark_results.md", "benchmark.png", "n", "total elements",
        "4 * numel * elem_size",
    )
    run_config(
        device, props, "broadcast", "broadcast", BROADCAST_SEQS,
        "benchmark_broadcast_results.md", "benchmark_broadcast.png", "seq", "seq (tokens)",
        "(3 * numel + hidden) * elem_size",
    )


if __name__ == "__main__":
    main()
