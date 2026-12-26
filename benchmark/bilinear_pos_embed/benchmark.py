"""Benchmark tinyops.bilinear_pos_embed against a torch eager reference.

Run with::

    python benchmark/bilinear_pos_embed/benchmark.py [--device cuda:0]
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

NUM_POS, HIDDEN = 256, 1152
PATCHES = [256, 1024, 4096]


def _torch_ref(pos, idx, w):
    return (pos[idx] * w[:, :, None].to(pos.dtype)).sum(dim=0)


def _ref_check(pos, idx, w):
    return (pos[idx].float() * w[:, :, None].float()).sum(dim=0).to(pos.dtype)


def measure(device: torch.device, dtype: torch.dtype, n: int) -> dict:
    torch.manual_seed(0)
    pos = torch.randn(NUM_POS, HIDDEN, dtype=torch.float32, device=device).to(dtype)
    idx = torch.randint(0, NUM_POS, (4, n), device=device)
    w = torch.rand(4, n, device=device)
    torch.testing.assert_close(
        tinyops.bilinear_pos_embed(pos, idx, w), _ref_check(pos, idx, w), **TOLERANCES[dtype]
    )
    elem = pos.element_size()
    bytes_moved = (4 * n * HIDDEN + n * HIDDEN) * elem
    rep = max(20, min(500, 100_000 // n))
    t_ours = bench_ms(lambda: tinyops.bilinear_pos_embed(pos, idx, w), 10, rep)
    t_torch = bench_ms(lambda: _torch_ref(pos, idx, w), 10, rep)

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    return dict(
        n=n,
        numel=n * HIDDEN,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw(t_ours),
        tf_ours=0.0,
        t_torch=t_torch,
        bw_torch=bw(t_torch),
        tf_torch=0.0,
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
        for n in PATCHES:
            r = measure(device, dtype, n)
            results[name].append(r)
            print(
                f"[{name}] patches={n:>5,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "Bilinear Pos Embed",
        props,
        peak_bw,
        peak_tflops,
        0,
        "4 corner reads + output write: 5 * patches * hidden * elem_size",
        results,
        "n",
        "patches",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "Bilinear pos embed (num_pos=256, hidden=1152)",
        props,
        results,
        "n",
        "patches",
        "tinyops.bilinear_pos_embed",
        "torch gather * weight sum",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
