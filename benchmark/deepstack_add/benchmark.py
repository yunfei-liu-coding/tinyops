"""Benchmark tinyops.deepstack_add against torch eager masked add.

Run with::

    python benchmark/deepstack_add/benchmark.py [--device cuda:0]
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

HIDDEN = 2048
SEQLENS = [512, 2048, 8192]
VISUAL_RATIO = 0.25


def _torch_ref(hidden, mask, visual):
    out = hidden.clone()
    out[mask] += visual
    return out


def measure(device: torch.device, dtype: torch.dtype, seq: int) -> dict:
    torch.manual_seed(0)
    tokens = seq * HIDDEN
    n_visual = int(seq * VISUAL_RATIO)
    hidden = torch.randn(1, seq, HIDDEN, dtype=torch.float32, device=device).to(dtype)
    mask = torch.zeros(1, seq, dtype=torch.bool, device=device)
    mask[0, torch.randperm(seq, device=device)[:n_visual]] = True
    visual = torch.randn(n_visual, HIDDEN, dtype=torch.float32, device=device).to(dtype)

    torch.testing.assert_close(
        tinyops.deepstack_add(hidden, mask, visual),
        _torch_ref(hidden, mask, visual),
        **TOLERANCES[dtype],
    )
    elem = hidden.element_size()
    bytes_moved = (2 * tokens + n_visual * HIDDEN) * elem
    rep = max(20, min(500, 200_000 // seq))
    t_ours = bench_ms(lambda: tinyops.deepstack_add(hidden, mask, visual), 10, rep)
    t_torch = bench_ms(lambda: _torch_ref(hidden, mask, visual), 10, rep)

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    return dict(
        n=seq,
        numel=tokens,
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
        for seq in SEQLENS:
            r = measure(device, dtype, seq)
            results[name].append(r)
            print(
                f"[{name}] seq={seq:>5,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "DeepStack Add",
        props,
        peak_bw,
        peak_tflops,
        0,
        "clone + masked add: (2 * tokens + 25% visual) * hidden * elem_size",
        results,
        "n",
        "seq_len",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "DeepStack add (hidden=2048, 25% visual tokens)",
        props,
        results,
        "n",
        "seq_len",
        "tinyops.deepstack_add",
        "torch clone + mask add",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
