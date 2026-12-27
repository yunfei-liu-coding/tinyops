"""Benchmark tinyops.per_token_group_quant_fp8 against a torch baseline.

Qwen4 FP8 indexer / activation quantization: ``group_size=128`` over a
``D=2048`` hidden dimension, rows swept from 64 to 1024. The baseline is the
equivalent torch composition (amax -> scale -> clamp -> fp8 cast).

Run with::

    python benchmark/fp8_quant/benchmark.py [--device cuda:0]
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

ROWS = [64, 256, 1024]
DIM = 2048
GROUP = 128
EPS = 1e-10


def _ref_group_fp8(x, group_size, eps):
    g = x.float().reshape(*x.shape[:-1], -1, group_size)
    amax = g.abs().amax(dim=-1)
    c = torch.clamp(amax, min=eps)
    scale = c / torch.full_like(c, 448.0)
    inv = torch.full_like(scale, 1.0) / scale
    q = (g * inv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(x.shape), scale


def measure(device, dtype, rows):
    torch.manual_seed(0)
    x = (torch.randn(rows, DIM, device=device) * 2.0).to(dtype)

    def fn_ours():
        return tinyops.per_token_group_quant_fp8(x, GROUP, EPS, False)

    def fn_ref():
        return _ref_group_fp8(x, GROUP, EPS)

    q, scale = fn_ours()
    ref_q, ref_scale = fn_ref()
    torch.testing.assert_close(scale, ref_scale, rtol=0, atol=0)
    torch.testing.assert_close(q.float(), ref_q.float(), rtol=0, atol=0)

    es = x.element_size()
    bytes_moved = (
        rows * DIM * es  # x read
        + rows * DIM  # fp8 write
        + rows * (DIM // GROUP) * 4  # fp32 scales write
    )
    flops = rows * DIM * 2
    rep = max(2, min(20, 500_000 // max(rows, 1)))
    t_ours = bench_ms(fn_ours, 3, rep)
    t_ref = bench_ms(fn_ref, 3, rep)

    def bw(t_ms):
        return bytes_moved / (t_ms * 1e-3) / 1e9

    def tf(t_ms):
        return flops / (t_ms * 1e-3) / 1e12

    return dict(
        n=rows,
        numel=rows * DIM,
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
        for rows in ROWS:
            r = measure(device, dtype, rows)
            results[name].append(r)
            print(
                f"[{name}] rows={rows:>4,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:6.1f} GB/s)  torch={r['t_torch']:.4f} ms "
                f"({r['bw_torch']:6.1f} GB/s)  speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "per_token_group_quant_fp8 (D=2048, group=128, E4M3FN, eps=1e-10)",
        props,
        peak_bw,
        peak_tflops,
        2,
        "x read + fp8 write + fp32 group scales write (baseline: torch amax/scale/clamp/cast)",
        results,
        "n",
        "rows",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "per_token_group_quant_fp8 (D=2048, group=128)",
        props,
        results,
        "n",
        "rows",
        "tinyops.per_token_group_quant_fp8",
        "torch baseline",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
