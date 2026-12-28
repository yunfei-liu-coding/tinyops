"""Benchmark fused_rmsnorm_silu / rmsnorm_sigmoid_gate / gated_residual_rmsnorm.

Sweeps hidden=4096, rows in {1, 16, 128, 1024, 4096} for float32 / float16 /
bfloat16 against PyTorch composite baselines and writes one markdown table and
plot per operator under benchmark/fused_norm/.

Run with::

    python benchmark/fused_norm/benchmark_ext.py [--device cuda:0]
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

EPS = 1e-6
HIDDEN = 4096
ROWS = [1, 16, 128, 1024, 4096]


def _metrics(t_ms: float, bytes_moved: int, flops: int):
    return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12


def measure_rmsnorm_silu(device, dtype, rows):
    torch.manual_seed(0)
    x = torch.randn(rows, HIDDEN, device=device, dtype=dtype)
    w = torch.randn(HIDDEN, device=device, dtype=dtype)

    def torch_fn():
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + EPS)
        return F.silu(xf * inv * w.float()).to(dtype)

    torch.testing.assert_close(tinyops.fused_rmsnorm_silu(x, w, EPS), torch_fn(), **TOLERANCES[dtype])
    numel = rows * HIDDEN
    elem = x.element_size()
    bytes_moved = (2 * numel + HIDDEN) * elem
    flops = numel * 10
    rep = max(20, min(2000, 200_000_000 // numel))
    t_o = bench_ms(lambda: tinyops.fused_rmsnorm_silu(x, w, EPS), 10, rep)
    t_t = bench_ms(torch_fn, 10, rep)
    bw_o, tf_o = _metrics(t_o, bytes_moved, flops)
    bw_t, tf_t = _metrics(t_t, bytes_moved, flops)
    return dict(rows=rows, numel=numel, mb=bytes_moved / 1e6, t_ours=t_o, bw_ours=bw_o,
                tf_ours=tf_o, t_torch=t_t, bw_torch=bw_t, tf_torch=tf_t, speedup=t_t / t_o)


def measure_sigmoid_gate(device, dtype, rows):
    torch.manual_seed(1)
    x = torch.randn(rows, HIDDEN, device=device, dtype=dtype)
    gate = torch.randn(rows, HIDDEN, device=device, dtype=dtype)

    def torch_fn():
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + EPS)
        return (xf * inv * torch.sigmoid(gate.float())).to(dtype)

    torch.testing.assert_close(tinyops.rmsnorm_sigmoid_gate(x, gate, EPS), torch_fn(), **TOLERANCES[dtype])
    numel = rows * HIDDEN
    elem = x.element_size()
    bytes_moved = (3 * numel) * elem
    flops = numel * 9
    rep = max(20, min(2000, 200_000_000 // numel))
    t_o = bench_ms(lambda: tinyops.rmsnorm_sigmoid_gate(x, gate, EPS), 10, rep)
    t_t = bench_ms(torch_fn, 10, rep)
    bw_o, tf_o = _metrics(t_o, bytes_moved, flops)
    bw_t, tf_t = _metrics(t_t, bytes_moved, flops)
    return dict(rows=rows, numel=numel, mb=bytes_moved / 1e6, t_ours=t_o, bw_ours=bw_o,
                tf_ours=tf_o, t_torch=t_t, bw_torch=bw_t, tf_torch=tf_t, speedup=t_t / t_o)


def measure_gated_residual(device, dtype, rows):
    torch.manual_seed(2)
    branch = torch.randn(rows, HIDDEN, device=device, dtype=dtype)
    residual = torch.randn(rows, HIDDEN, device=device, dtype=torch.float32)
    weight = torch.randn(HIDDEN, device=device, dtype=dtype)
    alpha = torch.randn(HIDDEN, device=device, dtype=torch.float32)
    beta = torch.randn(HIDDEN, device=device, dtype=torch.float32)

    def torch_fn():
        v = branch.float() * (weight.float() + 1.0)
        inv = torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + EPS)
        return (alpha * residual.float() + beta * (v * inv)).to(residual.dtype)

    torch.testing.assert_close(
        tinyops.gated_residual_rmsnorm(branch, residual, weight, alpha, beta, EPS, 1.0),
        torch_fn(), **TOLERANCES[torch.float32],
    )
    numel = rows * HIDDEN
    bytes_moved = (3 * numel) * branch.element_size() + (3 * numel + 3 * HIDDEN) * 4
    flops = numel * 12
    rep = max(20, min(2000, 200_000_000 // numel))
    t_o = bench_ms(
        lambda: tinyops.gated_residual_rmsnorm(branch, residual, weight, alpha, beta, EPS, 1.0),
        10, rep,
    )
    t_t = bench_ms(torch_fn, 10, rep)
    bw_o, tf_o = _metrics(t_o, bytes_moved, flops)
    bw_t, tf_t = _metrics(t_t, bytes_moved, flops)
    return dict(rows=rows, numel=numel, mb=bytes_moved / 1e6, t_ours=t_o, bw_ours=bw_o,
                tf_ours=tf_o, t_torch=t_t, bw_torch=bw_t, tf_torch=tf_t, speedup=t_t / t_o)


SWEEPS = [
    ("fused_rmsnorm_silu", measure_rmsnorm_silu, "fused_rmsnorm_silu (hidden=4096)", 10,
     "read x+weight, write y", "benchmark_rmsnorm_silu"),
    ("rmsnorm_sigmoid_gate", measure_sigmoid_gate, "rmsnorm_sigmoid_gate (hidden=4096)", 9,
     "read x+gate, write y", "benchmark_sigmoid_gate"),
    ("gated_residual_rmsnorm", measure_gated_residual,
     "gated_residual_rmsnorm (hidden=4096, residual fp32)", 12,
     "read branch+residual+weight+alpha+beta, write out", "benchmark_gated_residual"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)
    peak_tflops = peak_fp32_tflops(props)
    for op_name, fn, title, flops_per_elem, traffic, stem in SWEEPS:
        results = {}
        for name, dtype in DTYPES:
            results[name] = []
            for rows in ROWS:
                r = fn(device, dtype, rows)
                results[name].append(r)
                print(
                    f"[{op_name} {name}] rows={rows:>5,d}  ours={r['t_ours']:.4f} ms "
                    f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms  "
                    f"speedup={r['speedup']:.2f}x"
                )
        write_results(
            BENCH_DIR / f"{stem}_results.md", title, props, peak_bw, peak_tflops,
            flops_per_elem, traffic, results, "rows", "rows",
        )
        plot_bandwidth(
            BENCH_DIR / f"{stem}.png", title, props, results, "numel",
            "output elements (rows x hidden)", f"tinyops.{op_name}", "torch composite",
        )


if __name__ == "__main__":
    main()
