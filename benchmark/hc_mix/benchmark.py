"""Benchmark tinyops.hc_mix against the PyTorch reference on CUDA.

Shape follows Qwen4 mHC: ``hc = 4`` streams of ``hidden = 2560`` (K = 10240),
``hc_lowrank = 320``.

Run with::

    python benchmark/hc_mix/benchmark.py [--device cuda:0]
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
    bench_ms,
    dtype_peak_label,
    dtype_peak_tflops,
    peak_fp32_tflops,
    peak_memory_bandwidth_gbs,
    plot_tflops,
    write_results,
)

HIDDEN = 2560
HC = 4
K = HIDDEN * HC
LOWRANK = 320
HS = HIDDEN
ROWS = [1, 4, 16, 64, 256, 1024, 4096]
# Two GEMMs per row: x @ w_down^T (K x L) and t @ w_up^T (L x K).
FLOPS_PER_ROW = 4 * K * LOWRANK
FLOPS_PER_ELEMENT = FLOPS_PER_ROW // HS
CHECK_REL_L2 = {torch.float32: 1e-3, torch.float16: 2e-2, torch.bfloat16: 5e-2}


def torch_hc_mix(x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    a = F.linear(x, w_down) / HC
    t = F.silu(a)
    g = torch.sigmoid(F.linear(t, w_up))
    return (g.unflatten(-1, (HC, HS)) * x.unflatten(-1, (HC, HS))).mean(dim=-2)


def measure(device: torch.device, dtype: torch.dtype, rows: int) -> dict:
    torch.manual_seed(0)
    x = torch.randn(rows, K, dtype=torch.float32, device=device).to(dtype)
    w_down = (torch.randn(LOWRANK, K, dtype=torch.float32, device=device) * 0.02).to(dtype)
    w_up = (torch.randn(K, LOWRANK, dtype=torch.float32, device=device) * 0.05).to(dtype)

    y = tinyops.hc_mix(x, w_down, w_up, HC)
    ref = torch_hc_mix(x, w_down, w_up)
    rel_l2 = torch.linalg.vector_norm(y.float() - ref.float()) / torch.linalg.vector_norm(
        ref.float()
    ).clamp_min(1e-6)
    assert float(rel_l2) < CHECK_REL_L2[dtype], f"rel_l2={float(rel_l2):.4f}"

    flops = rows * FLOPS_PER_ROW
    elem = x.element_size()
    bytes_moved = (rows * K + 2 * K * LOWRANK + rows * HS) * elem
    rep = max(3, min(100, 20_000_000_000 // max(flops, 1)))
    t_ours = bench_ms(lambda: tinyops.hc_mix(x, w_down, w_up, HC), 5, rep)
    t_torch = bench_ms(lambda: torch_hc_mix(x, w_down, w_up), 5, rep)

    def tf(t_ms: float) -> float:
        return flops / (t_ms * 1e-3) / 1e12

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    return dict(
        n=rows,
        numel=rows,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw(t_ours),
        tf_ours=tf(t_ours),
        t_torch=t_torch,
        bw_torch=bw(t_torch),
        tf_torch=tf(t_torch),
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
    peak_by_dtype = {name: dtype_peak_tflops(props, dt) for name, dt in DTYPES}
    peak_labels = {name: dtype_peak_label(dt) for name, dt in DTYPES}

    results: dict[str, list[dict]] = {}
    for name, dtype in DTYPES:
        results[name] = []
        for rows in ROWS:
            r = measure(device, dtype, rows)
            results[name].append(r)
            print(
                f"[{name}] rows={rows:>5,d}  "
                f"ours={r['t_ours']:.4f} ms ({r['tf_ours']:6.2f} TFLOPS)  "
                f"torch={r['t_torch']:.4f} ms ({r['tf_torch']:6.2f} TFLOPS)  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        f"hc_mix (hc={HC}, hidden={HIDDEN}, lowrank={LOWRANK})",
        props,
        peak_bw,
        peak_tflops,
        FLOPS_PER_ELEMENT,
        "(rows x K + 2 x K x lowrank + rows x hidden) * elem_size",
        results,
        "n",
        "rows",
        peak_by_dtype=peak_by_dtype,
        peak_labels=peak_labels,
    )
    plot_tflops(
        BENCH_DIR / "benchmark.png",
        f"hc_mix TFLOPS (hc={HC}, hidden={HIDDEN}, lowrank={LOWRANK})",
        props,
        results,
        "n",
        "rows (tokens)",
        "tinyops.hc_mix",
        "torch reference",
        peak_by_dtype=peak_by_dtype,
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
