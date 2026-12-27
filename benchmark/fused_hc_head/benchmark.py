"""Benchmark tinyops.fused_hc_head against the PyTorch reference on CUDA.

Shape follows the mHC head: ``hc = 4`` streams of ``hidden = 2560``
(K = 10240); ``hc_fn`` is float32 (hc, K), ``hc_scale`` / ``hc_base`` float32.

Run with::

    python benchmark/fused_hc_head/benchmark.py [--device cuda:0]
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
    peak_fp32_tflops,
    peak_memory_bandwidth_gbs,
    plot_bandwidth,
    write_results,
)

HIDDEN = 2560
HC = 4
HS = HIDDEN
K = HC * HS
ROWS = [1, 4, 16, 64, 256, 1024, 4096]
NORM_EPS = 1e-6
HC_EPS = 0.0
# Per row: sum of squares (2K), hc dots (2 hc K), weighted stream sum (2 hc hs).
FLOPS_PER_ROW = 2 * K * (1 + HC)
FLOPS_PER_ELEMENT = FLOPS_PER_ROW // HS
CHECK_REL_L2 = {torch.float32: 1e-3, torch.float16: 2e-2, torch.bfloat16: 5e-2}


def torch_fused_hc_head(x, hc_fn, hc_scale, hc_base):
    shape, dtype = x.size(), x.dtype
    xf = x.flatten(-2).float()
    rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + NORM_EPS)
    mixes = F.linear(xf, hc_fn) * rsqrt
    pre = torch.sigmoid(mixes * hc_scale + hc_base) + HC_EPS
    y = torch.sum(pre.unsqueeze(-1) * xf.view(shape), dim=-2)
    return y.to(dtype)


def measure(device: torch.device, dtype: torch.dtype, rows: int) -> dict:
    torch.manual_seed(0)
    x = torch.randn(rows, HC, HS, dtype=torch.float32, device=device).to(dtype)
    hc_fn = torch.randn(HC, K, dtype=torch.float32, device=device) * (1.0 / K**0.5)
    hc_scale = torch.tensor([0.5], dtype=torch.float32, device=device)
    hc_base = torch.randn(HC, dtype=torch.float32, device=device) * 0.1

    y = tinyops.fused_hc_head(x, hc_fn, hc_scale, hc_base, NORM_EPS, HC_EPS)
    ref = torch_fused_hc_head(x, hc_fn, hc_scale, hc_base)
    rel_l2 = float(
        torch.linalg.vector_norm(y.float() - ref.float())
        / torch.linalg.vector_norm(ref.float()).clamp_min(1e-6)
    )
    assert rel_l2 < CHECK_REL_L2[dtype], f"rel_l2={rel_l2:.4f}"

    flops = rows * FLOPS_PER_ROW
    elem = x.element_size()
    bytes_moved = (rows * K + rows * HS) * elem + HC * K * 4
    rep = max(3, min(1000, 100_000_000 // max(rows * K, 1)))
    t_ours = bench_ms(
        lambda: tinyops.fused_hc_head(x, hc_fn, hc_scale, hc_base, NORM_EPS, HC_EPS), 5, rep
    )
    t_torch = bench_ms(lambda: torch_fused_hc_head(x, hc_fn, hc_scale, hc_base), 5, rep)

    def metrics(t_ms: float) -> tuple[float, float]:
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tf_ours = metrics(t_ours)
    bw_torch, tf_torch = metrics(t_torch)
    return dict(
        n=rows,
        numel=rows,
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
                f"[{name}] rows={rows:>5,d}  "
                f"ours={r['t_ours']:.4f} ms ({r['bw_ours']:7.1f} GB/s, {r['tf_ours']:5.2f} TFLOPS)  "
                f"torch={r['t_torch']:.4f} ms ({r['bw_torch']:7.1f} GB/s)  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        f"fused_hc_head (hc={HC}, hidden={HIDDEN})",
        props,
        peak_bw,
        peak_tflops,
        FLOPS_PER_ELEMENT,
        "(rows x hc x hidden + rows x hidden) * elem_size + hc x hc x hidden * 4",
        results,
        "n",
        "rows",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        f"fused_hc_head benchmark (hc={HC}, hidden={HIDDEN})",
        props,
        results,
        "n",
        "rows (tokens)",
        "tinyops.fused_hc_head",
        "torch reference",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
