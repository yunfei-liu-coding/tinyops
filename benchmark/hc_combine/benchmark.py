"""Benchmark tinyops.hc_combine / hc_combine_norm against PyTorch eager on CUDA.

Shape follows Qwen4 mHC: ``hc = 4`` streams of ``hidden = 2560``
(K = 10240). ``hc_combine`` is benchmarked into ``benchmark_results.md`` /
``benchmark.png``; ``hc_combine_norm`` (combine + per-branch GemmaRMSNorm)
into ``benchmark_norm_results.md`` / ``benchmark_norm.png``.

Run with::

    python benchmark/hc_combine/benchmark.py [--device cuda:0]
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

HIDDEN = 2560
HC = 4
HS = HIDDEN
K = HC * HS
ROWS = [1, 4, 16, 64, 256, 1024, 4096]
EPS = 1e-6
# Per residual element: gate dot (2 * hc), residual + gate * block (2);
# the fused RMSNorm adds sum of squares (2) and normalize / affine (2).
FLOPS_COMBINE = 2 * HC + 2
FLOPS_COMBINE_NORM = 2 * HC + 6
CHECK_REL_L2 = {torch.float32: 1e-3, torch.float16: 2e-2, torch.bfloat16: 5e-2}


def torch_hc_combine(block, residual, normed, inject):
    hc = inject.shape[0]
    hs = block.shape[-1]
    gate = 2.0 * torch.sigmoid(normed @ inject.t() / hc)
    r = residual.unflatten(-1, (hc, hs))
    out = r + gate.unsqueeze(-1) * block.unsqueeze(-2)
    return out.flatten(-2)


def torch_hc_combine_norm(block, residual, normed, inject, weight, eps=1e-6):
    combined = torch_hc_combine(block, residual, normed, inject)
    hc = inject.shape[0]
    hs = block.shape[-1]
    v = combined.float().unflatten(-1, (hc, hs))
    inv_rms = torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + eps)
    w = 1.0 + weight.float().unflatten(-1, (hc, hs))
    normalized = (v * inv_rms * w).flatten(-2).to(combined.dtype)
    return combined, normalized


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.linalg.vector_norm(a.float() - b.float())
        / torch.linalg.vector_norm(b.float()).clamp_min(1e-6)
    )


def measure(device: torch.device, dtype: torch.dtype, rows: int, fused_norm: bool) -> dict:
    torch.manual_seed(0)
    block = (torch.randn(rows, HS, dtype=torch.float32, device=device) * 0.5).to(dtype)
    residual = torch.randn(rows, K, dtype=torch.float32, device=device).to(dtype)
    normed = torch.randn(rows, K, dtype=torch.float32, device=device).to(dtype)
    inject = (torch.randn(HC, K, dtype=torch.float32, device=device) * (1.0 / K**0.5)).to(dtype)
    weight = (torch.randn(K, dtype=torch.float32, device=device) * 0.1).to(dtype)

    if fused_norm:
        out = tinyops.hc_combine_norm(block, residual, normed, inject, weight, HC, EPS)
        ref = torch_hc_combine_norm(block, residual, normed, inject, weight, EPS)
        for a, b in zip(out, ref):
            rel_l2 = _rel_l2(a, b)
            assert rel_l2 < CHECK_REL_L2[dtype], f"rel_l2={rel_l2:.4f}"
    else:
        out = tinyops.hc_combine(block, residual, normed, inject, HC)
        ref = torch_hc_combine(block, residual, normed, inject)
        rel_l2 = _rel_l2(out, ref)
        assert rel_l2 < CHECK_REL_L2[dtype], f"rel_l2={rel_l2:.4f}"

    numel = rows * K
    elem = residual.element_size()
    if fused_norm:
        bytes_moved = (4 * numel + rows * HS + HC * K + K) * elem
        flops = numel * FLOPS_COMBINE_NORM
        fn_ours = lambda: tinyops.hc_combine_norm(block, residual, normed, inject, weight, HC, EPS)
        fn_torch = lambda: torch_hc_combine_norm(block, residual, normed, inject, weight, EPS)
    else:
        bytes_moved = (3 * numel + rows * HS + HC * K) * elem
        flops = numel * FLOPS_COMBINE
        fn_ours = lambda: tinyops.hc_combine(block, residual, normed, inject, HC)
        fn_torch = lambda: torch_hc_combine(block, residual, normed, inject)

    rep = max(3, min(1000, 100_000_000 // max(numel, 1)))
    t_ours = bench_ms(fn_ours, 5, rep)
    t_torch = bench_ms(fn_torch, 5, rep)

    def metrics(t_ms: float) -> tuple[float, float]:
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tf_ours = metrics(t_ours)
    bw_torch, tf_torch = metrics(t_torch)
    return dict(
        n=rows,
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


def run_suite(device: torch.device, props, fused_norm: bool) -> None:
    peak_bw = peak_memory_bandwidth_gbs(props)
    peak_tflops = peak_fp32_tflops(props)
    op_name = "hc_combine_norm" if fused_norm else "hc_combine"
    results: dict[str, list[dict]] = {}
    for name, dtype in DTYPES:
        results[name] = []
        for rows in ROWS:
            r = measure(device, dtype, rows, fused_norm)
            results[name].append(r)
            print(
                f"[{name}] {op_name} rows={rows:>5,d}  "
                f"ours={r['t_ours']:.4f} ms ({r['bw_ours']:7.1f} GB/s)  "
                f"torch={r['t_torch']:.4f} ms ({r['bw_torch']:7.1f} GB/s)  "
                f"speedup={r['speedup']:.2f}x"
            )

    if fused_norm:
        title = f"hc_combine_norm (hc={HC}, hidden={HIDDEN})"
        bytes_desc = "(4 * numel + rows x hidden + hc x K + K) * elem_size"
        flops_per_element = FLOPS_COMBINE_NORM
        md_name, png_name = "benchmark_norm_results.md", "benchmark_norm.png"
    else:
        title = f"hc_combine (hc={HC}, hidden={HIDDEN})"
        bytes_desc = "(3 * numel + rows x hidden + hc x K) * elem_size"
        flops_per_element = FLOPS_COMBINE
        md_name, png_name = "benchmark_results.md", "benchmark.png"

    write_results(
        BENCH_DIR / md_name,
        title,
        props,
        peak_bw,
        peak_tflops,
        flops_per_element,
        bytes_desc,
        results,
        "rows",
        "rows",
    )
    plot_bandwidth(
        BENCH_DIR / png_name,
        f"{title} benchmark",
        props,
        results,
        "rows",
        "rows (tokens)",
        f"tinyops.{op_name}",
        "torch reference",
    )
    print(f"wrote {BENCH_DIR / png_name} and {BENCH_DIR / md_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    run_suite(device, props, fused_norm=False)
    run_suite(device, props, fused_norm=True)


if __name__ == "__main__":
    main()
