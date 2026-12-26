"""Benchmark fused residual-add / Gemma RMSNorm / per-token int8 quantization.

Compares the three fused tinyops ops against composing the unfused operators
(``gemma_rmsnorm`` + ``torch`` add + ``quantize_per_token``) on CUDA.

Run with::

    python benchmark/add_gemma_rmsnorm/benchmark.py [--device cuda:0]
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
from _bench_common import DTYPES, TOLERANCES, bench_ms, peak_memory_bandwidth_gbs  # noqa: E402

EPS = 1e-6
HIDDEN = 4096
ROWS = [1, 16, 128, 1024, 4096]


def _unfused_add_norm(x, residual, weight):
    residual_out = x + residual
    return residual_out, tinyops.gemma_rmsnorm(residual_out.contiguous(), weight, EPS)


def _unfused_norm_quant(x, weight):
    return tinyops.quantize_per_token(tinyops.gemma_rmsnorm(x.contiguous(), weight, EPS))


def _unfused_add_norm_quant(x, residual, weight):
    residual_out = x + residual
    return residual_out, *_unfused_norm_quant(residual_out, weight)


def measure(device: torch.device, dtype: torch.dtype, rows: int) -> dict:
    torch.manual_seed(0)
    x = (torch.randn(rows, HIDDEN, dtype=torch.float32, device=device) * 2.0).to(dtype)
    residual = (torch.randn(rows, HIDDEN, dtype=torch.float32, device=device) * 2.0).to(dtype)
    weight = (torch.randn(HIDDEN, dtype=torch.float32, device=device) * 0.1).to(dtype)
    elem = x.element_size()
    numel = rows * HIDDEN
    rep = max(20, min(2000, 200_000_000 // numel))

    ro, normed = tinyops.add_gemma_rmsnorm(x, residual, weight, EPS)
    ref_ro, ref_normed = _unfused_add_norm(x, residual, weight)
    torch.testing.assert_close(ro, ref_ro, rtol=0, atol=0)
    torch.testing.assert_close(normed, ref_normed, **TOLERANCES[dtype])

    q, scale = tinyops.gemma_rmsnorm_quant(x, weight, EPS)
    ref_q, ref_scale = _unfused_norm_quant(x, weight)
    torch.testing.assert_close(q, ref_q, rtol=0, atol=0)
    torch.testing.assert_close(scale, ref_scale, rtol=1e-6, atol=1e-8)

    ro3, q3, scale3 = tinyops.add_gemma_rmsnorm_quant(x, residual, weight, EPS)
    ref_ro3, ref_q3, ref_scale3 = _unfused_add_norm_quant(x, residual, weight)
    torch.testing.assert_close(ro3, ref_ro3, rtol=0, atol=0)
    torch.testing.assert_close(q3, ref_q3, rtol=0, atol=0)
    torch.testing.assert_close(scale3, ref_scale3, rtol=1e-6, atol=1e-8)

    t_add = bench_ms(
        lambda: tinyops.add_gemma_rmsnorm(x, residual, weight, EPS), 10, rep
    )
    t_add_ref = bench_ms(lambda: _unfused_add_norm(x, residual, weight), 10, rep)
    t_nq = bench_ms(lambda: tinyops.gemma_rmsnorm_quant(x, weight, EPS), 10, rep)
    t_nq_ref = bench_ms(lambda: _unfused_norm_quant(x, weight), 10, rep)
    t_anq = bench_ms(
        lambda: tinyops.add_gemma_rmsnorm_quant(x, residual, weight, EPS), 10, rep
    )
    t_anq_ref = bench_ms(lambda: _unfused_add_norm_quant(x, residual, weight), 10, rep)

    # Minimal bytes for add+norm+quant: x + residual + weight read, residual_out
    # (elem) + q (1B) write + scale (4B).
    bytes_anq = (2 * numel + HIDDEN) * elem + numel * elem + numel + rows * 4
    return dict(
        rows=rows,
        t_add=t_add,
        t_add_ref=t_add_ref,
        t_nq=t_nq,
        t_nq_ref=t_nq_ref,
        t_anq=t_anq,
        t_anq_ref=t_anq_ref,
        bw_anq=bytes_anq / (t_anq * 1e-3) / 1e9,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)

    results: dict[str, list[dict]] = {}
    for name, dtype in DTYPES:
        results[name] = []
        for rows in ROWS:
            r = measure(device, dtype, rows)
            results[name].append(r)
            print(
                f"[{name}] rows={rows:>5,d} hidden={HIDDEN}  "
                f"add+norm {r['t_add']:.4f}/{r['t_add_ref']:.4f} ms "
                f"({r['t_add_ref'] / r['t_add']:.2f}x)  "
                f"norm+quant {r['t_nq']:.4f}/{r['t_nq_ref']:.4f} ms "
                f"({r['t_nq_ref'] / r['t_nq']:.2f}x)  "
                f"add+norm+quant {r['t_anq']:.4f}/{r['t_anq_ref']:.4f} ms "
                f"({r['t_anq_ref'] / r['t_anq']:.2f}x, {r['bw_anq']:.0f} GB/s)"
            )

    lines = [
        f"# Add Gemma RMSNorm / Gemma RMSNorm Quant Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak HBM bandwidth: {peak_bw:.1f} GB/s",
        f"- Configuration: hidden = {HIDDEN}, eps = {EPS}; baseline = unfused tinyops composition "
        "(`gemma_rmsnorm` + torch add + `quantize_per_token`)",
        "- Outputs verified against the unfused composition (residual_out exact, normed within dtype tolerance, "
        "q exact, scale within 1e-6).",
    ]
    for name, _ in DTYPES:
        lines += [
            "",
            f"## dtype = {name}",
            "",
            "| rows | add+norm (ms) fused / unfused | speedup | norm+quant (ms) fused / unfused "
            "| speedup | add+norm+quant (ms) fused / unfused | speedup | fused GB/s |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in results[name]:
            lines.append(
                f"| {r['rows']:,} | {r['t_add']:.4f} / {r['t_add_ref']:.4f} "
                f"| {r['t_add_ref'] / r['t_add']:.2f}x "
                f"| {r['t_nq']:.4f} / {r['t_nq_ref']:.4f} "
                f"| {r['t_nq_ref'] / r['t_nq']:.2f}x "
                f"| {r['t_anq']:.4f} / {r['t_anq_ref']:.4f} "
                f"| {r['t_anq_ref'] / r['t_anq']:.2f}x | {r['bw_anq']:.0f} |"
            )
    (BENCH_DIR / "benchmark_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
