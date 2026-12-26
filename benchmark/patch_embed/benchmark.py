"""Benchmark tinyops.patch_embed against torch F.linear on flattened patches.

Run with::

    python benchmark/patch_embed/benchmark.py [--device cuda:0]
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
    plot_bandwidth,
    plot_tflops,
    write_results,
)

CHECK_TOL = {
    torch.float32: dict(rtol=1e-3, atol=1e-3),
    torch.float16: dict(rtol=4e-3, atol=4e-3),
    torch.bfloat16: dict(rtol=4e-2, atol=2e-2),
}

# Qwen3-VL-like patch embed: C=3, T=2, P=16, hidden=1152.
IN_FEATURES, OUT_FEATURES = 3 * 2 * 16 * 16, 1152
PATCHES = [256, 1024, 4096]
FLOPS_PER_ELEMENT = 2 * OUT_FEATURES


def measure(device: torch.device, dtype: torch.dtype, n: int) -> dict:
    torch.manual_seed(0)
    x = torch.randn(n, IN_FEATURES, dtype=torch.float32, device=device).to(dtype)
    w = torch.randn(OUT_FEATURES, IN_FEATURES, dtype=torch.float32, device=device).to(dtype)
    b = torch.randn(OUT_FEATURES, dtype=torch.float32, device=device).to(dtype)
    torch.testing.assert_close(
        tinyops.patch_embed(x, w, b), F.linear(x, w, b), **CHECK_TOL[dtype]
    )
    elem = x.element_size()
    bytes_moved = (n * IN_FEATURES + OUT_FEATURES * IN_FEATURES + n * OUT_FEATURES) * elem
    rep = max(20, min(500, 100_000 // n))
    t_ours = bench_ms(lambda: tinyops.patch_embed(x, w, b), 10, rep)
    t_torch = bench_ms(lambda: F.linear(x, w, b), 10, rep)

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    flops = 2 * n * IN_FEATURES * OUT_FEATURES
    return dict(
        n=n,
        numel=n * IN_FEATURES,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw(t_ours),
        tf_ours=flops / (t_ours * 1e-3) / 1e12,
        t_torch=t_torch,
        bw_torch=bw(t_torch),
        tf_torch=flops / (t_torch * 1e-3) / 1e12,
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
    peak_by_dtype = {name: dtype_peak_tflops(props, dtype) for name, dtype in DTYPES}
    peak_labels = {name: dtype_peak_label(dtype) for name, dtype in DTYPES}

    results: dict[str, list[dict]] = {}
    for name, dtype in DTYPES:
        results[name] = []
        peak = peak_by_dtype[name]
        for n in PATCHES:
            r = measure(device, dtype, n)
            results[name].append(r)
            print(
                f"[{name}] patches={n:>5,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s, {r['tf_ours']:6.2f} TFLOPS = "
                f"{100.0 * r['tf_ours'] / peak:4.1f}% roof)  torch={r['t_torch']:.4f} ms "
                f"({r['bw_torch']:7.1f} GB/s)  speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "Patch Embed",
        props,
        peak_bw,
        peak_tflops,
        FLOPS_PER_ELEMENT,
        "x + weight + output bytes (flattened patch path; GEMM delegated to linear)",
        results,
        "n",
        "patches",
        peak_by_dtype=peak_by_dtype,
        peak_labels=peak_labels,
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "Patch embed (K=1536, out=1152)",
        props,
        results,
        "n",
        "patches",
        "tinyops.patch_embed",
        "torch F.linear",
    )
    plot_tflops(
        BENCH_DIR / "benchmark_tflops.png",
        "Patch embed (K=1536, out=1152)",
        props,
        results,
        "n",
        "patches",
        "tinyops.patch_embed",
        "torch F.linear",
        peak_by_dtype=peak_by_dtype,
    )
    print(
        f"wrote {BENCH_DIR / 'benchmark.png'}, {BENCH_DIR / 'benchmark_tflops.png'} "
        f"and {BENCH_DIR / 'benchmark_results.md'}"
    )


if __name__ == "__main__":
    main()
