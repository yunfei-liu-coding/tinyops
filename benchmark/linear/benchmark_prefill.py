"""Benchmark tinyops.linear prefill (large M) against torch F.linear (cuBLAS).

Fixed Qwen3.5-style projection ``N = K = 4096``, sweeping ``M`` in
{128, 512, 2048, 4096} with bias enabled.

Run with::

    python benchmark/linear/benchmark_prefill.py [--device cuda:0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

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
    write_results,
)

OUT_FEATURES = 4096
IN_FEATURES = 4096
MS = [128, 512, 2048, 4096]
FLOPS_PER_ROW = 2 * OUT_FEATURES * IN_FEATURES
TOL = {
    torch.float32: dict(rtol=1e-3, atol=1e-3),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}


def measure(device: torch.device, dtype: torch.dtype, m: int) -> dict:
    torch.manual_seed(0)
    x = torch.randn(m, IN_FEATURES, device=device, dtype=torch.float32).to(dtype)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES, device=device, dtype=torch.float32).to(dtype)
    bias = torch.randn(OUT_FEATURES, device=device, dtype=torch.float32).to(dtype)

    ours = tinyops.linear(x, weight, bias)
    # Compare against an fp32-accumulated reference: cuBLAS bf16 may use reduced
    # precision reduction by default, which is less accurate than fp32 accumulation.
    ref = (x.float() @ weight.float().T + bias.float()).to(dtype)
    torch.testing.assert_close(ours, ref, **TOL[dtype])

    bytes_moved = (
        m * IN_FEATURES + OUT_FEATURES * IN_FEATURES + OUT_FEATURES + m * OUT_FEATURES
    ) * x.element_size()
    flops = 2 * m * OUT_FEATURES * IN_FEATURES
    rep = max(5, min(100, 500_000_000 // (m * OUT_FEATURES * IN_FEATURES)))
    t_ours = bench_ms(lambda: tinyops.linear(x, weight, bias), 3, rep)
    t_torch = bench_ms(lambda: torch.nn.functional.linear(x, weight, bias), 3, rep)

    def metrics(t_ms: float) -> tuple[float, float]:
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tf_ours = metrics(t_ours)
    bw_torch, tf_torch = metrics(t_torch)
    return dict(
        m=m,
        numel=m,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw_ours,
        tf_ours=tf_ours,
        t_torch=t_torch,
        bw_torch=bw_torch,
        tf_torch=tf_torch,
        speedup=t_torch / t_ours,
    )


def plot_tflops(path: Path, props, results: dict) -> None:
    fig, axes = plt.subplots(1, len(DTYPES), figsize=(4.8 * len(DTYPES), 4.2), squeeze=False)
    for col, (name, _) in enumerate(DTYPES):
        rows = results[name]
        xs = [r["m"] for r in rows]
        ax = axes[0][col]
        ax.plot(xs, [r["tf_ours"] for r in rows], "o-", label="tinyops.linear (CUTLASS)")
        ax.plot(xs, [r["tf_torch"] for r in rows], "s--", label="torch F.linear (cuBLAS)")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("M (tokens)")
        ax.set_ylabel("achieved TFLOPS")
        ax.set_title(f"{name}: prefill GEMM throughput")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper left")
    fig.suptitle(f"Linear prefill benchmark (N = K = 4096, with bias) on {props.name}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
        for m in MS:
            r = measure(device, dtype, m)
            results[name].append(r)
            print(
                f"[prefill {name}] M={m:>5,d}  ours={r['t_ours']:.4f} ms "
                f"({r['tf_ours']:6.2f} TFLOPS, {r['bw_ours']:6.1f} GB/s)  "
                f"torch={r['t_torch']:.4f} ms ({r['tf_torch']:6.2f} TFLOPS)  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "prefill_results.md",
        "Linear Prefill (N = K = 4096)",
        props,
        peak_bw,
        peak_tflops,
        FLOPS_PER_ROW,
        "x + weight + bias + out read/write",
        results,
        "m",
        "M",
    )
    plot_tflops(BENCH_DIR / "prefill.png", props, results)
    print(f"wrote {BENCH_DIR / 'prefill_results.md'} and {BENCH_DIR / 'prefill.png'}")


if __name__ == "__main__":
    main()
