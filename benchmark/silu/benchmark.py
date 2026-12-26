"""Benchmark tinyops.silu against torch.nn.functional.silu on CUDA.

Measures latency over a range of tensor sizes for float32 / float16 / bfloat16,
derives achieved memory bandwidth and compute throughput, then writes:

- ``benchmark/silu/benchmark.png``          (bandwidth & throughput vs. size chart)
- ``benchmark/silu/benchmark_results.md``   (per-size result tables)

Run with::

    python benchmark/silu/benchmark.py [--device cuda:0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tinyops  # noqa: E402

# SiLU = x / (1 + exp(-x)): neg, exp, add, div => 4 FLOPs per element
# (exp is counted as a single op; this is an estimate for the throughput axis).
FLOPS_PER_ELEMENT = 4
SIZES = [1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864]
DTYPES = [
    ("float32", torch.float32),
    ("float16", torch.float16),
    ("bfloat16", torch.bfloat16),
]
TOLERANCES = {
    torch.float32: dict(rtol=1e-5, atol=1e-5),
    torch.float16: dict(rtol=2e-3, atol=1e-3),
    torch.bfloat16: dict(rtol=1e-2, atol=1e-3),
}


def peak_memory_bandwidth_gbs(props) -> float:
    """Theoretical HBM/GDDR bandwidth from clock rate and bus width."""
    # memory_clock_rate is reported in kHz; two transfers per clock (DDR).
    return 2.0 * props.memory_clock_rate * 1e3 * (props.memory_bus_width / 8.0) / 1e9


def peak_fp32_tflops(props) -> float:
    """Theoretical FP32 FMA throughput (128 lanes/SM x 2 FLOPs per FMA)."""
    return props.multi_processor_count * 128 * 2 * props.clock_rate * 1e3 / 1e12


def bench_ms(fn, x: torch.Tensor, warmup: int, rep: int, trials: int = 5) -> float:
    """Median per-call latency in milliseconds over several timed trials."""
    for _ in range(warmup):
        fn(x)
    torch.cuda.synchronize()
    times = []
    for _ in range(trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(rep):
            fn(x)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / rep)
    times.sort()
    return times[len(times) // 2]


def run_benchmark(device: torch.device, dtype: torch.dtype) -> list[dict]:
    elem_size = torch.empty((), dtype=dtype).element_size()
    rows = []
    for numel in SIZES:
        x = (torch.randn(numel, dtype=torch.float32, device=device) * 4.0).to(dtype)
        torch.testing.assert_close(tinyops.silu(x), F.silu(x), **TOLERANCES[dtype])

        warmup = 10
        # Keep each timed trial at roughly a few milliseconds so tiny kernels
        # are not dominated by launch jitter.
        rep = max(20, min(2000, 200_000_000 // numel))
        bytes_moved = 2 * numel * elem_size
        flops = numel * FLOPS_PER_ELEMENT

        t_ours = bench_ms(tinyops.silu, x, warmup, rep)
        t_torch = bench_ms(F.silu, x, warmup, rep)

        def metrics(t_ms: float) -> tuple[float, float]:
            bw = bytes_moved / (t_ms * 1e-3) / 1e9
            tflops = flops / (t_ms * 1e-3) / 1e12
            return bw, tflops

        bw_ours, tf_ours = metrics(t_ours)
        bw_torch, tf_torch = metrics(t_torch)
        rows.append(
            dict(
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
        )
        print(
            f"[{dtype}] numel={numel:>10,d}  ours={t_ours:8.4f} ms ({bw_ours:7.1f} GB/s, "
            f"{tf_ours:5.2f} TFLOPS)  torch={t_torch:8.4f} ms ({bw_torch:7.1f} GB/s, "
            f"{tf_torch:5.2f} TFLOPS)  speedup={t_torch / t_ours:.2f}x"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)
    peak_tflops = peak_fp32_tflops(props)

    results = {name: run_benchmark(device, dtype) for name, dtype in DTYPES}

    # ------------------------------------------------------------------ table
    lines = [
        f"# SiLU Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak bandwidth: {peak_bw:.1f} GB/s",
        f"- Theoretical peak FP32 FMA throughput: {peak_tflops:.2f} TFLOPS",
        f"- Effective FLOPs per element: {FLOPS_PER_ELEMENT} (neg/exp/add/div)",
    ]
    for name, _ in DTYPES:
        lines += [
            "",
            f"## {name}",
            "",
            "| numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS "
            "| torch (ms) | torch GB/s | torch TFLOPS | speedup |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in results[name]:
            lines.append(
                f"| {r['numel']:,} | {r['mb']:.3f} | {r['t_ours']:.4f} | {r['bw_ours']:.1f} "
                f"| {r['tf_ours']:.2f} | {r['t_torch']:.4f} | {r['bw_torch']:.1f} "
                f"| {r['tf_torch']:.2f} | {r['speedup']:.2f}x |"
            )
    (BENCH_DIR / "benchmark_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------ chart
    fig, axes = plt.subplots(len(DTYPES), 2, figsize=(12.5, 4.1 * len(DTYPES)))
    for row_idx, (name, _) in enumerate(DTYPES):
        rows = results[name]
        numels = [r["numel"] for r in rows]
        ax_bw, ax_tf = axes[row_idx]

        ax_bw.plot(numels, [r["bw_ours"] for r in rows], "o-", label="tinyops.silu")
        ax_bw.plot(numels, [r["bw_torch"] for r in rows], "s--", label="torch F.silu")
        ax_bw.axhline(
            peak_bw, color="gray", linestyle=":", label=f"HBM peak ({peak_bw:.0f} GB/s)"
        )
        ax_bw.set_xscale("log", base=2)
        ax_bw.set_xlabel("tensor size (elements)")
        ax_bw.set_ylabel("achieved bandwidth (GB/s)")
        ax_bw.set_title(f"{name}: memory bandwidth")
        ax_bw.grid(True, which="both", alpha=0.3)
        ax_bw.legend(loc="lower right")

        ax_tf.plot(numels, [r["tf_ours"] for r in rows], "o-", label="tinyops.silu")
        ax_tf.plot(numels, [r["tf_torch"] for r in rows], "s--", label="torch F.silu")
        ax_tf.set_xscale("log", base=2)
        ax_tf.set_xlabel("tensor size (elements)")
        ax_tf.set_ylabel("achieved throughput (TFLOPS, {0} FLOPs/elem)".format(FLOPS_PER_ELEMENT))
        ax_tf.set_title(f"{name}: compute throughput")
        ax_tf.grid(True, which="both", alpha=0.3)
        ax_tf.legend(loc="upper left")
        ax_tf.text(
            0.97,
            0.06,
            f"FP32 FMA peak: {peak_tflops:.1f} TFLOPS\n(elementwise op is memory-bound)",
            transform=ax_tf.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="dimgray",
        )

    fig.suptitle(f"SiLU benchmark on {props.name}")
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "benchmark.png", dpi=150)
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
