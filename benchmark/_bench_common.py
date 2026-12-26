"""Shared helpers for the per-operator benchmark scripts under ``benchmark/``."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

DTYPES = [
    ("float32", torch.float32),
    ("float16", torch.float16),
    ("bfloat16", torch.bfloat16),
]
TOLERANCES = {
    torch.float32: dict(rtol=1e-5, atol=1e-5),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}


def peak_memory_bandwidth_gbs(props) -> float:
    """Theoretical HBM/GDDR bandwidth from clock rate and bus width."""
    return 2.0 * props.memory_clock_rate * 1e3 * (props.memory_bus_width / 8.0) / 1e9


def peak_fp32_tflops(props) -> float:
    """Theoretical FP32 FMA throughput (128 lanes/SM x 2 FLOPs per FMA)."""
    return props.multi_processor_count * 128 * 2 * props.clock_rate * 1e3 / 1e12


def bench_ms(fn, warmup: int, rep: int, trials: int = 5) -> float:
    """Median per-call latency in milliseconds over several timed trials."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(rep):
            fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / rep)
    times.sort()
    return times[len(times) // 2]


def plot_bandwidth(
    path,
    title: str,
    props,
    results: dict,
    x_key: str,
    xlabel: str,
    ours_label: str,
    torch_label: str,
) -> None:
    """Plot achieved bandwidth vs ``x_key`` for each dtype (1 x 3 subplots)."""
    peak_bw = peak_memory_bandwidth_gbs(props)
    fig, axes = plt.subplots(1, len(DTYPES), figsize=(4.8 * len(DTYPES), 4.2), squeeze=False)
    for col, (name, _) in enumerate(DTYPES):
        rows = results[name]
        xs = [r[x_key] for r in rows]
        ax = axes[0][col]
        ax.plot(xs, [r["bw_ours"] for r in rows], "o-", label=ours_label)
        ax.plot(xs, [r["bw_torch"] for r in rows], "s--", label=torch_label)
        ax.axhline(peak_bw, color="gray", linestyle=":", label=f"HBM peak ({peak_bw:.0f} GB/s)")
        ax.set_xscale("log", base=2)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("achieved bandwidth (GB/s)")
        ax.set_title(f"{name}: memory bandwidth")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="lower right")
    fig.suptitle(f"{title} on {props.name}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def results_table(rows: list[dict], size_key: str, size_header: str) -> list[str]:
    lines = [
        f"| {size_header} | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS "
        "| torch (ms) | torch GB/s | speedup |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r[size_key]:,} | {r['numel']:,} | {r['mb']:.3f} "
            f"| {r['t_ours']:.4f} | {r['bw_ours']:.1f} | {r['tf_ours']:.2f} "
            f"| {r['t_torch']:.4f} | {r['bw_torch']:.1f} | {r['speedup']:.2f}x |"
        )
    return lines


def write_results(
    path,
    title: str,
    props,
    peak_bw: float,
    peak_tflops: float,
    flops_per_element: int,
    bytes_desc: str,
    results: dict,
    size_key: str,
    size_header: str,
) -> None:
    lines = [
        f"# {title} Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak bandwidth: {peak_bw:.1f} GB/s",
        f"- Theoretical peak FP32 FMA throughput: {peak_tflops:.2f} TFLOPS",
        f"- Effective FLOPs per element: {flops_per_element}",
        f"- Bytes moved: {bytes_desc}",
    ]
    for name, _ in DTYPES:
        lines += ["", f"## {name}", ""]
        lines += results_table(results[name], size_key, size_header)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
