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


def peak_tensor_tflops(props) -> float:
    """Theoretical dense FP16/BF16 Tensor Core throughput with FP32 accumulation.

    On GeForce Ampere / Ada (sm_80/86/89, 128 FP32 lanes/SM) each SM sustains
    512 FLOPs/clk on the Tensor Cores with FP32 accumulation, i.e. 2x the
    256 FLOPs/clk/SM FP32 FMA rate returned by :func:`peak_fp32_tflops`
    (FP16 accumulation doubles this and sparsity doubles it again). Other
    architectures fall back to a 4x estimate.
    """
    if (props.major, props.minor) in ((8, 0), (8, 6), (8, 9)):
        return 2.0 * peak_fp32_tflops(props)
    return 4.0 * peak_fp32_tflops(props)


def peak_int8_tops(props) -> float:
    """Theoretical dense INT8 Tensor Core throughput.

    On GeForce Ampere / Ada (sm_80/86/89) each SM sustains 2048 INT8 ops/clk,
    i.e. 8x the 256 FLOPs/clk FP32 FMA rate returned by :func:`peak_fp32_tflops`
    (and 4x the FP32-accumulate FP16/BF16 Tensor Core rate reported by
    :func:`peak_tensor_tflops`). Other architectures fall back to 2x the
    FP16/BF16 Tensor Core roof.
    """
    if (props.major, props.minor) in ((8, 0), (8, 6), (8, 9)):
        return 4.0 * peak_tensor_tflops(props)
    return 2.0 * peak_tensor_tflops(props)


def dtype_peak_tflops(props, dtype: torch.dtype) -> float:
    """Compute roof for ``dtype``: Tensor Core roof for f16/bf16, FP32 FMA for f32."""
    if dtype in (torch.float16, torch.bfloat16):
        return peak_tensor_tflops(props)
    return peak_fp32_tflops(props)


def dtype_peak_label(dtype: torch.dtype) -> str:
    """Human-readable description of the compute roof used for ``dtype``."""
    if dtype in (torch.float16, torch.bfloat16):
        return "Tensor Core, FP32 accumulate"
    return "FP32 FMA"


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


def plot_tflops(
    path,
    title: str,
    props,
    results: dict,
    x_key: str,
    xlabel: str,
    ours_label: str,
    torch_label: str,
    peak_by_dtype: dict[str, float] | None = None,
) -> None:
    """Plot achieved TFLOPS vs ``x_key`` for each dtype (1 x 3 subplots).

    When ``peak_by_dtype`` is given, a dashed horizontal line marks the
    theoretical compute roof (Tensor Core for f16/bf16, FP32 FMA for f32) and
    the subplot title reports the best achieved fraction of that roof.
    """
    fig, axes = plt.subplots(1, len(DTYPES), figsize=(4.8 * len(DTYPES), 4.2), squeeze=False)
    for col, (name, _) in enumerate(DTYPES):
        rows = results[name]
        xs = [r[x_key] for r in rows]
        ax = axes[0][col]
        ax.plot(xs, [r["tf_ours"] for r in rows], "o-", label=ours_label)
        ax.plot(xs, [r["tf_torch"] for r in rows], "s--", label=torch_label)
        peak = peak_by_dtype.get(name) if peak_by_dtype else None
        if peak is not None:
            ax.axhline(
                peak, color="gray", linestyle=":", label=f"nominal roof ({peak:.1f} TFLOPS)"
            )
            best = max(max(r["tf_ours"] for r in rows), max(r["tf_torch"] for r in rows))
            subtitle = (
                f"{name}: {100.0 * best / peak:.1f}% of nominal roof ({peak:.1f} TFLOPS)"
            )
        else:
            subtitle = f"{name}: compute throughput"
        ax.set_xscale("log", base=2)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("achieved TFLOPS")
        ax.set_title(subtitle)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="lower right")
    fig.suptitle(f"{title} on {props.name}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def results_table(
    rows: list[dict], size_key: str, size_header: str, peak_tflops: float | None = None
) -> list[str]:
    if peak_tflops is None:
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
    lines = [
        f"| {size_header} | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS "
        "| tinyops %peak | torch (ms) | torch GB/s | torch TFLOPS | torch %peak | speedup |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r[size_key]:,} | {r['numel']:,} | {r['mb']:.3f} "
            f"| {r['t_ours']:.4f} | {r['bw_ours']:.1f} | {r['tf_ours']:.2f} "
            f"| {100.0 * r['tf_ours'] / peak_tflops:.1f}% "
            f"| {r['t_torch']:.4f} | {r['bw_torch']:.1f} | {r['tf_torch']:.2f} "
            f"| {100.0 * r['tf_torch'] / peak_tflops:.1f}% | {r['speedup']:.2f}x |"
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
    *,
    peak_by_dtype: dict[str, float] | None = None,
    peak_labels: dict[str, str] | None = None,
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
        peak = peak_by_dtype.get(name) if peak_by_dtype else None
        if peak is not None:
            label = (peak_labels or {}).get(name, "compute roof")
            lines += [
                f"- Compute roof (nominal clock): {peak:.2f} TFLOPS ({label})",
                "",
            ]
        lines += results_table(results[name], size_key, size_header, peak)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
