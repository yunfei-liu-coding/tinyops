"""Benchmark tinyops.rmsnorm against torch.nn.functional.rms_norm on CUDA.

Two sweeps are measured for float32 / float16 / bfloat16:

1. fixed hidden=4096, varying number of rows (total elements 4K ~ 64M)
2. fixed rows=4096, varying hidden size (512 ~ 16384)

Derives achieved memory bandwidth and compute throughput, then writes:

- ``benchmark/rmsnorm/benchmark.png``          (main sweep chart)
- ``benchmark/rmsnorm/benchmark_hidden.png``   (hidden sweep chart)
- ``benchmark/rmsnorm/benchmark_results.md``   (result tables)

Run with::

    python benchmark/rmsnorm/benchmark.py [--device cuda:0]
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

# RMSNorm per element: x*x (1) + sum add (1) + x*inv_rms (1) + *weight (1).
FLOPS_PER_ELEMENT = 4
EPS = 1e-5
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
MAIN_HIDDEN = 4096
MAIN_ROWS = [1, 16, 128, 256, 1024, 4096, 16384]
HIDDEN_ROWS = 4096
HIDDEN_SIZES = [512, 1024, 2048, 4096, 8192, 16384]


def peak_memory_bandwidth_gbs(props) -> float:
    """Theoretical HBM/GDDR bandwidth from clock rate and bus width."""
    return 2.0 * props.memory_clock_rate * 1e3 * (props.memory_bus_width / 8.0) / 1e9


def peak_fp32_tflops(props) -> float:
    """Theoretical FP32 FMA throughput (128 lanes/SM x 2 FLOPs per FMA)."""
    return props.multi_processor_count * 128 * 2 * props.clock_rate * 1e3 / 1e12


def torch_rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Reference PyTorch RMSNorm (falls back to a composite impl on torch < 2.4)."""
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (x.shape[-1],), weight, EPS)
    x_f = x.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + EPS)
    return ((x_f * inv_rms) * weight.float()).to(x.dtype)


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


def measure(
    device: torch.device,
    dtype: torch.dtype,
    rows: int,
    hidden: int,
) -> dict:
    elem_size = torch.empty((), dtype=dtype).element_size()
    x = (torch.randn(rows, hidden, dtype=torch.float32, device=device) * 2.0).to(dtype)
    weight = (torch.randn(hidden, dtype=torch.float32, device=device) * 0.1 + 1.0).to(dtype)
    ref = torch_rmsnorm(x, weight)
    torch.testing.assert_close(tinyops.rmsnorm(x, weight, EPS), ref, **TOLERANCES[dtype])

    numel = rows * hidden
    bytes_moved = (2 * numel + hidden) * elem_size
    flops = numel * FLOPS_PER_ELEMENT
    rep = max(20, min(2000, 200_000_000 // numel))
    warmup = 10

    t_ours = bench_ms(lambda: tinyops.rmsnorm(x, weight, EPS), warmup, rep)
    t_torch = bench_ms(lambda: torch_rmsnorm(x, weight), warmup, rep)

    def metrics(t_ms: float) -> tuple[float, float]:
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tf_ours = metrics(t_ours)
    bw_torch, tf_torch = metrics(t_torch)
    return dict(
        rows=rows,
        hidden=hidden,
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


def _write_rows_table(lines: list[str], rows: list[dict]) -> None:
    lines += [
        "| rows | hidden | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS "
        "| torch (ms) | torch GB/s | speedup |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['rows']:,} | {r['hidden']:,} | {r['numel']:,} | {r['mb']:.3f} "
            f"| {r['t_ours']:.4f} | {r['bw_ours']:.1f} | {r['tf_ours']:.2f} "
            f"| {r['t_torch']:.4f} | {r['bw_torch']:.1f} | {r['speedup']:.2f}x |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)
    peak_tflops = peak_fp32_tflops(props)

    main_results: dict[str, list[dict]] = {}
    hidden_results: dict[str, list[dict]] = {}
    for name, dtype in DTYPES:
        main_results[name] = []
        for rows in MAIN_ROWS:
            r = measure(device, dtype, rows, MAIN_HIDDEN)
            main_results[name].append(r)
            print(
                f"[{name}] rows={rows:>6,d} hidden={MAIN_HIDDEN}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s, {r['tf_ours']:5.2f} TFLOPS)  "
                f"torch={r['t_torch']:.4f} ms ({r['bw_torch']:7.1f} GB/s)  "
                f"speedup={r['speedup']:.2f}x"
            )
        hidden_results[name] = []
        for hidden in HIDDEN_SIZES:
            r = measure(device, dtype, HIDDEN_ROWS, hidden)
            hidden_results[name].append(r)
            print(
                f"[{name}] rows={HIDDEN_ROWS:,} hidden={hidden:>6,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms "
                f"({r['bw_torch']:7.1f} GB/s)  speedup={r['speedup']:.2f}x"
            )

    # ------------------------------------------------------------------ table
    lines = [
        f"# RMSNorm Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak bandwidth: {peak_bw:.1f} GB/s",
        f"- Theoretical peak FP32 FMA throughput: {peak_tflops:.2f} TFLOPS",
        f"- Effective FLOPs per element: {FLOPS_PER_ELEMENT} (x*x, sum, *inv_rms, *weight)",
        f"- Bytes moved: (2 * numel + hidden) * elem_size",
    ]
    for name, _ in DTYPES:
        lines += ["", f"## {name} — hidden={MAIN_HIDDEN}, varying rows", ""]
        _write_rows_table(lines, main_results[name])
        lines += ["", f"## {name} — rows={HIDDEN_ROWS}, varying hidden", ""]
        _write_rows_table(lines, hidden_results[name])
    (BENCH_DIR / "benchmark_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------ chart 1: main sweep
    fig, axes = plt.subplots(len(DTYPES), 2, figsize=(12.5, 4.1 * len(DTYPES)))
    for row_idx, (name, _) in enumerate(DTYPES):
        rows = main_results[name]
        numels = [r["numel"] for r in rows]
        ax_bw, ax_tf = axes[row_idx]

        ax_bw.plot(numels, [r["bw_ours"] for r in rows], "o-", label="tinyops.rmsnorm")
        ax_bw.plot(numels, [r["bw_torch"] for r in rows], "s--", label="torch F.rms_norm")
        ax_bw.axhline(
            peak_bw, color="gray", linestyle=":", label=f"HBM peak ({peak_bw:.0f} GB/s)"
        )
        ax_bw.set_xscale("log", base=2)
        ax_bw.set_xlabel(f"total elements (rows x {MAIN_HIDDEN})")
        ax_bw.set_ylabel("achieved bandwidth (GB/s)")
        ax_bw.set_title(f"{name}: memory bandwidth")
        ax_bw.grid(True, which="both", alpha=0.3)
        ax_bw.legend(loc="lower right")

        ax_tf.plot(numels, [r["tf_ours"] for r in rows], "o-", label="tinyops.rmsnorm")
        ax_tf.plot(numels, [r["tf_torch"] for r in rows], "s--", label="torch F.rms_norm")
        ax_tf.set_xscale("log", base=2)
        ax_tf.set_xlabel(f"total elements (rows x {MAIN_HIDDEN})")
        ax_tf.set_ylabel("achieved throughput (TFLOPS, {0} FLOPs/elem)".format(FLOPS_PER_ELEMENT))
        ax_tf.set_title(f"{name}: compute throughput")
        ax_tf.grid(True, which="both", alpha=0.3)
        ax_tf.legend(loc="upper left")

    fig.suptitle(f"RMSNorm benchmark (hidden={MAIN_HIDDEN}) on {props.name}")
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "benchmark.png", dpi=150)

    # ------------------------------------------------------------------ chart 2: hidden sweep
    fig2, axes2 = plt.subplots(1, len(DTYPES), figsize=(4.6 * len(DTYPES), 4.1))
    for col_idx, (name, _) in enumerate(DTYPES):
        rows = hidden_results[name]
        hiddens = [r["hidden"] for r in rows]
        ax = axes2[col_idx]
        ax.plot(hiddens, [r["bw_ours"] for r in rows], "o-", label="tinyops.rmsnorm")
        ax.plot(hiddens, [r["bw_torch"] for r in rows], "s--", label="torch F.rms_norm")
        ax.axhline(peak_bw, color="gray", linestyle=":", label=f"HBM peak ({peak_bw:.0f} GB/s)")
        ax.set_xscale("log", base=2)
        ax.set_xlabel(f"hidden size (rows={HIDDEN_ROWS})")
        ax.set_ylabel("achieved bandwidth (GB/s)")
        ax.set_title(f"{name}: bandwidth vs hidden")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="lower right")
    fig2.suptitle(f"RMSNorm hidden-size sweep (rows={HIDDEN_ROWS}) on {props.name}")
    fig2.tight_layout()
    fig2.savefig(BENCH_DIR / "benchmark_hidden.png", dpi=150)

    print(f"wrote {BENCH_DIR / 'benchmark.png'}, {BENCH_DIR / 'benchmark_hidden.png'} and "
          f"{BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
