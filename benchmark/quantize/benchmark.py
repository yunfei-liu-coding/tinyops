"""Benchmark int8 quantization / dequantization operators.

Covers ``quantize_per_token``, ``quantize_per_channel``, ``dequantize`` and
``silu_and_mul_quant`` against eager PyTorch reference implementations, with
fixed feature width ``K = 4096`` and sweeping the row count in {1024, 4096}.

Run with::

    python benchmark/quantize/benchmark.py [--device cuda:0]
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
for _p in (str(ROOT), str(BENCH_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tinyops  # noqa: E402
from _bench_common import bench_ms, peak_memory_bandwidth_gbs  # noqa: E402

K = 4096
ROWS = [1024, 4096]
DTYPES = [("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)]
OPS = ["quantize_per_token", "quantize_per_channel", "dequantize", "silu_and_mul_quant"]


def ref_quantize(x: torch.Tensor):
    xf = x.float()
    absmax = xf.abs().amax(dim=-1)
    scale = absmax / 127.0
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(xf / safe.unsqueeze(-1)).clamp(-127, 127)
    q = torch.where(scale.unsqueeze(-1) > 0, q, torch.zeros_like(q))
    return q.to(torch.int8), scale


def make_fn(op: str, device: torch.device, dtype: torch.dtype, rows: int):
    torch.manual_seed(0)
    if op in ("quantize_per_token", "quantize_per_channel"):
        x = torch.randn(rows, K, dtype=torch.float32, device=device).to(dtype)
        fn = getattr(tinyops, op)
        t_fn = lambda: fn(x)  # noqa: E731
        ref_fn = lambda: ref_quantize(x)  # noqa: E731
        bytes_moved = rows * K * (x.element_size() + 1) + rows * 4
    elif op == "dequantize":
        q = torch.randint(-127, 128, (rows, K), dtype=torch.int8, device=device)
        scale = torch.rand(rows, dtype=torch.float32, device=device) * 0.02 + 0.001
        t_fn = lambda: tinyops.dequantize(q, scale, out_dtype=dtype)  # noqa: E731
        ref_fn = lambda: (q.float() * scale.unsqueeze(-1)).to(dtype)  # noqa: E731
        bytes_moved = rows * K * (1 + torch.tensor([], dtype=dtype).element_size()) + rows * 4
    else:
        gate = torch.randn(rows, K, dtype=torch.float32, device=device).to(dtype)
        up = torch.randn(rows, K, dtype=torch.float32, device=device).to(dtype)
        t_fn = lambda: tinyops.silu_and_mul_quant(gate, up)  # noqa: E731
        ref_fn = lambda: ref_quantize(F.silu(gate) * up)  # noqa: E731
        bytes_moved = rows * K * (2 * gate.element_size() + 1) + rows * 4
    return t_fn, ref_fn, bytes_moved


def measure(op: str, device: torch.device, dtype: torch.dtype, rows: int) -> dict:
    t_fn, ref_fn, bytes_moved = make_fn(op, device, dtype, rows)
    t_ours = bench_ms(t_fn, 3, max(5, min(100, 200_000_000 // (rows * K))))
    t_torch = bench_ms(ref_fn, 3, max(5, min(100, 200_000_000 // (rows * K))))
    bw_ours = bytes_moved / (t_ours * 1e-3) / 1e9
    bw_torch = bytes_moved / (t_torch * 1e-3) / 1e9
    return dict(
        rows=rows,
        numel=rows * K,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw_ours,
        t_torch=t_torch,
        bw_torch=bw_torch,
        speedup=t_torch / t_ours,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)

    results: dict[str, dict[str, list[dict]]] = {op: {} for op in OPS}
    for op in OPS:
        for name, dtype in DTYPES:
            results[op][name] = []
            for rows in ROWS:
                r = measure(op, device, dtype, rows)
                results[op][name].append(r)
                print(
                    f"[{op} {name}] rows={rows:>5,d}  ours={r['t_ours']:.4f} ms "
                    f"({r['bw_ours']:6.1f} GB/s)  torch={r['t_torch']:.4f} ms "
                    f"({r['bw_torch']:6.1f} GB/s)  speedup={r['speedup']:.2f}x"
                )

    lines = [
        f"# Quantize / Dequantize Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak HBM bandwidth: {peak_bw:.1f} GB/s",
        f"- Configuration: `K = {K}`, rows in {{{', '.join(str(r) for r in ROWS)}}}",
        "- Bytes moved: algorithmic minimum (read inputs once + write outputs; "
        "row kernels read inputs in two passes, second pass hits L1/L2)",
    ]
    for op in OPS:
        lines += ["", f"## {op}", ""]
        for name, _ in DTYPES:
            lines += [
                f"### {name}",
                "",
                "| rows | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | torch (ms) "
                "| torch GB/s | speedup |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in results[op][name]:
                lines.append(
                    f"| {r['rows']:,} | {r['numel']:,} | {r['mb']:.3f} "
                    f"| {r['t_ours']:.4f} | {r['bw_ours']:.1f} "
                    f"| {r['t_torch']:.4f} | {r['bw_torch']:.1f} | {r['speedup']:.2f}x |"
                )
            lines.append("")
    (BENCH_DIR / "benchmark_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Plot bf16 bandwidth per op (2 x 2 subplots)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.4), squeeze=False)
    for idx, op in enumerate(OPS):
        ax = axes[idx // 2][idx % 2]
        for name in ("float32", "float16", "bfloat16"):
            rows = results[op][name]
            xs = [r["rows"] for r in rows]
            ax.plot(xs, [r["bw_ours"] for r in rows], "o-", label=f"tinyops {name}")
            ax.plot(xs, [r["bw_torch"] for r in rows], "s--", label=f"torch {name}")
        ax.axhline(peak_bw, color="gray", linestyle=":", label=f"HBM peak ({peak_bw:.0f} GB/s)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ROWS)
        ax.set_xticklabels([str(r) for r in ROWS])
        ax.set_xlabel("rows")
        ax.set_ylabel("achieved bandwidth (GB/s)")
        ax.set_title(f"{op}: memory bandwidth")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper left", fontsize=7)
    fig.suptitle(f"Int8 quantize / dequantize on {props.name}")
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "benchmark_bandwidth.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
