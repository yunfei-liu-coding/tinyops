"""Benchmark tinyops.linear_w8a8 decode (small M) against torch int8 + dequant.

Fixed Qwen3.5-style projection ``N = K = 4096``, sweeping ``M`` in
{1, 4, 8, 16, 32, 64} with per-token / per-channel scales and bias enabled.
The torch baseline uses ``torch._int_mm`` for M > 16 (it rejects M <= 16) and
an fp32 matmul for M <= 16, followed by a separate dequant + bias pass.

Run with::

    python benchmark/linear_w8a8/benchmark_decode.py [--device cuda:0]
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
from _bench_common import bench_ms, peak_int8_tops, peak_memory_bandwidth_gbs  # noqa: E402

OUT_FEATURES = 4096
IN_FEATURES = 4096
MS = [1, 4, 8, 16, 32, 64]
OUT_DTYPES = [("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)]
TOL = {
    torch.float32: dict(rtol=1e-5, atol=1e-5),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}


def torch_baseline(xq, xs, wq, ws, bias, out_dtype):
    if xq.shape[0] > 16:
        acc = torch._int_mm(xq, wq.t()).float()
    else:
        acc = xq.float() @ wq.float().t()
    scale = xs.reshape(-1, 1) * ws.reshape(1, -1)
    return (acc * scale + bias.float().reshape(1, -1)).to(out_dtype)


def measure(device: torch.device, out_dtype: torch.dtype, m: int) -> dict:
    torch.manual_seed(0)
    xq = torch.randint(-127, 128, (m, IN_FEATURES), dtype=torch.int8, device=device)
    xs = torch.rand(m, dtype=torch.float32, device=device) * 0.01 + 1e-4
    wq = torch.randint(-127, 128, (OUT_FEATURES, IN_FEATURES), dtype=torch.int8, device=device)
    ws = torch.rand(OUT_FEATURES, dtype=torch.float32, device=device) * 0.01 + 1e-4
    bias = torch.randn(OUT_FEATURES, dtype=torch.float32, device=device) * 0.1

    ours = tinyops.linear_w8a8(xq, xs, wq, ws, bias, out_dtype=out_dtype)
    ref = torch_baseline(xq, xs, wq, ws, bias, out_dtype)
    torch.testing.assert_close(ours, ref, **TOL[out_dtype])

    flops = 2 * m * OUT_FEATURES * IN_FEATURES
    # Decode is dominated by streaming the int8 weight matrix.
    bytes_moved = (
        m * IN_FEATURES
        + OUT_FEATURES * IN_FEATURES
        + m * 4
        + OUT_FEATURES * 4
        + OUT_FEATURES * 4
        + m * OUT_FEATURES * ours.element_size()
    )
    rep = max(20, min(300, 500_000_000 // (m * OUT_FEATURES * IN_FEATURES)))
    t_ours = bench_ms(
        lambda: tinyops.linear_w8a8(xq, xs, wq, ws, bias, out_dtype=out_dtype), 5, rep
    )
    t_torch = bench_ms(lambda: torch_baseline(xq, xs, wq, ws, bias, out_dtype), 5, rep)

    def metrics(t_ms: float) -> tuple[float, float]:
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tops_ours = metrics(t_ours)
    bw_torch, tops_torch = metrics(t_torch)
    return dict(
        m=m,
        numel=m * OUT_FEATURES,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw_ours,
        tops_ours=tops_ours,
        t_torch=t_torch,
        bw_torch=bw_torch,
        tops_torch=tops_torch,
        speedup=t_torch / t_ours,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)
    peak_tops = peak_int8_tops(props)

    results: dict[str, list[dict]] = {}
    for name, out_dtype in OUT_DTYPES:
        results[name] = []
        for m in MS:
            r = measure(device, out_dtype, m)
            results[name].append(r)
            print(
                f"[decode out={name}] M={m:>5,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:6.1f} GB/s, {r['tops_ours']:5.1f} TOPS = "
                f"{100.0 * r['tops_ours'] / peak_tops:4.1f}% roof)  "
                f"torch={r['t_torch']:.4f} ms ({r['bw_torch']:6.1f} GB/s)  "
                f"speedup={r['speedup']:.2f}x"
            )

    lines = [
        f"# Linear W8A8 Decode Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak HBM bandwidth: {peak_bw:.1f} GB/s",
        f"- Theoretical dense INT8 Tensor Core throughput (nominal clock): "
        f"{peak_tops:.2f} TOPS (8x FP32 FMA / 4x FP32-acc FP16 Tensor Core on GeForce Ampere)",
        "- Configuration: `N = K = 4096`, per-token x_scale, per-channel w_scale, fp32 bias",
        "- Torch baseline: `torch._int_mm` for M > 16, fp32 matmul for M <= 16 "
        "(torch._int_mm rejects M <= 16), both + separate dequant/bias pass",
        "- Effective FLOPs: `2 * M * N * K`; bytes: int8 x/w + fp32 scales/bias + out read/write",
    ]
    for name, _ in OUT_DTYPES:
        lines += [
            "",
            f"## out_dtype = {name}",
            "",
            "| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TOPS | tinyops %peak "
            "| torch (ms) | torch GB/s | torch TOPS | torch %peak | speedup |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in results[name]:
            lines.append(
                f"| {r['m']:,} | {r['numel']:,} | {r['mb']:.3f} "
                f"| {r['t_ours']:.4f} | {r['bw_ours']:.1f} | {r['tops_ours']:.1f} "
                f"| {100.0 * r['tops_ours'] / peak_tops:.1f}% "
                f"| {r['t_torch']:.4f} | {r['bw_torch']:.1f} | {r['tops_torch']:.1f} "
                f"| {100.0 * r['tops_torch'] / peak_tops:.1f}% | {r['speedup']:.2f}x |"
            )
    (BENCH_DIR / "decode_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Bandwidth plot (decode is weight-streaming bound)
    fig, axes = plt.subplots(1, len(OUT_DTYPES), figsize=(4.8 * len(OUT_DTYPES), 4.2), squeeze=False)
    for col, (name, _) in enumerate(OUT_DTYPES):
        rows = results[name]
        xs = [r["m"] for r in rows]
        ax = axes[0][col]
        ax.plot(xs, [r["bw_ours"] for r in rows], "o-", label="tinyops.linear_w8a8")
        ax.plot(xs, [r["bw_torch"] for r in rows], "s--", label="torch int8 + dequant")
        ax.axhline(peak_bw, color="gray", linestyle=":", label=f"HBM peak ({peak_bw:.0f} GB/s)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(MS)
        ax.set_xticklabels([str(m) for m in MS])
        ax.set_xlabel("M (tokens)")
        ax.set_ylabel("achieved bandwidth (GB/s)")
        ax.set_title(f"out={name}: decode bandwidth")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="lower right")
    fig.suptitle(f"Linear W8A8 decode (N = K = 4096) on {props.name}")
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "decode.png", dpi=150)
    plt.close(fig)

    # TOPS plot
    fig, axes = plt.subplots(1, len(OUT_DTYPES), figsize=(4.8 * len(OUT_DTYPES), 4.2), squeeze=False)
    for col, (name, _) in enumerate(OUT_DTYPES):
        rows = results[name]
        xs = [r["m"] for r in rows]
        ax = axes[0][col]
        ax.plot(xs, [r["tops_ours"] for r in rows], "o-", label="tinyops.linear_w8a8")
        ax.plot(xs, [r["tops_torch"] for r in rows], "s--", label="torch int8 + dequant")
        ax.axhline(peak_tops, color="gray", linestyle=":", label=f"int8 roof ({peak_tops:.0f} TOPS)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(MS)
        ax.set_xticklabels([str(m) for m in MS])
        ax.set_xlabel("M (tokens)")
        ax.set_ylabel("achieved TOPS")
        ax.set_title(f"out={name}: decode int8 GEMM")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="lower right")
    fig.suptitle(f"Linear W8A8 decode (N = K = 4096) on {props.name}")
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "decode_tops.png", dpi=150)
    plt.close(fig)
    print(
        f"wrote {BENCH_DIR / 'decode_results.md'}, {BENCH_DIR / 'decode.png'} "
        f"and {BENCH_DIR / 'decode_tops.png'}"
    )


if __name__ == "__main__":
    main()
