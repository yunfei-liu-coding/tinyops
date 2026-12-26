"""Benchmark tinyops.linear_w4a16 prefill (large M) against torch dequant + linear.

Fixed projection ``N = K = 4096`` with AWQ group size 128, bfloat16 activation,
sweeping ``M`` in {128, 512, 2048, 4096}. The torch baseline dequantizes the
AWQ int4 weights to bfloat16 (``tinyops.awq_dequantize``) and runs
``F.linear`` on every call.

Run with::

    python benchmark/linear_w4a16/benchmark_prefill.py [--device cuda:0]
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
from _bench_common import bench_ms, peak_memory_bandwidth_gbs, peak_tensor_tflops  # noqa: E402

OUT_FEATURES = 4096
IN_FEATURES = 4096
GROUP_SIZE = 128
MS = [128, 512, 2048, 4096]
X_DTYPE = torch.bfloat16
OUT_DTYPES = [("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)]
TOL = {
    torch.float32: dict(rtol=1e-4, atol=1e-3),
    torch.float16: dict(rtol=2e-3, atol=2e-2),
    torch.bfloat16: dict(rtol=2e-2, atol=5e-2),
}


def torch_baseline(x, qw, sc, qz, bias, out_dtype):
    w = tinyops.awq_dequantize(qw, sc, qz)  # (K, N) in x dtype
    y = torch.nn.functional.linear(x, w.t(), bias.to(x.dtype))
    return y.to(out_dtype)


def torch_reference(x, qw, sc, qz, bias, out_dtype):
    w = tinyops.awq_dequantize(qw, sc, qz)  # (K, N) in x dtype
    y = x.float() @ w.float() + bias.float().reshape(1, -1)
    return y.to(out_dtype)


def measure(device: torch.device, out_dtype: torch.dtype, m: int) -> dict:
    torch.manual_seed(0)
    x = (torch.randn(m, IN_FEATURES, dtype=torch.float32, device=device) * 0.5).to(X_DTYPE)
    w = (torch.randn(OUT_FEATURES, IN_FEATURES, dtype=torch.float32, device=device) * 0.5).to(
        X_DTYPE
    )
    qw, sc, qz = tinyops.quantize_awq_weight(w, GROUP_SIZE)
    bias = torch.randn(OUT_FEATURES, dtype=torch.float32, device=device) * 0.1

    ours = tinyops.linear_w4a16(x, qw, sc, qz, bias, out_dtype=out_dtype)
    ref = torch_reference(x, qw, sc, qz, bias, out_dtype)
    torch.testing.assert_close(ours, ref, **TOL[out_dtype])

    flops = 2 * m * OUT_FEATURES * IN_FEATURES
    # Minimal algorithmic bytes: AWQ int4 weights + scales/qzeros + activation + out.
    bytes_moved = (
        IN_FEATURES * OUT_FEATURES // 2
        + (IN_FEATURES // GROUP_SIZE) * OUT_FEATURES * sc.element_size()
        + (IN_FEATURES // GROUP_SIZE) * OUT_FEATURES // 8 * 4
        + m * IN_FEATURES * x.element_size()
        + OUT_FEATURES * 4
        + m * OUT_FEATURES * ours.element_size()
    )
    rep = max(5, min(100, 1_000_000_000 // (m * OUT_FEATURES * IN_FEATURES)))
    t_ours = bench_ms(
        lambda: tinyops.linear_w4a16(x, qw, sc, qz, bias, out_dtype=out_dtype), 3, rep
    )
    t_torch = bench_ms(lambda: torch_baseline(x, qw, sc, qz, bias, out_dtype), 3, rep)

    def tflops(t_ms: float) -> float:
        return flops / (t_ms * 1e-3) / 1e12

    return dict(
        m=m,
        numel=m * OUT_FEATURES,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        tf_ours=tflops(t_ours),
        t_torch=t_torch,
        tf_torch=tflops(t_torch),
        speedup=t_torch / t_ours,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)
    peak_tf = peak_tensor_tflops(props)

    results: dict[str, list[dict]] = {}
    for name, out_dtype in OUT_DTYPES:
        results[name] = []
        for m in MS:
            r = measure(device, out_dtype, m)
            results[name].append(r)
            print(
                f"[prefill out={name}] M={m:>5,d}  ours={r['t_ours']:.4f} ms "
                f"({r['tf_ours']:6.2f} TFLOPS = {100.0 * r['tf_ours'] / peak_tf:5.1f}% roof)  "
                f"torch={r['t_torch']:.4f} ms ({r['tf_torch']:6.2f} TFLOPS)  "
                f"speedup={r['speedup']:.2f}x"
            )

    lines = [
        f"# Linear W4A16 Prefill Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak HBM bandwidth: {peak_bw:.1f} GB/s",
        f"- Theoretical peak FP16/BF16 Tensor Core throughput (nominal clock): {peak_tf:.2f} TFLOPS",
        "- Configuration: `N = K = 4096`, AWQ group_size = 128, bfloat16 activation, fp32 bias",
        "- Torch baseline: `tinyops.awq_dequantize` (AWQ int4 -> bfloat16) + `F.linear` per call",
        "- Effective FLOPs: `2 * M * N * K`",
    ]
    for name, _ in OUT_DTYPES:
        lines += [
            "",
            f"## out_dtype = {name}",
            "",
            "| M | numel | bytes (MB) | tinyops (ms) | tinyops TFLOPS | tinyops %peak "
            "| torch (ms) | torch TFLOPS | torch %peak | speedup |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in results[name]:
            lines.append(
                f"| {r['m']:,} | {r['numel']:,} | {r['mb']:.3f} "
                f"| {r['t_ours']:.4f} | {r['tf_ours']:.2f} "
                f"| {100.0 * r['tf_ours'] / peak_tf:.1f}% "
                f"| {r['t_torch']:.4f} | {r['tf_torch']:.2f} "
                f"| {100.0 * r['tf_torch'] / peak_tf:.1f}% | {r['speedup']:.2f}x |"
            )
    (BENCH_DIR / "prefill_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, len(OUT_DTYPES), figsize=(4.8 * len(OUT_DTYPES), 4.2), squeeze=False)
    for col, (name, _) in enumerate(OUT_DTYPES):
        rows = results[name]
        xs = [r["m"] for r in rows]
        ax = axes[0][col]
        ax.plot(xs, [r["tf_ours"] for r in rows], "o-", label="tinyops.linear_w4a16")
        ax.plot(xs, [r["tf_torch"] for r in rows], "s--", label="torch dequant + linear")
        ax.axhline(peak_tf, color="gray", linestyle=":", label=f"f16 TC roof ({peak_tf:.0f} TFLOPS)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(MS)
        ax.set_xticklabels([str(m) for m in MS])
        ax.set_xlabel("M (tokens)")
        ax.set_ylabel("achieved TFLOPS")
        ax.set_title(f"out={name}: prefill W4A16 GEMM")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="lower right")
    fig.suptitle(f"Linear W4A16 prefill (N = K = 4096, group = 128) on {props.name}")
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "prefill_tflops.png", dpi=150)
    plt.close(fig)
    print(f"wrote {BENCH_DIR / 'prefill_results.md'} and {BENCH_DIR / 'prefill_tflops.png'}")


if __name__ == "__main__":
    main()
