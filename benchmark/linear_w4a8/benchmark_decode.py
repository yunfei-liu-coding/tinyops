"""Benchmark tinyops.linear_w4a8 decode (small M) against torch dequant + linear.

Fixed projection ``N = K = 4096`` with AWQ group size 128 and per-token
per-group int8 activation quantization, sweeping ``M`` in {1, 4, 8, 16, 32, 64}.
The torch baseline dequantizes the AWQ int4 weights to bfloat16
(``tinyops.awq_dequantize``), dequantizes the int8 activations to bfloat16 and
runs ``F.linear`` on every call.

Run with::

    python benchmark/linear_w4a8/benchmark_decode.py [--device cuda:0]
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
GROUP_SIZE = 128
MS = [1, 4, 8, 16, 32, 64]
OUT_DTYPES = [("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)]
TOL = {
    torch.float32: dict(rtol=1e-4, atol=1e-3),
    torch.float16: dict(rtol=2e-3, atol=2e-2),
    torch.bfloat16: dict(rtol=2e-2, atol=5e-2),
}
AWQ_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


def torch_baseline(xq, xs, qw, ws, qz, bias, out_dtype):
    groups = ws.shape[0]
    w = tinyops.awq_dequantize(qw, ws.to(torch.bfloat16), qz)  # (K, N) bfloat16
    xs_exp = xs.repeat_interleave(IN_FEATURES // groups, dim=1)
    xf = (xq.float() * xs_exp).to(torch.bfloat16)
    y = torch.nn.functional.linear(xf, w.t(), bias.to(torch.bfloat16))
    return y.to(out_dtype)


def torch_reference(xq, xs, qw, ws, qz, bias, out_dtype):
    K, J = qw.shape
    N = J * 8
    groups = ws.shape[0]
    G = K // groups
    order = torch.tensor(AWQ_ORDER, dtype=torch.int64, device=qw.device)
    q = ((qw.to(torch.int64).unsqueeze(-1) >> (4 * order)) & 0xF).reshape(K, N)
    zp = ((qz.to(torch.int64).unsqueeze(-1) >> (4 * order)) & 0xF).reshape(groups, N)
    w_int = (q - zp.repeat_interleave(G, dim=0)).float()
    M = xq.shape[0]
    acc = torch.zeros(M, N, dtype=torch.float32, device=xq.device)
    xf = xq.float()
    for g in range(groups):
        sl = slice(g * G, (g + 1) * G)
        iacc = xf[:, sl] @ w_int[sl]
        acc += iacc * (ws[g].unsqueeze(0) * xs[:, g].unsqueeze(1))
    return (acc + bias.float().reshape(1, -1)).to(out_dtype)


def measure(device: torch.device, out_dtype: torch.dtype, m: int) -> dict:
    torch.manual_seed(0)
    x = (torch.randn(m, IN_FEATURES, dtype=torch.float32, device=device) * 0.5).to(
        torch.bfloat16
    )
    w = (torch.randn(OUT_FEATURES, IN_FEATURES, dtype=torch.float32, device=device) * 0.5).to(
        torch.bfloat16
    )
    qw, sc, qz = tinyops.quantize_awq_weight(w, GROUP_SIZE)
    ws = sc.float().contiguous()
    xq, xs = tinyops.quantize_per_token_group_int8(x, GROUP_SIZE)
    bias = torch.randn(OUT_FEATURES, dtype=torch.float32, device=device) * 0.1

    ours = tinyops.linear_w4a8(xq, xs, qw, ws, qz, bias, out_dtype=out_dtype)
    ref = torch_reference(xq, xs, qw, ws, qz, bias, out_dtype)
    torch.testing.assert_close(ours, ref, **TOL[out_dtype])

    flops = 2 * m * OUT_FEATURES * IN_FEATURES
    bytes_moved = (
        IN_FEATURES * OUT_FEATURES // 2
        + (IN_FEATURES // GROUP_SIZE) * OUT_FEATURES * 4
        + (IN_FEATURES // GROUP_SIZE) * OUT_FEATURES // 8 * 4
        + m * IN_FEATURES
        + m * (IN_FEATURES // GROUP_SIZE) * 4
        + OUT_FEATURES * 4
        + m * OUT_FEATURES * ours.element_size()
    )
    rep = max(20, min(300, 500_000_000 // (m * OUT_FEATURES * IN_FEATURES)))
    t_ours = bench_ms(
        lambda: tinyops.linear_w4a8(xq, xs, qw, ws, qz, bias, out_dtype=out_dtype), 5, rep
    )
    t_torch = bench_ms(lambda: torch_baseline(xq, xs, qw, ws, qz, bias, out_dtype), 5, rep)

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
                f"({r['bw_ours']:6.1f} GB/s, {r['tops_ours']:5.1f} TOPS)  "
                f"torch={r['t_torch']:.4f} ms ({r['bw_torch']:6.1f} GB/s)  "
                f"speedup={r['speedup']:.2f}x"
            )

    lines = [
        f"# Linear W4A8 Decode Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak HBM bandwidth: {peak_bw:.1f} GB/s",
        f"- Theoretical peak INT8 Tensor Core throughput (nominal clock): {peak_tops:.2f} TOPS",
        "- Configuration: `N = K = 4096`, AWQ group_size = 128, per-token per-group int8 activation, fp32 bias",
        "- Torch baseline: `tinyops.awq_dequantize` (AWQ int4 -> bfloat16) + activation dequant + `F.linear` per call",
        "- Effective FLOPs: `2 * M * N * K`; bytes: AWQ int4 weights + fp32 scales/qzeros + int8 x + x_scale + bias + out",
    ]
    for name, _ in OUT_DTYPES:
        lines += [
            "",
            f"## out_dtype = {name}",
            "",
            "| M | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TOPS "
            "| torch (ms) | torch GB/s | torch TOPS | speedup |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in results[name]:
            lines.append(
                f"| {r['m']:,} | {r['numel']:,} | {r['mb']:.3f} "
                f"| {r['t_ours']:.4f} | {r['bw_ours']:.1f} | {r['tops_ours']:.2f} "
                f"| {r['t_torch']:.4f} | {r['bw_torch']:.1f} | {r['tops_torch']:.2f} "
                f"| {r['speedup']:.2f}x |"
            )
    (BENCH_DIR / "decode_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, len(OUT_DTYPES), figsize=(4.8 * len(OUT_DTYPES), 4.2), squeeze=False)
    for col, (name, _) in enumerate(OUT_DTYPES):
        rows = results[name]
        xs = [r["m"] for r in rows]
        ax = axes[0][col]
        ax.plot(xs, [r["bw_ours"] for r in rows], "o-", label="tinyops.linear_w4a8")
        ax.plot(xs, [r["bw_torch"] for r in rows], "s--", label="torch dequant + linear")
        ax.axhline(peak_bw, color="gray", linestyle=":", label=f"HBM peak ({peak_bw:.0f} GB/s)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(MS)
        ax.set_xticklabels([str(m) for m in MS])
        ax.set_xlabel("M (tokens)")
        ax.set_ylabel("achieved bandwidth (GB/s)")
        ax.set_title(f"out={name}: decode bandwidth")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="lower right")
    fig.suptitle(f"Linear W4A8 decode (N = K = 4096, group = 128) on {props.name}")
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "decode.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(OUT_DTYPES), figsize=(4.8 * len(OUT_DTYPES), 4.2), squeeze=False)
    for col, (name, _) in enumerate(OUT_DTYPES):
        rows = results[name]
        xs = [r["m"] for r in rows]
        ax = axes[0][col]
        ax.plot(xs, [r["tops_ours"] for r in rows], "o-", label="tinyops.linear_w4a8")
        ax.plot(xs, [r["tops_torch"] for r in rows], "s--", label="torch dequant + linear")
        ax.axhline(peak_tops, color="gray", linestyle=":", label=f"int8 TC roof ({peak_tops:.0f} TOPS)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(MS)
        ax.set_xticklabels([str(m) for m in MS])
        ax.set_xlabel("M (tokens)")
        ax.set_ylabel("achieved TOPS")
        ax.set_title(f"out={name}: decode W4A8 GEMM")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="lower right")
    fig.suptitle(f"Linear W4A8 decode (N = K = 4096, group = 128) on {props.name}")
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "decode_tops.png", dpi=150)
    plt.close(fig)
    print(
        f"wrote {BENCH_DIR / 'decode_results.md'}, {BENCH_DIR / 'decode.png'} "
        f"and {BENCH_DIR / 'decode_tops.png'}"
    )


if __name__ == "__main__":
    main()
