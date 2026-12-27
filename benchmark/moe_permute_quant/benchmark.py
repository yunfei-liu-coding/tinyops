"""Benchmark tinyops.moe_permute_quant against the unfused permute + quantize pipeline.

Shape follows Qwen4-35B-A3B MoE: ``hidden=2560``, ``experts=64``, ``topk=8``,
``block_m=64``, tokens swept from decode (1) to chunked prefill (512).
Both per-token (``group_size=0``) and per-token-group (``group_size=128``)
int8 quantization are measured.

Run with::

    python benchmark/moe_permute_quant/benchmark.py [--device cuda:0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parents[1]
for _p in (str(ROOT), str(BENCH_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tinyops  # noqa: E402
from _bench_common import DTYPES, bench_ms, peak_memory_bandwidth_gbs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

HIDDEN = 2560
EXPERTS = 64
TOPK = 8
BLOCK_M = 64
GROUP_SIZES = [0, 128]
TOKENS = [1, 8, 32, 128, 512]


def measure(device, dtype, tokens, group_size):
    torch.manual_seed(0)
    topk_ids = torch.randint(0, EXPERTS, (tokens, TOPK), device=device, dtype=torch.int32)
    sorted_ids, _, _ = tinyops.moe_align_block_size(topk_ids, EXPERTS, BLOCK_M)
    P = sorted_ids.numel()
    x = (torch.randn(tokens, HIDDEN, device=device) * 0.5).to(dtype)

    def fn_ours():
        return tinyops.moe_permute_quant(x, sorted_ids, TOPK, group_size=group_size)

    def fn_unfused():
        xp = tinyops.moe_permute(x, sorted_ids, TOPK)
        if group_size == 0:
            return tinyops.quantize_per_token(xp)
        return tinyops.quantize_per_token_group_int8(xp, group_size)

    q_ours, s_ours = fn_ours()
    q_ref, s_ref = fn_unfused()
    assert torch.equal(q_ours, q_ref)
    torch.testing.assert_close(s_ours, s_ref, rtol=1e-6, atol=1e-7)

    elem = x.element_size()
    groups = 1 if group_size == 0 else HIDDEN // group_size
    bytes_moved = P * HIDDEN * elem + P * HIDDEN * 1 + P * groups * 4
    rep = max(5, min(100, 2_000_000 // max(P, 1)))
    t_ours = bench_ms(fn_ours, 5, rep)
    t_ref = bench_ms(fn_unfused, 5, rep)
    return dict(
        n=tokens,
        padded_rows=P,
        t_ours=t_ours,
        t_ref=t_ref,
        bw_ours=bytes_moved / (t_ours * 1e-3) / 1e9,
        speedup=t_ref / t_ours,
        mb=bytes_moved / 1e6,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)

    results = {}
    for group_size in GROUP_SIZES:
        for dtype_name, dtype in DTYPES:
            rows = []
            for tokens in TOKENS:
                r = measure(device, dtype, tokens, group_size)
                rows.append(r)
                print(
                    f"[G={group_size:<3d} {dtype_name}] tokens={tokens:>3,d} "
                    f"P={r['padded_rows']:>5,d}  ours={r['t_ours']:.4f} ms "
                    f"({r['bw_ours']:7.1f} GB/s)  unfused={r['t_ref']:.4f} ms  "
                    f"speedup={r['speedup']:.2f}x"
                )
            results[(group_size, dtype_name)] = rows

    lines = [
        f"# moe_permute_quant Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak bandwidth: {peak_bw:.1f} GB/s",
        f"- Shape: `hidden={HIDDEN}`, `experts={EXPERTS}`, `topk={TOPK}`, "
        f"`block_m={BLOCK_M}`, tokens in `{TOKENS}`",
        "- Fused bytes: padded rows * (read hidden row + write int8 q + write fp32 scale)",
        "- Baseline: `moe_permute` + `quantize_per_token` / `quantize_per_token_group_int8` "
        "(materializes the permuted tensor)",
    ]
    for group_size in GROUP_SIZES:
        title = "per-token (group_size=0)" if group_size == 0 else f"per-token-group (group_size={group_size})"
        lines += ["", f"## {title}", ""]
        for dtype_name, _ in DTYPES:
            lines += [
                "",
                f"### {dtype_name}",
                "",
                "| tokens | padded rows | tinyops (ms) | unfused (ms) | speedup | tinyops GB/s |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
            for r in results[(group_size, dtype_name)]:
                lines.append(
                    f"| {r['n']:,} | {r['padded_rows']:,} | {r['t_ours']:.4f} | {r['t_ref']:.4f} "
                    f"| {r['speedup']:.2f}x | {r['bw_ours']:.1f} |"
                )
    (BENCH_DIR / "benchmark_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(
        len(GROUP_SIZES), len(DTYPES), figsize=(4.8 * len(DTYPES), 4.2 * len(GROUP_SIZES)),
        squeeze=False,
    )
    for row, group_size in enumerate(GROUP_SIZES):
        for col, (dtype_name, _) in enumerate(DTYPES):
            rows = results[(group_size, dtype_name)]
            xs = [r["n"] for r in rows]
            ax = axes[row][col]
            ax.plot(xs, [r["t_ours"] for r in rows], "o-", label="tinyops.moe_permute_quant")
            ax.plot(xs, [r["t_ref"] for r in rows], "s--", label="moe_permute + quantize")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("tokens")
            ax.set_ylabel("latency (ms)")
            ax.set_title(f"group_size={group_size} {dtype_name}")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(loc="upper left")
    fig.suptitle(f"moe_permute_quant on {props.name} (hidden={HIDDEN}, experts={EXPERTS})")
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "benchmark.png", dpi=150)
    plt.close(fig)
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
