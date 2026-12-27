"""Benchmark tinyops.moe_fused_gate against a torch eager reference on CUDA.

Shape follows Qwen3-MoE / Qwen4-35B-A3B routing: ``experts=128``, ``topk=8``,
tokens swept from decode (1) to chunked prefill (1024). Two router modes are
measured:

- ``softmax``: plain softmax + top-k + renormalize (Qwen2-MoE / Qwen3-MoE);
- ``sigmoid_bias_groups``: sigmoid + correction bias + 8 groups / top-4 groups
  (DeepSeek-V3 style grouped routing).

Run with::

    python benchmark/moe_fused_gate/benchmark.py [--device cuda:0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parents[1]
for _p in (str(ROOT), str(BENCH_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tinyops  # noqa: E402
from _bench_common import DTYPES, bench_ms, peak_memory_bandwidth_gbs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

EXPERTS = 128
TOPK = 8
NUM_GROUPS = 8
TOPK_GROUP = 4
TOKENS = [1, 4, 16, 64, 256, 1024]
MODES = [
    ("softmax", "softmax", None, 1, 1),
    ("sigmoid_bias_groups", "sigmoid", "bias", NUM_GROUPS, TOPK_GROUP),
]


def torch_fused_gate(scores, topk, bias, scoring_func, normalize, scale, ng, tg):
    s = scores.float()
    if scoring_func == "softmax":
        activated = torch.softmax(s, dim=-1)
    elif scoring_func == "sigmoid":
        activated = torch.sigmoid(s)
    else:
        activated = F.softplus(s).sqrt()
    rank = activated + (bias.float() if bias is not None else 0.0)
    if ng > 1:
        epg = rank.shape[-1] // ng
        grouped = rank.reshape(*rank.shape[:-1], ng, epg)
        group_score = grouped.topk(2, dim=-1).values.sum(dim=-1)
        keep = group_score.argsort(dim=-1, descending=True, stable=True)[..., :tg]
        keep_bool = torch.zeros(*rank.shape[:-1], ng, dtype=torch.bool, device=rank.device)
        keep_bool.scatter_(-1, keep, True)
        mask = keep_bool.unsqueeze(-1).expand(*rank.shape[:-1], ng, epg)
        rank = rank.masked_fill(~mask.reshape_as(rank), float("-inf"))
    order = rank.argsort(dim=-1, descending=True, stable=True)[..., :topk]
    weights = activated.gather(-1, order)
    if normalize:
        total = weights.sum(dim=-1, keepdim=True)
        weights = weights / torch.where(total > 0, total, torch.ones_like(total))
    weights = weights * scale
    return weights, order.to(torch.int32)


def measure(device, dtype, tokens, mode_name, scoring, bias_kind, ng, tg):
    torch.manual_seed(0)
    scores = (torch.randn(tokens, EXPERTS, device=device) * 1.5).to(dtype)
    bias = None
    if bias_kind == "bias":
        bias = (torch.randn(EXPERTS, device=device) * 0.1).to(dtype)

    def fn_ours():
        return tinyops.moe_fused_gate(
            scores, TOPK, bias=bias, scoring_func=scoring, normalize=True,
            routed_scaling_factor=1.5, num_expert_group=ng, topk_group=tg,
        )

    def fn_torch():
        return torch_fused_gate(scores, TOPK, bias, scoring, True, 1.5, ng, tg)

    w_ours, i_ours = fn_ours()
    w_ref, i_ref = fn_torch()
    assert torch.equal(i_ours, i_ref)
    torch.testing.assert_close(w_ours, w_ref, rtol=2e-2, atol=1e-2)

    elem = scores.element_size()
    bytes_moved = (
        tokens * EXPERTS * elem
        + (EXPERTS * elem if bias is not None else 0)
        + tokens * TOPK * 4  # weights
        + tokens * TOPK * 4  # ids
    )
    rep = max(20, min(2000, 5_000_000 // max(tokens * EXPERTS, 1)))
    t_ours = bench_ms(fn_ours, 10, rep)
    t_torch = bench_ms(fn_torch, 10, rep)
    return dict(
        n=tokens,
        t_ours=t_ours,
        t_torch=t_torch,
        bw_ours=bytes_moved / (t_ours * 1e-3) / 1e9,
        bw_torch=bytes_moved / (t_torch * 1e-3) / 1e9,
        speedup=t_torch / t_ours,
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
    for mode_name, scoring, bias_kind, ng, tg in MODES:
        for dtype_name, dtype in DTYPES:
            rows = []
            for tokens in TOKENS:
                r = measure(device, dtype, tokens, mode_name, scoring, bias_kind, ng, tg)
                rows.append(r)
                print(
                    f"[{mode_name} {dtype_name}] tokens={tokens:>4,d}  "
                    f"ours={r['t_ours']:.4f} ms  torch={r['t_torch']:.4f} ms  "
                    f"speedup={r['speedup']:.2f}x"
                )
            results[(mode_name, dtype_name)] = rows

    lines = [
        f"# moe_fused_gate Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak bandwidth: {peak_bw:.1f} GB/s",
        f"- Shape: `experts={EXPERTS}`, `topk={TOPK}`, tokens in `{TOKENS}`",
        "- Modes: `softmax` (plain softmax + top-k + renorm) and "
        "`sigmoid_bias_groups` (sigmoid + correction bias + 8 groups / top-4)",
        "- Baseline: torch eager (`softmax`/`sigmoid`, bias, stable sort, top-k, renorm, scale)",
    ]
    for mode_name, _, _, _, _ in MODES:
        lines += ["", f"## {mode_name}", ""]
        for dtype_name, _ in DTYPES:
            lines += [
                "",
                f"### {dtype_name}",
                "",
                "| tokens | tinyops (ms) | torch (ms) | speedup | tinyops GB/s | torch GB/s |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
            for r in results[(mode_name, dtype_name)]:
                lines.append(
                    f"| {r['n']:,} | {r['t_ours']:.4f} | {r['t_torch']:.4f} | {r['speedup']:.2f}x "
                    f"| {r['bw_ours']:.1f} | {r['bw_torch']:.1f} |"
                )
    (BENCH_DIR / "benchmark_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(
        len(MODES), len(DTYPES), figsize=(4.8 * len(DTYPES), 4.2 * len(MODES)), squeeze=False
    )
    for row, (mode_name, _, _, _, _) in enumerate(MODES):
        for col, (dtype_name, _) in enumerate(DTYPES):
            rows = results[(mode_name, dtype_name)]
            xs = [r["n"] for r in rows]
            ax = axes[row][col]
            ax.plot(xs, [r["t_ours"] for r in rows], "o-", label="tinyops.moe_fused_gate")
            ax.plot(xs, [r["t_torch"] for r in rows], "s--", label="torch eager")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("tokens")
            ax.set_ylabel("latency (ms)")
            ax.set_title(f"{mode_name} {dtype_name}")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(loc="upper left")
    fig.suptitle(f"moe_fused_gate on {props.name} (experts={EXPERTS}, topk={TOPK})")
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "benchmark.png", dpi=150)
    plt.close(fig)
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
