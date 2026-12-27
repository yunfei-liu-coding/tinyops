"""Benchmark tinyops.moe_align_block_size against a torch eager reference.

Run with::

    python benchmark/moe_align_block_size/benchmark.py [--device cuda:0]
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
from _bench_common import (  # noqa: E402
    bench_ms,
    peak_memory_bandwidth_gbs,
)
import matplotlib.pyplot as plt  # noqa: E402

NUM_EXPERTS = 64
TOPK = 8
BLOCK_SIZE = 64
TOKENS = [1, 8, 32, 128, 512]


def _torch_ref(topk_ids, num_experts, block_size):
    flat = topk_ids.reshape(-1)
    n = flat.numel()
    device = flat.device
    counts = torch.bincount(flat.to(torch.int64), minlength=num_experts)
    padded = ((counts + block_size - 1) // block_size) * block_size
    offsets = torch.cumsum(padded, 0) - padded
    max_padded = n + num_experts * (block_size - 1)
    max_blocks = (max_padded + block_size - 1) // block_size
    sorted_ids = torch.full((max_blocks * block_size,), n, dtype=torch.int32, device=device)
    order = torch.argsort(flat, stable=True)
    unpadded = torch.cumsum(counts, 0) - counts
    e_order = flat[order].to(torch.int64)
    pos = offsets[e_order] + (torch.arange(n, device=device) - unpadded[e_order])
    sorted_ids[pos] = order.to(torch.int32)
    expert_ids = torch.full((max_blocks,), -1, dtype=torch.int32, device=device)
    nb = padded // block_size
    total_blocks = int(nb.sum().item())
    expert_ids[:total_blocks] = torch.repeat_interleave(
        torch.arange(num_experts, device=device, dtype=torch.int32), nb
    )
    num_post = torch.tensor([int(padded.sum().item())], dtype=torch.int32, device=device)
    return sorted_ids, expert_ids, num_post


def measure(device: torch.device, tokens: int) -> dict:
    torch.manual_seed(0)
    topk_ids = torch.randint(0, NUM_EXPERTS, (tokens, TOPK), device=device, dtype=torch.int32)
    sorted_ids, expert_ids, num_post = tinyops.moe_align_block_size(
        topk_ids, NUM_EXPERTS, BLOCK_SIZE
    )
    ref_sorted, ref_expert, ref_post = _torch_ref(topk_ids, NUM_EXPERTS, BLOCK_SIZE)
    n = topk_ids.numel()
    assert int(num_post.item()) == int(ref_post.item())
    valid_blocks = int((ref_expert >= 0).sum().item())
    assert torch.equal(expert_ids[:valid_blocks], ref_expert[:valid_blocks])
    assert torch.all(expert_ids[valid_blocks:] == -1)
    valid = sorted_ids[sorted_ids < n]
    assert torch.equal(torch.sort(valid).values, torch.arange(n, device=device, dtype=torch.int32))
    assert int((sorted_ids >= n).sum().item()) == sorted_ids.numel() - n

    max_padded = sorted_ids.numel()
    max_blocks = expert_ids.numel()
    # read ids + fill/scatter sorted_token_ids + fill/set expert_ids (int32)
    bytes_moved = 4 * (n + max_padded + n + 2 * max_blocks)
    rep = max(10, min(200, 50_000 // max(n, 1)))
    t_ours = bench_ms(lambda: tinyops.moe_align_block_size(topk_ids, NUM_EXPERTS, BLOCK_SIZE), 5, rep)
    t_torch = bench_ms(lambda: _torch_ref(topk_ids, NUM_EXPERTS, BLOCK_SIZE), 5, rep)

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    return dict(
        n=tokens,
        numel=n,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw(t_ours),
        t_torch=t_torch,
        bw_torch=bw(t_torch),
        speedup=t_torch / t_ours,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)

    rows = []
    for tokens in TOKENS:
        r = measure(device, tokens)
        rows.append(r)
        print(
            f"[int32] tokens={tokens:>4,d}  ours={r['t_ours']:.4f} ms "
            f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms  "
            f"speedup={r['speedup']:.2f}x"
        )

    lines = [
        f"# moe_align_block_size Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak bandwidth: {peak_bw:.1f} GB/s",
        "- Effective FLOPs per element: 0",
        "- Bytes moved: read int32 topk_ids + fill/scatter sorted_token_ids + "
        "fill/set expert_ids (int32)",
        "- Input: `topk_ids (tokens, 8)` int32, `num_experts=64`, `block_size=64`",
        "",
        "## int32",
        "",
        "| tokens | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS "
        "| torch (ms) | torch GB/s | speedup |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['n']:,} | {r['numel']:,} | {r['mb']:.3f} | {r['t_ours']:.4f} "
            f"| {r['bw_ours']:.1f} | 0.00 | {r['t_torch']:.4f} "
            f"| {r['bw_torch']:.1f} | {r['speedup']:.2f}x |"
        )
    (BENCH_DIR / "benchmark_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    xs = [r["n"] for r in rows]
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot(xs, [r["bw_ours"] for r in rows], "o-", label="tinyops.moe_align_block_size")
    ax.plot(xs, [r["bw_torch"] for r in rows], "s--", label="torch bincount+argsort")
    ax.axhline(peak_bw, color="gray", linestyle=":", label=f"HBM peak ({peak_bw:.0f} GB/s)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("tokens")
    ax.set_ylabel("achieved bandwidth (GB/s)")
    ax.set_title("moe_align_block_size (int32, experts=64, topk=8, block=64)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right")
    fig.suptitle(f"moe_align_block_size on {props.name}")
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "benchmark.png", dpi=150)
    plt.close(fig)
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
