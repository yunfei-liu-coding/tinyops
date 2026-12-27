"""Benchmark tinyops.qwen4_ngram_hash against a torch eager reference on CUDA.

Shape follows Qwen4 PLE: 3-token context windows, 16 heads (8 per n-gram),
int64 inputs/outputs, ``ngram_vocab_size_base`` around 20M.

Run with::

    python benchmark/qwen4_ngram_hash/benchmark.py [--device cuda:0]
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

HEADS = 16
HEADS_PER_NGRAM = 8
VOCAB_BASE = 20_000_000
UNIGRAM_VOCAB = 151_936
EOS = 151_645
TOKENS = [1, 8, 32, 128, 512, 2048, 8192, 32768, 131072, 262144]


def _make_params(device: torch.device):
    torch.manual_seed(0)
    max_long = (1 << 63) - 1
    half_bound = max(1, (max_long // UNIGRAM_VOCAB) // 2)
    multipliers = torch.tensor(
        [2 * ((0x123456789ABCDEF + 0x9E3779B97F4A7C15 * (i + 1)) % half_bound) + 1 for i in range(3)],
        dtype=torch.int64,
        device=device,
    )
    # Per-head vocab sizes near ngram_vocab_size_base and cumulative offsets.
    vocab_sizes = torch.arange(HEADS, dtype=torch.int64, device=device) * 2 + VOCAB_BASE
    offsets = torch.cumsum(vocab_sizes, 0) - vocab_sizes
    return multipliers, vocab_sizes, offsets


def _torch_ref(contexts, multipliers, vocab_sizes, offsets, eos_token_id):
    t0, t1, t2 = contexts[:, 0], contexts[:, 1], contexts[:, 2]
    eos = torch.full_like(t0, eos_token_id)
    p1 = torch.where(t1 == eos_token_id, eos, t1)
    p2 = torch.where((t0 == eos_token_id) | (t1 == eos_token_id), eos, t0)
    mixed2 = (t2 * multipliers[0]) ^ (p1 * multipliers[1])
    mixed3 = mixed2 ^ (p2 * multipliers[2])
    ids = []
    for h in range(HEADS):
        mixed = mixed2 if h < HEADS_PER_NGRAM else mixed3
        ids.append(torch.remainder(mixed, vocab_sizes[h]) + offsets[h])
    return torch.stack(ids, dim=-1)


def measure(device: torch.device, tokens: int) -> dict:
    torch.manual_seed(0)
    multipliers, vocab_sizes, offsets = _make_params(device)
    contexts = torch.randint(0, UNIGRAM_VOCAB, (tokens, 3), dtype=torch.int64, device=device)
    contexts[::7, 1] = EOS

    out = tinyops.qwen4_ngram_hash(contexts, multipliers, vocab_sizes, offsets, EOS)
    ref = _torch_ref(contexts, multipliers, vocab_sizes, offsets, EOS)
    assert torch.equal(out, ref), "tinyops output differs from torch reference"

    # contexts (tokens x 3 int64) + output (tokens x 16 int64) + 35 int64 params.
    bytes_moved = (tokens * 3 + 35 + tokens * HEADS) * 8
    rep = max(10, min(1000, 50_000_000 // max(tokens, 1)))
    t_ours = bench_ms(
        lambda: tinyops.qwen4_ngram_hash(contexts, multipliers, vocab_sizes, offsets, EOS),
        5,
        rep,
    )
    t_torch = bench_ms(
        lambda: _torch_ref(contexts, multipliers, vocab_sizes, offsets, EOS), 5, rep
    )

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    return dict(
        n=tokens,
        numel=tokens * HEADS,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw(t_ours),
        tf_ours=0.0,
        t_torch=t_torch,
        bw_torch=bw(t_torch),
        tf_torch=0.0,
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
            f"[int64] tokens={tokens:>7,d}  ours={r['t_ours']:.4f} ms "
            f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms  "
            f"speedup={r['speedup']:.2f}x"
        )

    lines = [
        f"# qwen4_ngram_hash Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak bandwidth: {peak_bw:.1f} GB/s",
        "- Effective FLOPs per element: 0 (integer hash: 3 int64 multiplies + xor + 64-bit remainder per id)",
        "- Bytes moved: read contexts (tokens x 3 int64) + write ids (tokens x 16 int64) + 35 int64 params",
        f"- Input: `contexts (tokens, 3)` int64, `ngram_vocab_size_base={VOCAB_BASE:,}`, "
        f"`eos_token_id={EOS}`",
        "",
        "## int64",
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
    ax.plot(xs, [r["bw_ours"] for r in rows], "o-", label="tinyops.qwen4_ngram_hash")
    ax.plot(xs, [r["bw_torch"] for r in rows], "s--", label="torch eager reference")
    ax.axhline(peak_bw, color="gray", linestyle=":", label=f"HBM peak ({peak_bw:.0f} GB/s)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("tokens")
    ax.set_ylabel("achieved bandwidth (GB/s)")
    ax.set_title("qwen4_ngram_hash (int64, 3-token window, 16 heads)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right")
    fig.suptitle(f"qwen4_ngram_hash on {props.name}")
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "benchmark.png", dpi=150)
    plt.close(fig)
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
