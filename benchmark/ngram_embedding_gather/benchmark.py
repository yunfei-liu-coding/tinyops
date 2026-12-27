"""Benchmark tinyops.ngram_embedding_gather against torch gather + scale on CUDA.

Shape follows Qwen4 PLE: 16 n-gram heads, ``head_dim = ple_embed_dim / 16 =
2560 / 16 = 160``, int64 ids, a 1M-row embedding table (a single TP shard),
``weight_scale = 0.5``. Device tables are benchmarked in float32 / float16 /
bfloat16 and float8_e4m3fn (dequantized to bfloat16, sglang's PLE table dtype).

Run with::

    python benchmark/ngram_embedding_gather/benchmark.py [--device cuda:0]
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
    peak_fp32_tflops,
    peak_memory_bandwidth_gbs,
    results_table,
)
import matplotlib.pyplot as plt  # noqa: E402

HEADS = 16
HEAD_DIM = 160
VOCAB_ROWS = 1_000_000
WEIGHT_SCALE = 0.5
TOKENS = [1, 8, 32, 128, 512, 2048, 8192]
BENCH_DTYPES = [
    ("float32", torch.float32),
    ("float16", torch.float16),
    ("bfloat16", torch.bfloat16),
    ("float8_e4m3fn", torch.float8_e4m3fn),
]


def torch_ref(weight, ids, weight_scale):
    out_dtype = torch.bfloat16 if weight.dtype == torch.float8_e4m3fn else weight.dtype
    rows = weight[ids].float() * weight_scale
    return rows.to(out_dtype).flatten(-2)


def measure(device: torch.device, dtype: torch.dtype, tokens: int) -> dict:
    torch.manual_seed(0)
    weight = (torch.randn(VOCAB_ROWS, HEAD_DIM, dtype=torch.float32, device=device) * 0.02).to(
        dtype
    )
    ids = torch.randint(0, VOCAB_ROWS, (tokens, HEADS), dtype=torch.int64, device=device)
    out_dtype = torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype

    out = tinyops.ngram_embedding_gather(weight, ids, 0, VOCAB_ROWS, WEIGHT_SCALE)
    ref = torch_ref(weight, ids, WEIGHT_SCALE)
    assert torch.equal(out, ref), "tinyops output differs from torch reference"

    out_elems = tokens * HEADS * HEAD_DIM
    weight_elem = weight.element_size()
    out_elem = torch.empty(0, dtype=out_dtype).element_size()
    # Read ids (tokens x heads int64), read gathered rows, write flattened output.
    bytes_moved = (
        tokens * HEADS * 8 + out_elems * weight_elem + out_elems * out_elem
    )
    rep = max(10, min(1000, 20_000_000 // out_elems))
    t_ours = bench_ms(
        lambda: tinyops.ngram_embedding_gather(weight, ids, 0, VOCAB_ROWS, WEIGHT_SCALE),
        10,
        rep,
    )
    t_torch = bench_ms(lambda: torch_ref(weight, ids, WEIGHT_SCALE), 10, rep)

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    return dict(
        n=tokens,
        numel=out_elems,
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

    results: dict[str, list[dict]] = {}
    for name, dtype in BENCH_DTYPES:
        results[name] = []
        for tokens in TOKENS:
            r = measure(device, dtype, tokens)
            results[name].append(r)
            print(
                f"[{name}] tokens={tokens:>5,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms "
                f"({r['bw_torch']:7.1f} GB/s)  speedup={r['speedup']:.2f}x"
            )

    lines = [
        f"# N-gram Embedding Gather + Scale + Flatten Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak bandwidth: {peak_bw:.1f} GB/s",
        f"- Theoretical peak FP32 FMA throughput: {peak_fp32_tflops(props):.2f} TFLOPS",
        f"- Shape: `heads={HEADS}`, `head_dim={HEAD_DIM}`, table `{VOCAB_ROWS:,}` rows, "
        f"`weight_scale={WEIGHT_SCALE}`",
        "- Bytes moved: `tokens*16*8 + tokens*16*160*weight_elem + tokens*16*160*out_elem` "
        "(ids + gathered rows + flattened output; `float8_e4m3fn` reads 1 byte and writes bf16)",
        "- Effective FLOPs per element: 0 (pure gather / scale / flatten)",
        "- Baselines: `(weight[ids].float() * weight_scale).to(out_dtype).flatten(-2)` "
        "(bit-exact with tinyops)",
    ]
    for name, _ in BENCH_DTYPES:
        lines += ["", f"## {name}", ""]
        lines += results_table(results[name], "n", "tokens")
    (BENCH_DIR / "benchmark_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(
        1, len(BENCH_DTYPES), figsize=(4.8 * len(BENCH_DTYPES), 4.2), squeeze=False
    )
    for col, (name, _) in enumerate(BENCH_DTYPES):
        rows = results[name]
        xs = [r["n"] for r in rows]
        ax = axes[0][col]
        ax.plot(xs, [r["bw_ours"] for r in rows], "o-", label="tinyops.ngram_embedding_gather")
        ax.plot(xs, [r["bw_torch"] for r in rows], "s--", label="torch weight[ids] * scale")
        ax.axhline(peak_bw, color="gray", linestyle=":", label=f"HBM peak ({peak_bw:.0f} GB/s)")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("tokens")
        ax.set_ylabel("achieved bandwidth (GB/s)")
        ax.set_title(f"{name}: memory bandwidth")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="lower right")
    fig.suptitle(
        f"ngram_embedding_gather on {props.name} (16 heads, head_dim=160, table=1M rows, scale=0.5)"
    )
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "benchmark.png", dpi=150)
    plt.close(fig)
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
