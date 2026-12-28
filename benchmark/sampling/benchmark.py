"""Benchmark the tinyops logits / sampling pipeline on CUDA.

Sweeps ``rows in {1, 8, 32, 128}`` with ``vocab = 151936`` for float32 /
float16 / bfloat16 logits:

- ``softmax`` / ``log_softmax`` vs ``torch.softmax`` / ``torch.log_softmax``
- ``top_k(k=50)`` vs ``torch.topk``
- ``top_p_renorm_probs(0.9)`` vs a PyTorch sort+cumsum composite
- ``min_p_renorm_prob(0.1)`` vs a PyTorch mask+renorm composite
- ``sampling_from_logits`` vs ``softmax + torch.multinomial``
- ``row_logsumexp`` vs ``amax + logsumexp`` (reported as separate terms)
- ``chain_speculative_sampling`` latency (B=rows, S=2)

Writes ``benchmark_results.md``, ``benchmark.png`` (softmax bandwidth) and
``benchmark_pipeline.png`` (latency across the pipeline).

Run with::

    python benchmark/sampling/benchmark.py [--device cuda:0]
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
from _bench_common import (  # noqa: E402
    DTYPES,
    bench_ms,
    peak_fp32_tflops,
    peak_memory_bandwidth_gbs,
    plot_bandwidth,
    write_results,
)

VOCAB = 151936
ROWS = [1, 8, 32, 128]
TOPK = 50
TOPP = 0.9
MIN_P = 0.1
SOFTMAX_FLOPS_PER_ELEM = 5


def torch_top_p_renorm(probs, topp):
    if topp <= 0.0 or topp >= 1.0:
        return probs.clone()
    p = probs.float()
    sorted_p, idx = torch.sort(p, dim=-1, descending=True)
    cum = torch.cumsum(sorted_p, dim=-1)
    prev = torch.cat([torch.zeros_like(cum[..., :1]), cum[..., :-1]], dim=-1)
    keep = prev < topp
    kept = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
    s = kept.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    out_sorted = torch.where(keep, kept / s, torch.zeros_like(sorted_p))
    out = torch.empty_like(out_sorted)
    out.scatter_(-1, idx, out_sorted)
    return out.to(probs.dtype)


def torch_min_p_renorm(probs, min_p):
    if min_p <= 0.0:
        return probs.clone()
    p = probs.float()
    threshold = p.max(dim=-1, keepdim=True).values * min_p
    keep = p >= threshold
    kept = torch.where(keep, p, torch.zeros_like(p))
    s = kept.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return (kept / s).to(probs.dtype)


def measure(device, dtype, rows):
    torch.manual_seed(0)
    logits = (torch.randn(rows, VOCAB, device=device) * 2.0).to(dtype)
    probs = torch.softmax(logits.float(), dim=-1).to(dtype)
    uniforms = torch.full((rows,), 0.5, device=device, dtype=torch.float32)

    sm = tinyops.softmax(logits)
    lsm = tinyops.log_softmax(logits)
    tk_v, tk_i = tinyops.top_k(logits, TOPK)
    tp = tinyops.top_p_renorm_probs(probs, TOPP)
    mp = tinyops.min_p_renorm_prob(probs, MIN_P)
    samp = tinyops.sampling_from_logits(logits, uniforms, 1.0)
    lse_max, lse_log = tinyops.row_logsumexp(logits)
    ref_max = logits.float().max(dim=-1).values
    ref_log = torch.logsumexp(logits.float(), dim=-1) - ref_max
    torch.testing.assert_close(sm, torch.softmax(logits.float(), dim=-1), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(lsm, torch.log_softmax(logits.float(), dim=-1), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(lse_max, ref_max, rtol=0, atol=0)
    torch.testing.assert_close(lse_log, ref_log, rtol=2e-2, atol=2e-2)
    ref_v, ref_i = torch.topk(logits.float(), TOPK, dim=-1)
    torch.testing.assert_close(tk_v, ref_v, rtol=0, atol=0)
    torch.testing.assert_close(tk_i.long(), ref_i, rtol=0, atol=0)
    torch.testing.assert_close(tp, torch_top_p_renorm(probs, TOPP), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(mp, torch_min_p_renorm(probs, MIN_P), rtol=2e-2, atol=2e-2)
    assert samp.shape == (rows, 1) and samp.dtype == torch.int32

    # Chain speculative sampling with S=2 draft tokens (B = rows).
    spec_s = 2
    draft_probs = torch.softmax(
        torch.randn(rows, spec_s, VOCAB, device=device), dim=-1
    ).to(dtype)
    target_probs = torch.softmax(
        torch.randn(rows, spec_s + 1, VOCAB, device=device), dim=-1
    ).to(dtype)
    draft_ids = torch.randint(0, VOCAB, (rows, spec_s), device=device, dtype=torch.int32)
    chain_u = torch.full((rows, spec_s + 1), 0.5, device=device, dtype=torch.float32)
    chain_out = tinyops.chain_speculative_sampling(draft_probs, draft_ids, target_probs, chain_u)
    assert chain_out[0].shape == (rows, spec_s + 1)

    numel = rows * VOCAB
    elem = logits.element_size()
    sm_bytes = numel * (elem + 4)
    sm_flops = numel * SOFTMAX_FLOPS_PER_ELEM
    rep = max(5, min(200, 100_000_000 // max(numel, 1)))
    warmup = 5

    t_sm = bench_ms(lambda: tinyops.softmax(logits), warmup, rep)
    t_sm_torch = bench_ms(lambda: torch.softmax(logits.float(), dim=-1), warmup, rep)
    t_lsm = bench_ms(lambda: tinyops.log_softmax(logits), warmup, rep)
    t_lsm_torch = bench_ms(lambda: torch.log_softmax(logits.float(), dim=-1), warmup, rep)
    t_tk = bench_ms(lambda: tinyops.top_k(logits, TOPK), warmup, rep)
    t_tk_torch = bench_ms(lambda: torch.topk(logits.float(), TOPK, dim=-1), warmup, rep)
    t_tp = bench_ms(lambda: tinyops.top_p_renorm_probs(probs, TOPP), warmup, rep)
    t_tp_torch = bench_ms(lambda: torch_top_p_renorm(probs, TOPP), warmup, rep)
    t_mp = bench_ms(lambda: tinyops.min_p_renorm_prob(probs, MIN_P), warmup, rep)
    t_mp_torch = bench_ms(lambda: torch_min_p_renorm(probs, MIN_P), warmup, rep)
    t_samp = bench_ms(lambda: tinyops.sampling_from_logits(logits, uniforms, 1.0), warmup, rep)

    def torch_sampling():
        p = torch.softmax(logits.float(), dim=-1)
        return torch.multinomial(p, 1)

    t_samp_torch = bench_ms(torch_sampling, warmup, rep)
    t_lse = bench_ms(lambda: tinyops.row_logsumexp(logits), warmup, rep)

    def torch_lse():
        xf = logits.float()
        mx = xf.max(dim=-1).values
        return mx, torch.logsumexp(xf, dim=-1) - mx

    t_lse_torch = bench_ms(torch_lse, warmup, rep)
    t_chain = bench_ms(
        lambda: tinyops.chain_speculative_sampling(draft_probs, draft_ids, target_probs, chain_u),
        warmup,
        rep,
    )

    return dict(
        rows=rows,
        numel=numel,
        mb=sm_bytes / 1e6,
        t_sm=t_sm,
        t_sm_torch=t_sm_torch,
        t_lsm=t_lsm,
        t_lsm_torch=t_lsm_torch,
        t_tk=t_tk,
        t_tk_torch=t_tk_torch,
        t_tp=t_tp,
        t_tp_torch=t_tp_torch,
        t_mp=t_mp,
        t_mp_torch=t_mp_torch,
        t_samp=t_samp,
        t_samp_torch=t_samp_torch,
        t_lse=t_lse,
        t_lse_torch=t_lse_torch,
        t_chain=t_chain,
        # aliases for write_results / plot_bandwidth
        t_ours=t_sm,
        bw_ours=sm_bytes / (t_sm * 1e-3) / 1e9,
        tf_ours=sm_flops / (t_sm * 1e-3) / 1e12,
        t_torch=t_sm_torch,
        bw_torch=sm_bytes / (t_sm_torch * 1e-3) / 1e9,
        tf_torch=sm_flops / (t_sm_torch * 1e-3) / 1e12,
        speedup=t_sm_torch / t_sm,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)
    peak_tflops = peak_fp32_tflops(props)

    results = {}
    for name, dtype in DTYPES:
        results[name] = []
        for rows in ROWS:
            r = measure(device, dtype, rows)
            results[name].append(r)
            print(
                f"[{name}] rows={rows:>3,d}  softmax={r['t_sm']:.4f} ms "
                f"(torch {r['t_sm_torch']:.4f})  top_k={r['t_tk']:.4f} ms "
                f"(torch {r['t_tk_torch']:.4f})  top_p={r['t_tp']:.4f} ms "
                f"(torch {r['t_tp_torch']:.4f})  sample={r['t_samp']:.4f} ms "
                f"(torch {r['t_samp_torch']:.4f})  lse={r['t_lse']:.4f} ms "
                f"(torch {r['t_lse_torch']:.4f})  chain={r['t_chain']:.4f} ms"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        f"softmax (vocab={VOCAB})",
        props,
        peak_bw,
        peak_tflops,
        SOFTMAX_FLOPS_PER_ELEM,
        "logits read + fp32 probabilities write (baseline: torch.softmax)",
        results,
        "rows",
        "rows",
    )
    lines = ["", "## Full logits / sampling pipeline latency (ms)", ""]
    ops = [
        ("softmax", "t_sm", "t_sm_torch"),
        ("log_softmax", "t_lsm", "t_lsm_torch"),
        ("top_k", "t_tk", "t_tk_torch"),
        ("top_p_renorm_probs", "t_tp", "t_tp_torch"),
        ("min_p_renorm_prob", "t_mp", "t_mp_torch"),
        ("sampling_from_logits", "t_samp", "t_samp_torch"),
        ("row_logsumexp", "t_lse", "t_lse_torch"),
    ]
    for name, _ in DTYPES:
        lines += [
            f"### {name}",
            "",
            "| rows | op | tinyops (ms) | baseline (ms) | speedup |",
            "|---:|---|---:|---:|---:|",
        ]
        for r in results[name]:
            for label, ours_k, base_k in ops:
                lines.append(
                    f"| {r['rows']:,} | {label} | {r[ours_k]:.4f} | {r[base_k]:.4f} "
                    f"| {r[base_k] / r[ours_k]:.2f}x |"
                )
        lines.append("")
    lines += [
        "## Chain speculative sampling latency (B=rows, S=2, vocab=151936)",
        "",
        "| dtype | rows | tinyops (ms) |",
        "|---|---:|---:|",
    ]
    for name, _ in DTYPES:
        for r in results[name]:
            lines.append(f"| {name} | {r['rows']:,} | {r['t_chain']:.4f} |")
    lines.append("")
    md_path = BENCH_DIR / "benchmark_results.md"
    md_path.write_text(md_path.read_text(encoding="utf-8") + "\n".join(lines) + "\n", encoding="utf-8")

    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        f"softmax benchmark (vocab={VOCAB})",
        props,
        results,
        "rows",
        "rows",
        "tinyops.softmax",
        "torch.softmax",
    )

    fig, axes = plt.subplots(1, len(DTYPES), figsize=(5.0 * len(DTYPES), 4.3), squeeze=False)
    for col, (name, _) in enumerate(DTYPES):
        rows_data = results[name]
        xs = [r["rows"] for r in rows_data]
        ax = axes[0][col]
        for label, ours_k, base_k in ops:
            ax.plot(xs, [r[ours_k] for r in rows_data], "o-", label=f"{label} (tinyops)")
            ax.plot(xs, [r[base_k] for r in rows_data], "s--", alpha=0.6, label=f"{label} (baseline)")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("rows")
        ax.set_ylabel("latency (ms)")
        ax.set_title(f"{name}: pipeline latency")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=6, loc="upper left")
    fig.suptitle(f"Logits / sampling pipeline (vocab={VOCAB}) on {props.name}")
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "benchmark_pipeline.png", dpi=150)
    plt.close(fig)
    print(f"wrote {md_path}, benchmark.png and benchmark_pipeline.png")


if __name__ == "__main__":
    main()
