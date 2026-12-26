"""Benchmark tinyops.attention_prefill against torch SDPA (causal GQA).

Fixed ``B = 1, Hq = 8, Hk = 2, D = 128``, sweeping sequence length ``S`` in
{512, 1024, 2048, 4096} with ``is_causal=True``.

Run with::

    python benchmark/attention_prefill/benchmark_prefill.py [--device cuda:0]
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
from _bench_common import (  # noqa: E402
    DTYPES,
    bench_ms,
    peak_fp32_tflops,
    peak_memory_bandwidth_gbs,
    write_results,
)

BATCH = 1
HQ = 8
HK = 2
HEAD_DIM = 128
SEQS = [512, 1024, 2048, 4096]
TOL = {
    torch.float32: dict(rtol=1e-3, atol=1e-3),
    torch.float16: dict(rtol=4e-3, atol=4e-3),
    torch.bfloat16: dict(rtol=4e-2, atol=2e-2),
}


def measure(device: torch.device, dtype: torch.dtype, seq: int) -> dict:
    torch.manual_seed(0)
    q = torch.randn(BATCH, HQ, seq, HEAD_DIM, device=device, dtype=torch.float32).to(dtype)
    k = torch.randn(BATCH, HK, seq, HEAD_DIM, device=device, dtype=torch.float32).to(dtype)
    v = torch.randn(BATCH, HK, seq, HEAD_DIM, device=device, dtype=torch.float32).to(dtype)

    ours = tinyops.attention_prefill(q, k, v, is_causal=True)
    ref = F.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), is_causal=True, enable_gqa=True
    ).to(dtype)
    torch.testing.assert_close(ours, ref, **TOL[dtype])

    # causal attention: QK^T + PV each cover S*(S+1)/2 pairs
    flops = 4 * BATCH * HQ * (seq * (seq + 1) / 2) * HEAD_DIM
    bytes_moved = (BATCH * HQ * seq * HEAD_DIM * 2 + BATCH * HK * seq * HEAD_DIM * 2) * q.element_size()
    rep = max(3, min(50, int(2e10 // flops)))
    t_ours = bench_ms(lambda: tinyops.attention_prefill(q, k, v, is_causal=True), 3, rep)
    t_torch = bench_ms(
        lambda: F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True
        ),
        3,
        rep,
    )

    def metrics(t_ms: float) -> tuple[float, float]:
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tf_ours = metrics(t_ours)
    bw_torch, tf_torch = metrics(t_torch)
    return dict(
        s=seq,
        numel=seq,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw_ours,
        tf_ours=tf_ours,
        t_torch=t_torch,
        bw_torch=bw_torch,
        tf_torch=tf_torch,
        speedup=t_torch / t_ours,
    )


def plot_tflops(path: Path, props, results: dict) -> None:
    fig, axes = plt.subplots(1, len(DTYPES), figsize=(4.8 * len(DTYPES), 4.2), squeeze=False)
    for col, (name, _) in enumerate(DTYPES):
        rows = results[name]
        xs = [r["s"] for r in rows]
        ax = axes[0][col]
        ax.plot(xs, [r["tf_ours"] for r in rows], "o-", label="tinyops.attention_prefill")
        ax.plot(xs, [r["tf_torch"] for r in rows], "s--", label="torch SDPA")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("sequence length S")
        ax.set_ylabel("achieved TFLOPS")
        ax.set_title(f"{name}: prefill attention throughput")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper left")
    fig.suptitle(
        f"Attention prefill benchmark (B=1, Hq=8, Hk=2, D=128, causal) on {props.name}"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)
    peak_tflops = peak_fp32_tflops(props)

    results: dict[str, list[dict]] = {}
    for name, dtype in DTYPES:
        results[name] = []
        for seq in SEQS:
            r = measure(device, dtype, seq)
            results[name].append(r)
            print(
                f"[attention_prefill {name}] S={seq:>5,d}  ours={r['t_ours']:.4f} ms "
                f"({r['tf_ours']:6.2f} TFLOPS, {r['bw_ours']:6.1f} GB/s)  "
                f"torch={r['t_torch']:.4f} ms ({r['tf_torch']:6.2f} TFLOPS)  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "prefill_results.md",
        "Attention Prefill (B=1, Hq=8, Hk=2, D=128, causal)",
        props,
        peak_bw,
        peak_tflops,
        4 * HQ * HEAD_DIM,  # FLOPs per (query, key) pair across all query heads
        "q + k + v + out read/write",
        results,
        "s",
        "S",
    )
    plot_tflops(BENCH_DIR / "prefill.png", props, results)
    print(f"wrote {BENCH_DIR / 'prefill_results.md'} and {BENCH_DIR / 'prefill.png'}")


if __name__ == "__main__":
    main()
