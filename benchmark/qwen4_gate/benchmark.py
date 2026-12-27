"""Benchmark tinyops.qwen4_gate_value / qwen4_gate_reduce against torch on CUDA.

Shape follows Qwen4 PLE: ``hc=4`` gate streams, ``hidden=2560``, tokens swept
from decode (1) to chunked prefill (4096).

Run with::

    python benchmark/qwen4_gate/benchmark.py [--device cuda:0]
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
    DTYPES,
    TOLERANCES,
    bench_ms,
    peak_memory_bandwidth_gbs,
    results_table,
)
import matplotlib.pyplot as plt  # noqa: E402

HC = 4
HIDDEN = 2560
TOKENS = [1, 16, 64, 256, 1024, 4096]
FLOPS_PER_ELEMENT = {"value": 1, "reduce": 3}


def torch_gate_value(gate, value):
    dtype = gate.dtype
    g = gate[..., 0].float()
    magnitude = torch.clamp(g.abs(), min=1e-6)
    root = torch.sqrt(magnitude).to(dtype).float()
    transformed = (root * torch.sign(g)).to(dtype).float()
    activated = torch.sigmoid(transformed).to(dtype).float()
    out = activated.unsqueeze(-1) * value.unsqueeze(1).float()
    return out.to(dtype)


def torch_gate_reduce(key, query, value):
    dtype = key.dtype
    hidden = key.shape[-1]
    product = (key.float() * query.float()).to(dtype).float()
    gate = product.sum(-1).to(dtype).float()
    gate = (gate * (hidden ** -0.5)).to(dtype).float()
    magnitude = torch.clamp(gate.abs(), min=1e-6).to(dtype).float()
    root = torch.sqrt(magnitude).to(dtype).float()
    transformed = (root * torch.sign(gate)).to(dtype).float()
    activated = torch.sigmoid(transformed).to(dtype).float()
    out = activated.unsqueeze(-1) * value.unsqueeze(1).float()
    return out.to(dtype)


def measure(device: torch.device, dtype: torch.dtype, op: str, tokens: int) -> dict:
    torch.manual_seed(0)
    gate = torch.randn(tokens, HC, 1, dtype=torch.float32, device=device).to(dtype)
    value = torch.randn(tokens, HIDDEN, dtype=torch.float32, device=device).to(dtype)
    key = torch.randn(tokens, HC, HIDDEN, dtype=torch.float32, device=device).to(dtype)
    query = torch.randn(tokens, HC, HIDDEN, dtype=torch.float32, device=device).to(dtype)

    out_elems = tokens * HC * HIDDEN
    elem = gate.element_size()
    if op == "value":
        ours = tinyops.qwen4_gate_value(gate, value)
        ref = torch_gate_value(gate, value)
        fn_ours = lambda: tinyops.qwen4_gate_value(gate, value)
        fn_torch = lambda: torch_gate_value(gate, value)
        bytes_moved = (tokens * HC + tokens * HIDDEN + out_elems) * elem
        rep = max(10, min(1000, 20_000_000 // out_elems))
    else:
        ours = tinyops.qwen4_gate_reduce(key, query, value)
        ref = torch_gate_reduce(key, query, value)
        fn_ours = lambda: tinyops.qwen4_gate_reduce(key, query, value)
        fn_torch = lambda: torch_gate_reduce(key, query, value)
        bytes_moved = (3 * out_elems + tokens * HIDDEN) * elem
        rep = max(10, min(1000, 20_000_000 // (3 * out_elems)))

    torch.testing.assert_close(ours, ref, **TOLERANCES[dtype])

    flops = out_elems * FLOPS_PER_ELEMENT[op]
    t_ours = bench_ms(fn_ours, 10, rep)
    t_torch = bench_ms(fn_torch, 10, rep)

    def metrics(t_ms: float) -> tuple[float, float]:
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tf_ours = metrics(t_ours)
    bw_torch, tf_torch = metrics(t_torch)
    return dict(
        n=tokens,
        numel=out_elems,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw_ours,
        tf_ours=tf_ours,
        t_torch=t_torch,
        bw_torch=bw_torch,
        tf_torch=tf_torch,
        speedup=t_torch / t_ours,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)

    ops = [
        ("value", "qwen4_gate_value", "gate (T,hc,1) + value (T,hidden)"),
        ("reduce", "qwen4_gate_reduce", "key/query (T,hc,hidden) + value (T,hidden)"),
    ]
    results: dict[str, dict[str, list[dict]]] = {op: {} for op, _, _ in ops}
    for op, name, desc in ops:
        for dtype_name, dtype in DTYPES:
            rows = []
            for tokens in TOKENS:
                r = measure(device, dtype, op, tokens)
                rows.append(r)
                print(
                    f"[{name} {dtype_name}] tokens={tokens:>5,d}  ours={r['t_ours']:.4f} ms "
                    f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms "
                    f"({r['bw_torch']:7.1f} GB/s)  speedup={r['speedup']:.2f}x"
                )
            results[op][dtype_name] = rows

    lines = [
        f"# qwen4_gate Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak bandwidth: {peak_bw:.1f} GB/s",
        f"- Shape: `hc={HC}`, `hidden={HIDDEN}`, tokens in `{TOKENS}`",
        "- Output: `(tokens, hc, hidden)`; intermediate rounding boundaries match sglang `qwen4_gate.py`",
    ]
    bytes_desc = {
        "value": "(tokens*hc + tokens*hidden + tokens*hc*hidden) * elem_size",
        "reduce": "(3*tokens*hc*hidden + tokens*hidden) * elem_size",
    }
    for op, name, desc in ops:
        lines += [
            "",
            f"## {name}",
            "",
            f"- Input: {desc}",
            f"- Bytes moved: `{bytes_desc[op]}`",
            f"- Effective FLOPs per output element: {FLOPS_PER_ELEMENT[op]}",
        ]
        for dtype_name, _ in DTYPES:
            lines += ["", f"### {dtype_name}", ""]
            lines += results_table(results[op][dtype_name], "n", "tokens")
    (BENCH_DIR / "benchmark_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(
        len(ops), len(DTYPES), figsize=(4.8 * len(DTYPES), 4.2 * len(ops)), squeeze=False
    )
    for row, (op, name, _) in enumerate(ops):
        for col, (dtype_name, _) in enumerate(DTYPES):
            rows = results[op][dtype_name]
            xs = [r["n"] for r in rows]
            ax = axes[row][col]
            ax.plot(xs, [r["bw_ours"] for r in rows], "o-", label=f"tinyops.{name}")
            ax.plot(xs, [r["bw_torch"] for r in rows], "s--", label="torch eager reference")
            ax.axhline(peak_bw, color="gray", linestyle=":", label=f"HBM peak ({peak_bw:.0f} GB/s)")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("tokens")
            ax.set_ylabel("achieved bandwidth (GB/s)")
            ax.set_title(f"{name} {dtype_name}")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(loc="lower right")
    fig.suptitle(f"qwen4_gate on {props.name} (hc={HC}, hidden={HIDDEN})")
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "benchmark.png", dpi=150)
    plt.close(fig)
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
