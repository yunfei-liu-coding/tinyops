"""Benchmark tinyops.shared_expert_gate against a torch eager reference.

Run with::

    python benchmark/shared_expert_gate/benchmark.py [--device cuda:0]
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
    peak_fp32_tflops,
    peak_memory_bandwidth_gbs,
    plot_bandwidth,
    write_results,
)

HIDDEN = 2560
TOKENS = [1, 8, 32, 128, 512]


def _torch_ref(x, weight, out):
    gate = torch.sigmoid(x.float() @ weight.float())
    return (out.float() * gate.unsqueeze(-1)).to(out.dtype)


def measure(device: torch.device, dtype: torch.dtype, tokens: int) -> dict:
    torch.manual_seed(0)
    x = (torch.randn(tokens, HIDDEN, device=device) * 0.5).to(dtype)
    weight = (torch.randn(HIDDEN, device=device) * 0.1).to(dtype)
    out = (torch.randn(tokens, HIDDEN, device=device) * 0.5).to(dtype)
    y = tinyops.shared_expert_gate(x, weight, out)
    torch.testing.assert_close(y, _torch_ref(x, weight, out), **TOLERANCES[dtype])

    elem = x.element_size()
    bytes_moved = (3 * tokens * HIDDEN + HIDDEN) * elem  # read x/weight/out + write y
    rep = max(10, min(200, 100_000 // max(tokens, 1)))
    t_ours = bench_ms(lambda: tinyops.shared_expert_gate(x, weight, out), 5, rep)
    t_torch = bench_ms(lambda: _torch_ref(x, weight, out), 5, rep)

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    return dict(
        n=tokens,
        numel=tokens * HIDDEN,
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
    peak_tflops = peak_fp32_tflops(props)

    results: dict[str, list[dict]] = {}
    for name, dtype in DTYPES:
        results[name] = []
        for tokens in TOKENS:
            r = measure(device, dtype, tokens)
            results[name].append(r)
            print(
                f"[{name}] tokens={tokens:>4,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "shared_expert_gate (hidden=2560)",
        props,
        peak_bw,
        peak_tflops,
        0,
        "read x + weight + out, write y: (3 * T * H + H) * elem_size",
        results,
        "n",
        "tokens",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "shared_expert_gate (hidden=2560)",
        props,
        results,
        "n",
        "tokens",
        "tinyops.shared_expert_gate",
        "torch sigmoid(x @ w) * out",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
