"""Benchmark tinyops.causal_conv_decode against a torch eager decode step.

Run with::

    python benchmark/causal_conv_decode/benchmark.py [--device cuda:0]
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
from _bench_common import (  # noqa: E402
    DTYPES,
    bench_ms,
    peak_fp32_tflops,
    peak_memory_bandwidth_gbs,
    plot_bandwidth,
    write_results,
)

CHANNELS = 8192
SPLIT = (2048, 2048, 4096)
KERNEL = 4
BATCHES = [1, 8, 32, 128]


def measure(device: torch.device, dtype: torch.dtype, batch: int) -> dict:
    torch.manual_seed(0)
    weight = torch.randn(CHANNELS, 1, KERNEL, dtype=torch.float32, device=device).to(dtype)
    x = torch.randn(batch, CHANNELS, dtype=torch.float32, device=device).to(dtype)
    state = torch.randn(batch, CHANNELS, KERNEL - 1, dtype=torch.float32, device=device).to(dtype)
    state_ours = state.clone()
    state_t = state.clone()

    def torch_step():
        # Reconstruct the K-token window from the state and run a full conv1d.
        window = torch.cat([state_t, x.unsqueeze(-1)], dim=2)  # (B, C, K)
        y = F.conv1d(window, weight, groups=CHANNELS).squeeze(-1)
        y = F.silu(y)
        q, k, v = torch.split(y, SPLIT, dim=-1)
        return q, k, v

    torch.testing.assert_close(
        tinyops.causal_conv_decode(x, state_ours, weight, SPLIT, "silu"), torch_step(),
        rtol=2e-2 if dtype == torch.bfloat16 else 2e-3,
        atol=2e-2 if dtype == torch.bfloat16 else 2e-3,
    )
    elem = x.element_size()
    # read x + read state + read weight + write state + write outputs
    bytes_moved = (2 * batch * CHANNELS * KERNEL + CHANNELS * KERNEL) * elem
    rep = max(50, min(1000, 4_000_000 // (batch * CHANNELS)))
    t_ours = bench_ms(
        lambda: tinyops.causal_conv_decode(x, state, weight, SPLIT, "silu"), 10, rep
    )
    t_torch = bench_ms(torch_step, 10, rep)

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    return dict(
        n=batch,
        numel=batch * CHANNELS,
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
        for batch in BATCHES:
            r = measure(device, dtype, batch)
            results[name].append(r)
            print(
                f"[{name}] batch={batch:>3,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms  "
                f"speedup={r['speedup']:.2f}x"
            )
    write_results(
        BENCH_DIR / "benchmark_results.md",
        "Causal Conv Decode",
        props,
        peak_bw,
        peak_tflops,
        2 * KERNEL,
        "read x + read state + read weight + write state + write out: (2 * batch + 1) * C * K * elem_size",
        results,
        "n",
        "batch",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "Causal conv decode (channels=8192, kernel=4)",
        props,
        results,
        "n",
        "batch",
        "tinyops.causal_conv_decode",
        "torch conv1d decode step",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
