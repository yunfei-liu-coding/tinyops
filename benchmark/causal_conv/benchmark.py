"""Benchmark tinyops.causal_conv against a torch composite on CUDA.

Qwen3.5-style GDN pre-conv: ``x=(1, seq, 8192)``, depthwise ``weight=(8192, 1, 4)``,
split ``(2048, 2048, 4096)``, SiLU activation.

Run with::

    python benchmark/causal_conv/benchmark.py [--device cuda:0]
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
    TOLERANCES,
    bench_ms,
    peak_fp32_tflops,
    peak_memory_bandwidth_gbs,
    plot_bandwidth,
    write_results,
)

CHANNELS = 8192
SPLIT_SIZES = (2048, 2048, 4096)
KERNEL = 4
SEQ_LENS = [1, 16, 64, 256, 1024, 4096]
# Per output element: 2*K FLOPs for the depthwise conv + ~4 for SiLU.
FLOPS_PER_ELEMENT = 2 * KERNEL + 4


def torch_causal_conv(x, weight):
    channels = x.shape[-1]
    kernel = weight.shape[-1]
    y = F.conv1d(
        x.transpose(1, 2),
        weight,
        bias=None,
        stride=1,
        padding=kernel - 1,
        groups=channels,
    )[:, :, : x.shape[1]].transpose(1, 2)
    y = F.silu(y)
    return torch.split(y, SPLIT_SIZES, dim=-1)


def reference_fp32(x, weight):
    channels = x.shape[-1]
    kernel = weight.shape[-1]
    y = F.conv1d(
        x.float().transpose(1, 2),
        weight.float(),
        bias=None,
        stride=1,
        padding=kernel - 1,
        groups=channels,
    )[:, :, : x.shape[1]].transpose(1, 2)
    y = F.silu(y).to(x.dtype)
    return torch.split(y, SPLIT_SIZES, dim=-1)


def measure(device: torch.device, dtype: torch.dtype, seq: int) -> dict:
    torch.manual_seed(0)
    x = (torch.randn(1, seq, CHANNELS, dtype=torch.float32, device=device) * 2.0).to(dtype)
    weight = (torch.randn(CHANNELS, 1, KERNEL, dtype=torch.float32, device=device) * 0.5).to(dtype)

    outs = tinyops.causal_conv(x, weight, SPLIT_SIZES, "silu")
    refs = reference_fp32(x, weight)
    for out, ref in zip(outs, refs):
        torch.testing.assert_close(out, ref, **TOLERANCES[dtype])

    elem = x.element_size()
    numel = seq * CHANNELS
    bytes_moved = 2 * numel * elem + CHANNELS * KERNEL * elem
    flops = numel * FLOPS_PER_ELEMENT
    rep = max(20, min(2000, 200_000_000 // numel))
    t_ours = bench_ms(lambda: tinyops.causal_conv(x, weight, SPLIT_SIZES, "silu"), 10, rep)
    t_torch = bench_ms(lambda: torch_causal_conv(x, weight), 10, rep)

    def metrics(t_ms: float) -> tuple[float, float]:
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tf_ours = metrics(t_ours)
    bw_torch, tf_torch = metrics(t_torch)
    return dict(
        seq=seq,
        numel=numel,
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
    peak_tflops = peak_fp32_tflops(props)

    results: dict[str, list[dict]] = {}
    for name, dtype in DTYPES:
        results[name] = []
        for seq in SEQ_LENS:
            r = measure(device, dtype, seq)
            results[name].append(r)
            print(
                f"[{name}] seq={seq:>5,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s, {r['tf_ours']:5.2f} TFLOPS)  "
                f"torch={r['t_torch']:.4f} ms ({r['bw_torch']:7.1f} GB/s)  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "Causal Conv1d + SiLU + Split",
        props,
        peak_bw,
        peak_tflops,
        FLOPS_PER_ELEMENT,
        "2 * numel * elem_size + channels * kernel * elem_size",
        results,
        "seq",
        "seq",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "Causal Conv1d benchmark (channels=8192, kernel=4, split=(2048,2048,4096))",
        props,
        results,
        "numel",
        "input elements",
        "tinyops.causal_conv",
        "torch conv1d + silu + split",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
