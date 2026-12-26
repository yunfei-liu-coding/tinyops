"""Benchmark tinyops.embedding against torch.nn.functional.embedding on CUDA.

Run with::

    python benchmark/embedding/benchmark.py [--device cuda:0]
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

# Pure gather: no arithmetic per element.
FLOPS_PER_ELEMENT = 0
VOCAB = 151936
HIDDEN = 4096
TOKENS = [1, 16, 64, 256, 1024, 4096, 16384]


def measure(device: torch.device, dtype: torch.dtype, weight: torch.Tensor, n: int) -> dict:
    torch.manual_seed(0)
    indices = torch.randint(0, VOCAB, (n,), dtype=torch.int64, device=device)
    torch.testing.assert_close(tinyops.embedding(weight, indices), F.embedding(indices, weight),
                               rtol=0, atol=0)
    elem = weight.element_size()
    bytes_moved = 2 * n * HIDDEN * elem
    rep = max(20, min(1000, 1_000_000 // n))
    t_ours = bench_ms(lambda: tinyops.embedding(weight, indices), 10, rep)
    t_torch = bench_ms(lambda: F.embedding(indices, weight), 10, rep)

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    return dict(
        n=n,
        numel=n * HIDDEN,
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
        weight = (torch.randn(VOCAB, HIDDEN, dtype=torch.float32, device=device)).to(dtype)
        results[name] = []
        for n in TOKENS:
            r = measure(device, dtype, weight, n)
            results[name].append(r)
            print(
                f"[{name}] tokens={n:>6,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  "
                f"torch={r['t_torch']:.4f} ms ({r['bw_torch']:7.1f} GB/s)  "
                f"speedup={r['speedup']:.2f}x"
            )
        del weight

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "Embedding",
        props,
        peak_bw,
        peak_tflops,
        FLOPS_PER_ELEMENT,
        "2 * tokens * hidden * elem_size",
        results,
        "n",
        "tokens",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "Embedding benchmark",
        props,
        results,
        "n",
        "tokens",
        "tinyops.embedding",
        "torch F.embedding",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
