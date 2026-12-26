"""Benchmark tinyops.cu_seqlens_from_grid against a torch eager reference.

Run with::

    python benchmark/cu_seqlens_from_grid/benchmark.py [--device cuda:0]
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
    bench_ms,
    peak_fp32_tflops,
    peak_memory_bandwidth_gbs,
    plot_bandwidth,
    write_results,
)

NUM_IMAGES = [1, 4, 16]


def _torch_ref(grid_thw):
    cu = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
        dim=0, dtype=torch.int32
    )
    return torch.cat([torch.zeros(1, dtype=torch.int32, device=grid_thw.device), cu])


def measure(device: torch.device, _dtype: torch.dtype, num_images: int) -> dict:
    torch.manual_seed(0)
    t = torch.randint(1, 5, (num_images,), device=device)
    h = torch.randint(4, 33, (num_images,), device=device)
    w = torch.randint(4, 33, (num_images,), device=device)
    grid = torch.stack([t, h, w], dim=-1).to(torch.int32).contiguous()
    cu = tinyops.cu_seqlens_from_grid(grid)
    ref = _torch_ref(grid)
    assert torch.equal(cu, ref)
    bytes_moved = (grid.numel() + cu.numel()) * 4
    rep = 200
    t_ours = bench_ms(lambda: tinyops.cu_seqlens_from_grid(grid), 10, rep)
    t_torch = bench_ms(lambda: _torch_ref(grid), 10, rep)

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    return dict(
        n=num_images,
        numel=int(cu.numel()),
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
        for n in NUM_IMAGES:
            r = measure(device, dtype, n)
            results[name].append(r)
            print(
                f"[{name}] images={n:>3,d}  ours={r['t_ours']:.4f} ms  "
                f"torch={r['t_torch']:.4f} ms  speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "cu_seqlens_from_grid",
        props,
        peak_bw,
        peak_tflops,
        0,
        "grid_thw read + cu_seqlens write: (num_images * 3 + num_frames + 1) * 4 bytes",
        results,
        "n",
        "num_images",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "cu_seqlens_from_grid (t in [1,4], h,w in [4,32])",
        props,
        results,
        "n",
        "num_images",
        "tinyops.cu_seqlens_from_grid",
        "torch repeat_interleave+cumsum",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
