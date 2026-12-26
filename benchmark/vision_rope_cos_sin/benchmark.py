"""Benchmark tinyops.vision_rope_cos_sin against a torch eager reference.

Run with::

    python benchmark/vision_rope_cos_sin/benchmark.py [--device cuda:0]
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

HEAD_DIM = 72  # Qwen3-VL vision tower: hidden 1152 / 16 heads
NUM_PATCHES = [256, 1024, 4096]


def _torch_ref(position_ids, inv_freq):
    freqs = position_ids.float().unsqueeze(-1) * inv_freq
    freqs = freqs.flatten(1)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def measure(device: torch.device, _dtype: torch.dtype, num_patches: int) -> dict:
    torch.manual_seed(0)
    pos = torch.randint(0, 64, (num_patches, 2), device=device)
    dim = HEAD_DIM // 2
    inv = 1.0 / (10000 ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    c, s = tinyops.vision_rope_cos_sin(pos, inv)
    rc, rs = _torch_ref(pos, inv)
    torch.testing.assert_close(c, rc, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(s, rs, rtol=1e-5, atol=1e-5)
    bytes_moved = 2 * num_patches * HEAD_DIM * 4
    rep = max(20, min(500, 200_000 // num_patches))
    t_ours = bench_ms(lambda: tinyops.vision_rope_cos_sin(pos, inv), 10, rep)
    t_torch = bench_ms(lambda: _torch_ref(pos, inv), 10, rep)

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    return dict(
        n=num_patches,
        numel=num_patches * HEAD_DIM,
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
        for n in NUM_PATCHES:
            r = measure(device, dtype, n)
            results[name].append(r)
            print(
                f"[{name}] patches={n:>5,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "Vision RoPE cos/sin",
        props,
        peak_bw,
        peak_tflops,
        0,
        "cos + sin output write: 2 * N * head_dim * 4 bytes",
        results,
        "n",
        "num_patches",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "Axial 2-D vision RoPE cos/sin (head_dim=72)",
        props,
        results,
        "n",
        "num_patches",
        "tinyops.vision_rope_cos_sin",
        "torch eager axial",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
