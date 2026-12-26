"""Benchmark tinyops.mrope_cos_sin against a torch eager reference.

Run with::

    python benchmark/mrope_cos_sin/benchmark.py [--device cuda:0]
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

ROTARY_DIM, SECTION = 128, (24, 20, 20)
SEQLENS = [256, 1024, 4096]


def _torch_ref(position_ids, inv_freq, section, scaling=1.0):
    freqs = position_ids.float().unsqueeze(-1) * inv_freq
    ft = freqs[0].clone()
    for dim, offset in ((1, 1), (2, 2)):
        idx = slice(offset, section[dim] * 3, 3)
        ft[..., idx] = freqs[dim, ..., idx]
    emb = torch.cat([ft, ft], dim=-1)
    return emb.cos() * scaling, emb.sin() * scaling


def measure(device: torch.device, _dtype: torch.dtype, seq: int) -> dict:
    torch.manual_seed(0)
    pos = torch.randint(0, 4096, (3, 1, seq), device=device)
    inv = 1.0 / (10000 ** (torch.arange(0, ROTARY_DIM, 2, dtype=torch.float32, device=device) / ROTARY_DIM))
    c, s = tinyops.mrope_cos_sin(pos, inv, SECTION)
    rc, rs = _torch_ref(pos, inv, SECTION)
    torch.testing.assert_close(c, rc, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(s, rs, rtol=1e-5, atol=1e-5)
    bytes_moved = 2 * seq * ROTARY_DIM * 4
    rep = max(20, min(500, 200_000 // seq))
    t_ours = bench_ms(lambda: tinyops.mrope_cos_sin(pos, inv, SECTION), 10, rep)
    t_torch = bench_ms(lambda: _torch_ref(pos, inv, SECTION), 10, rep)

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    return dict(
        n=seq,
        numel=seq * ROTARY_DIM,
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
        for seq in SEQLENS:
            r = measure(device, dtype, seq)
            results[name].append(r)
            print(
                f"[{name}] seq={seq:>5,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "M-RoPE cos/sin",
        props,
        peak_bw,
        peak_tflops,
        0,
        "cos + sin output write: 2 * B * S * rotary_dim * 4 bytes",
        results,
        "n",
        "seq_len",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "Interleaved M-RoPE cos/sin (rotary_dim=128, section=(24,20,20))",
        props,
        results,
        "n",
        "seq_len",
        "tinyops.mrope_cos_sin",
        "torch eager weave",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
