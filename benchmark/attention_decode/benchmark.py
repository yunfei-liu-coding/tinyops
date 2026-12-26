"""Benchmark tinyops.attention_decode (paged KV decode) on CUDA.

Run with::

    python benchmark/attention_decode/benchmark.py [--device cuda:0]
"""
from __future__ import annotations

import argparse
import math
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

B, HQ, HK, HEAD_DIM, BLOCK_SIZE = 1, 8, 2, 128, 16
SEQ_LENS = [512, 1024, 2048, 4096, 8192]
# Decode reads K and V once (plus q / out); FLOPs = 2 * 2 * Hq * S * D.
FLOPS_PER_ELEMENT = 4 * HQ // (2 * HK)


def _torch_paged_decode(q, k_cache, v_cache, block_table, seq_lens, sm_scale):
    """Reference: gather paged KV into contiguous layout + torch SDPA."""
    out = torch.empty_like(q)
    bs = k_cache.shape[2]
    for b in range(q.shape[0]):
        length = int(seq_lens[b].item())
        j = torch.arange(length, device=q.device)
        phys = block_table[b, j // bs].long()
        offs = j % bs
        sel_k = k_cache[phys]
        sel_v = v_cache[phys]
        idx = offs.view(-1, 1, 1, 1).expand(-1, sel_k.shape[1], 1, sel_k.shape[3])
        k = sel_k.gather(2, idx).squeeze(2).transpose(0, 1).unsqueeze(0)
        v = sel_v.gather(2, idx).squeeze(2).transpose(0, 1).unsqueeze(0)
        out[b] = F.scaled_dot_product_attention(
            q[b].unsqueeze(0).unsqueeze(2), k, v, scale=sm_scale, enable_gqa=True
        ).squeeze(0).squeeze(1)
    return out


def measure(device: torch.device, dtype: torch.dtype, seq_len: int) -> dict:
    torch.manual_seed(0)
    head_dim = HEAD_DIM
    max_blocks = math.ceil(seq_len / BLOCK_SIZE)
    num_blocks = max_blocks
    q = torch.randn(B, HQ, head_dim, dtype=torch.float32, device=device).to(dtype)
    k_cache = torch.randn(num_blocks, HK, BLOCK_SIZE, head_dim, dtype=torch.float32, device=device).to(dtype)
    v_cache = torch.randn(num_blocks, HK, BLOCK_SIZE, head_dim, dtype=torch.float32, device=device).to(dtype)
    block_table = torch.arange(num_blocks, device=device, dtype=torch.int32).reshape(B, max_blocks)
    seq_lens = torch.full((B,), seq_len, device=device, dtype=torch.int32)
    sm_scale = 1.0 / math.sqrt(head_dim)

    torch.testing.assert_close(
        tinyops.attention_decode(q, k_cache, v_cache, block_table, seq_lens, sm_scale=sm_scale),
        _torch_paged_decode(q, k_cache, v_cache, block_table, seq_lens, sm_scale),
        **TOLERANCES[dtype],
    )

    elem = q.element_size()
    bytes_moved = (2 * B * HK * seq_len * head_dim + B * HQ * head_dim) * elem
    rep = max(20, min(500, 200_000 // seq_len))
    t_ours = bench_ms(
        lambda: tinyops.attention_decode(q, k_cache, v_cache, block_table, seq_lens, sm_scale=sm_scale),
        10,
        rep,
    )
    t_torch = bench_ms(
        lambda: _torch_paged_decode(q, k_cache, v_cache, block_table, seq_lens, sm_scale),
        10,
        rep,
    )

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    return dict(
        n=seq_len,
        numel=B * HK * seq_len * head_dim,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw(t_ours),
        tf_ours=2 * 2 * B * HQ * seq_len * head_dim / (t_ours * 1e-3) / 1e12,
        t_torch=t_torch,
        bw_torch=bw(t_torch),
        tf_torch=2 * 2 * B * HQ * seq_len * head_dim / (t_torch * 1e-3) / 1e12,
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
        for seq_len in SEQ_LENS:
            r = measure(device, dtype, seq_len)
            results[name].append(r)
            print(
                f"[{name}] seq={seq_len:>5,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms "
                f"({r['bw_torch']:7.1f} GB/s)  speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "Attention Decode",
        props,
        peak_bw,
        peak_tflops,
        0,
        "2 * B * Hk * seq_len * D * elem_size (+ q / out)",
        results,
        "n",
        "seq_len",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "Paged decode attention (B=1, Hq=8, Hk=2, D=128, block=16)",
        props,
        results,
        "n",
        "seq_len",
        "tinyops.attention_decode",
        "torch gather + SDPA",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
