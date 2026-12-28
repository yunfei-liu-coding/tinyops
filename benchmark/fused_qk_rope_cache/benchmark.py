"""Benchmark fused_qk_rope_reshape_and_cache.

Sweeps tokens in {4, 16, 64, 256, 1024} for float32 / float16 / bfloat16 with
GQA (Hq=16, Hk=4, head_dim=128, rope_dim=128), flash NHD layout
(block_size=16), against a PyTorch composite (RoPE on q/k + scatter into the
paged cache) and writes the markdown table and plot under
benchmark/fused_qk_rope_cache/.

Run with::

    python benchmark/fused_qk_rope_cache/benchmark.py [--device cuda:0]
"""
from __future__ import annotations

import argparse
import math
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

HQ = 16
HK = 4
HEAD_DIM = 128
ROPE_DIM = 128
BLOCK_SIZE = 16
TOKENS = [4, 16, 64, 256, 1024]
CAP = 2048


def _metrics(t_ms: float, bytes_moved: int) -> float:
    return bytes_moved / (t_ms * 1e-3) / 1e9


def _setup(device, dtype, tokens):
    torch.manual_seed(0)
    num_blocks = max(2, math.ceil(tokens / BLOCK_SIZE) + 2)
    q = torch.randn(tokens, HQ, HEAD_DIM, device=device, dtype=dtype)
    k = torch.randn(tokens, HK, HEAD_DIM, device=device, dtype=dtype)
    v = torch.randn(tokens, HK, HEAD_DIM, device=device, dtype=dtype)
    freqs = 1.0 / (
        10000.0 ** (torch.arange(0, ROPE_DIM // 2, device=device, dtype=torch.float32)
                     / (ROPE_DIM // 2))
    )
    angles = torch.arange(CAP, device=device, dtype=torch.float32)[:, None] * freqs[None, :]
    cs = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()
    positions = torch.randint(0, CAP, (tokens,), device=device, dtype=torch.int64)
    slot = torch.randperm(num_blocks * BLOCK_SIZE, device=device)[:tokens].to(torch.int64)
    k_cache = torch.zeros(num_blocks, BLOCK_SIZE, HK, HEAD_DIM, device=device, dtype=dtype)
    v_cache = torch.zeros(num_blocks, BLOCK_SIZE, HK, HEAD_DIM, device=device, dtype=dtype)
    return q, k, v, k_cache, v_cache, slot, positions, cs


def _torch_fn(q, k, v, k_cache, v_cache, slot, positions, cs, dtype):
    def rope(x):
        xf = x.float()
        cs_pos = cs[positions.long()][:, None, :]
        half = ROPE_DIM // 2
        n1 = xf[..., :half]
        n2 = xf[..., half:ROPE_DIM]
        out = xf.clone()
        out[..., :half] = n1 * cs_pos[..., :half] - n2 * cs_pos[..., half:ROPE_DIM]
        out[..., half:ROPE_DIM] = n2 * cs_pos[..., :half] + n1 * cs_pos[..., half:ROPE_DIM]
        return out.to(dtype)

    q_out = rope(q)
    k_out = rope(k)
    block = slot // BLOCK_SIZE
    entry = slot % BLOCK_SIZE
    k_cache[block, entry] = k_out
    v_cache[block, entry] = v
    return q_out, k_out


def measure(device, dtype, tokens):
    q, k, v, k_cache, v_cache, slot, positions, cs = _setup(device, dtype, tokens)

    def torch_call():
        return _torch_fn(q, k, v, k_cache, v_cache, slot, positions, cs, dtype)

    def ours_call():
        return tinyops.fused_qk_rope_reshape_and_cache(
            q, k, v, k_cache, v_cache, slot, positions, cs, 1.0, 1.0, True, True, ROPE_DIM
        )

    ours_call()
    torch_call()
    torch.cuda.synchronize()
    elem = q.element_size()
    numel = tokens * (HQ + 2 * HK) * HEAD_DIM
    bytes_moved = (
        2 * tokens * (HQ + HK) * HEAD_DIM * elem
        + tokens * (HK + 2 * HK) * HEAD_DIM * elem
        + tokens * ROPE_DIM * 4
    )
    rep = max(20, min(2000, 200_000_000 // max(numel, 1)))
    t_o = bench_ms(ours_call, 10, rep)
    t_t = bench_ms(torch_call, 10, rep)
    return dict(rows=tokens, numel=numel, mb=bytes_moved / 1e6, t_ours=t_o,
                bw_ours=_metrics(t_o, bytes_moved), tf_ours=0.0, t_torch=t_t,
                bw_torch=_metrics(t_t, bytes_moved), tf_torch=0.0, speedup=t_t / t_o)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)
    peak_tflops = peak_fp32_tflops(props)
    title = (
        "fused_qk_rope_reshape_and_cache "
        f"(Hq={HQ}, Hk={HK}, head_dim={HEAD_DIM}, block_size={BLOCK_SIZE})"
    )
    traffic = (
        "read q/k/v + cos/sin rows, write q_out/k_out + paged k/v cache rows"
    )
    results = {}
    for name, dtype in DTYPES:
        results[name] = []
        for tokens in TOKENS:
            r = measure(device, dtype, tokens)
            results[name].append(r)
            print(
                f"[{name}] tokens={tokens:>5,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms  "
                f"speedup={r['speedup']:.2f}x"
            )
    write_results(
        BENCH_DIR / "benchmark_results.md", title, props, peak_bw, peak_tflops,
        6, traffic, results, "rows", "tokens",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png", title, props, results, "numel",
        "tokens x (Hq + 2*Hk) x head_dim", "tinyops.fused_qk_rope_reshape_and_cache",
        "torch composite",
    )


if __name__ == "__main__":
    main()
