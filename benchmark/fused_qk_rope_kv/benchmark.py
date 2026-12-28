"""Benchmark fused_qk_norm_rope_append_paged_kv_cache.

Sweeps total tokens in {4, 16, 64, 256, 1024} for float32 / float16 /
bfloat16 with GQA (Hq=16, Hk=4, head_dim=128, rotary_dim=128), page_size=16,
batch=4, against a PyTorch composite (per-head RMSNorm + NeoX RoPE +
advanced-indexing paged KV append) and writes the markdown table and plot
under benchmark/fused_qk_rope_kv/.

Run with::

    python benchmark/fused_qk_rope_kv/benchmark.py [--device cuda:0]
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
ROTARY_DIM = 128
PAGE_SIZE = 16
BATCH = 4
TOKENS = [4, 16, 64, 256, 1024]
EPS = 1e-6


def _metrics(t_ms: float, bytes_moved: int) -> float:
    return bytes_moved / (t_ms * 1e-3) / 1e9


def _setup(device, dtype, tokens):
    torch.manual_seed(0)
    tokens_per_req = tokens // BATCH
    pages_per_req = max(1, math.ceil(tokens_per_req / PAGE_SIZE))
    num_pages = BATCH * pages_per_req + 4
    kv_indptr = torch.arange(0, BATCH + 1, device=device, dtype=torch.int32) * pages_per_req
    kv_indices = torch.randperm(num_pages, device=device)[: BATCH * pages_per_req].to(torch.int32)
    kv_last = torch.full((BATCH,), tokens_per_req - (pages_per_req - 1) * PAGE_SIZE,
                         device=device, dtype=torch.int32)
    batch_indices = torch.arange(BATCH, device=device, dtype=torch.int32).repeat_interleave(
        tokens_per_req
    )
    positions = torch.arange(tokens_per_req, device=device, dtype=torch.int32).repeat(BATCH)
    cap = tokens_per_req + 2
    q = torch.randn(tokens, HQ, HEAD_DIM, device=device, dtype=dtype)
    k = torch.randn(tokens, HK, HEAD_DIM, device=device, dtype=dtype)
    v = torch.randn(tokens, HK, HEAD_DIM, device=device, dtype=dtype)
    qw = torch.randn(HEAD_DIM, device=device, dtype=dtype)
    kw = torch.randn(HEAD_DIM, device=device, dtype=dtype)
    cs = torch.rand(cap, ROTARY_DIM, device=device, dtype=torch.float32) * 2.0 - 1.0
    k_cache = torch.zeros(num_pages, PAGE_SIZE, HK, HEAD_DIM, device=device, dtype=dtype)
    v_cache = torch.zeros(num_pages, PAGE_SIZE, HK, HEAD_DIM, device=device, dtype=dtype)
    return (q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache,
            kv_indices, kv_indptr, kv_last)


def _torch_fn(q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache,
              kv_indices, kv_indptr, kv_last, dtype):
    def norm_rope(x, w):
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + EPS)
        n = (xf * inv * w.float()).to(dtype).float()
        cs_pos = cs[positions.long()][:, None, :]
        half = ROTARY_DIM // 2
        out = n.clone()
        n1 = n[..., :half]
        n2 = n[..., half:ROTARY_DIM]
        out[..., :half] = n1 * cs_pos[..., :half] - n2 * cs_pos[..., half:ROTARY_DIM]
        out[..., half:ROTARY_DIM] = n2 * cs_pos[..., :half] + n1 * cs_pos[..., half:ROTARY_DIM]
        return out.to(dtype)

    q_out = norm_rope(q, qw)
    k_rot = norm_rope(k, kw)
    page_iter = kv_indptr[batch_indices.long()].long() + positions.long() // PAGE_SIZE
    phys = kv_indices[page_iter].long()
    entry = positions.long() % PAGE_SIZE
    k_cache[phys, entry] = k_rot
    v_cache[phys, entry] = v
    return q_out


def measure(device, dtype, tokens):
    (q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache,
     kv_indices, kv_indptr, kv_last) = _setup(device, dtype, tokens)

    def torch_call():
        return _torch_fn(q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache,
                         kv_indices, kv_indptr, kv_last, dtype)

    def ours_call():
        return tinyops.fused_qk_norm_rope_append_paged_kv_cache(
            q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache,
            kv_indices, kv_indptr, kv_last, EPS, True, None, "NHD",
        )

    ours_call()
    torch_call()
    torch.cuda.synchronize()
    elem = q.element_size()
    numel = tokens * (HQ + 2 * HK) * HEAD_DIM
    bytes_moved = (
        2 * numel * elem + tokens * ROTARY_DIM * 4 + 2 * HEAD_DIM * elem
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
        "fused_qk_norm_rope_append_paged_kv_cache "
        f"(batch={BATCH}, Hq={HQ}, Hk={HK}, head_dim={HEAD_DIM}, page_size={PAGE_SIZE})"
    )
    traffic = (
        "read q/k/v + weights + cos/sin rows, write q_out + paged k/v cache"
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
        "tokens x (Hq + 2*Hk) x head_dim", "tinyops fused op", "torch composite",
    )


if __name__ == "__main__":
    main()
