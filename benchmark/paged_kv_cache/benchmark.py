"""Benchmark append_paged_kv_cache / reshape_and_cache_flash.

Sweeps heads=2, head_dim=128, block/page size 16 and total tokens in
{4, 16, 64, 256, 1024} for float32 / float16 / bfloat16 against PyTorch
advanced-indexing baselines and writes one markdown table and plot per operator
under benchmark/paged_kv_cache/.

Run with::

    python benchmark/paged_kv_cache/benchmark.py [--device cuda:0]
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

HEADS = 2
HEAD_DIM = 128
PAGE_SIZE = 16
BATCH = 4
TOKENS = [4, 16, 64, 256, 1024]


def _metrics(t_ms: float, bytes_moved: int):
    return bytes_moved / (t_ms * 1e-3) / 1e9


def _append_setup(device, dtype, tokens):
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
    nnz = BATCH * tokens_per_req
    append_key = torch.randn(nnz, HEADS, HEAD_DIM, device=device, dtype=dtype)
    append_value = torch.randn(nnz, HEADS, HEAD_DIM, device=device, dtype=dtype)
    k_cache = torch.zeros(num_pages, PAGE_SIZE, HEADS, HEAD_DIM, device=device, dtype=dtype)
    v_cache = torch.zeros(num_pages, PAGE_SIZE, HEADS, HEAD_DIM, device=device, dtype=dtype)
    return (append_key, append_value, batch_indices, positions, k_cache, v_cache,
            kv_indices, kv_indptr, kv_last)


def measure_append(device, dtype, tokens):
    (append_key, append_value, batch_indices, positions, k_cache, v_cache,
     kv_indices, kv_indptr, kv_last) = _append_setup(device, dtype, tokens)

    def torch_fn():
        b = batch_indices.long()
        pos = positions.long()
        page_iter = kv_indptr[b].long() + pos // PAGE_SIZE
        phys = kv_indices[page_iter].long()
        entry = pos % PAGE_SIZE
        k_cache[phys, entry] = append_key
        v_cache[phys, entry] = append_value

    tinyops.append_paged_kv_cache(
        append_key, append_value, batch_indices, positions, (k_cache, v_cache),
        kv_indices, kv_indptr, kv_last, "NHD",
    )
    numel = append_key.numel()
    elem = append_key.element_size()
    bytes_moved = 4 * numel * elem
    rep = max(20, min(2000, 200_000_000 // max(numel, 1)))
    t_o = bench_ms(
        lambda: tinyops.append_paged_kv_cache(
            append_key, append_value, batch_indices, positions, (k_cache, v_cache),
            kv_indices, kv_indptr, kv_last, "NHD",
        ),
        10, rep,
    )
    t_t = bench_ms(torch_fn, 10, rep)
    return dict(rows=tokens, numel=numel, mb=bytes_moved / 1e6, t_ours=t_o,
                bw_ours=_metrics(t_o, bytes_moved), tf_ours=0.0, t_torch=t_t,
                bw_torch=_metrics(t_t, bytes_moved), tf_torch=0.0, speedup=t_t / t_o)


def _flash_setup(device, dtype, tokens):
    torch.manual_seed(1)
    num_blocks = math.ceil(tokens / PAGE_SIZE) + 2
    key = torch.randn(tokens, HEADS, HEAD_DIM, device=device, dtype=dtype)
    value = torch.randn(tokens, HEADS, HEAD_DIM, device=device, dtype=dtype)
    slots = torch.randperm(num_blocks * PAGE_SIZE, device=device)[:tokens].to(torch.int32)
    k_cache = torch.zeros(num_blocks, PAGE_SIZE, HEADS, HEAD_DIM, device=device, dtype=dtype)
    v_cache = torch.zeros(num_blocks, PAGE_SIZE, HEADS, HEAD_DIM, device=device, dtype=dtype)
    return key, value, k_cache, v_cache, slots


def measure_flash(device, dtype, tokens):
    key, value, k_cache, v_cache, slots = _flash_setup(device, dtype, tokens)

    def torch_fn():
        block = (slots.long() // PAGE_SIZE)
        entry = slots.long() % PAGE_SIZE
        k_cache[block, entry] = key
        v_cache[block, entry] = value

    tinyops.reshape_and_cache_flash(key, value, k_cache, v_cache, slots)
    numel = key.numel()
    elem = key.element_size()
    bytes_moved = 4 * numel * elem
    rep = max(20, min(2000, 200_000_000 // max(numel, 1)))
    t_o = bench_ms(
        lambda: tinyops.reshape_and_cache_flash(key, value, k_cache, v_cache, slots), 10, rep
    )
    t_t = bench_ms(torch_fn, 10, rep)
    return dict(rows=tokens, numel=numel, mb=bytes_moved / 1e6, t_ours=t_o,
                bw_ours=_metrics(t_o, bytes_moved), tf_ours=0.0, t_torch=t_t,
                bw_torch=_metrics(t_t, bytes_moved), tf_torch=0.0, speedup=t_t / t_o)


SWEEPS = [
    ("append_paged_kv_cache", measure_append,
     "append_paged_kv_cache (batch=4, heads=2, head_dim=128, page_size=16)", 0,
     "read append_k/v, write paged k/v cache", "benchmark_append_paged_kv_cache"),
    ("reshape_and_cache_flash", measure_flash,
     "reshape_and_cache_flash (heads=2, head_dim=128, block_size=16)", 0,
     "read key/value, write paged key/value cache", "benchmark_reshape_and_cache_flash"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)
    peak_tflops = peak_fp32_tflops(props)
    for op_name, fn, title, flops_per_elem, traffic, stem in SWEEPS:
        results = {}
        for name, dtype in DTYPES:
            results[name] = []
            for tokens in TOKENS:
                r = fn(device, dtype, tokens)
                results[name].append(r)
                print(
                    f"[{op_name} {name}] tokens={tokens:>5,d}  ours={r['t_ours']:.4f} ms "
                    f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms  "
                    f"speedup={r['speedup']:.2f}x"
                )
        write_results(
            BENCH_DIR / f"{stem}_results.md", title, props, peak_bw, peak_tflops,
            flops_per_elem, traffic, results, "rows", "tokens",
        )
        plot_bandwidth(
            BENCH_DIR / f"{stem}.png", title, props, results, "numel",
            "tokens x heads x head_dim", f"tinyops.{op_name}", "torch advanced indexing",
        )


if __name__ == "__main__":
    main()
