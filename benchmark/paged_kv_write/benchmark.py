"""Benchmark tinyops.paged_kv_write against per-layer torch scatter writes.

Qwen3.5-4B full-attention shape: 8 layers, Hk = 2, head_dim = 128,
block_size = 16, sweeping the number of tokens T. Baseline is the old path:
two advanced-indexing scatter assignments per layer (K and V separately).
Also reports the fused op called once per layer (8 launches) to separate the
kernel launch cost from the memory copy cost.

Run with::

    python benchmark/paged_kv_write/benchmark.py [--device cuda:0]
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
from _bench_common import DTYPES, bench_ms, peak_memory_bandwidth_gbs  # noqa: E402

NUM_LAYERS = 8
NUM_BLOCKS = 1024
NUM_HEADS = 2
HEAD_DIM = 128
BLOCK_SIZE = 16
TOKENS = [1, 4, 16, 64, 256, 1024]


def _torch_scatter(k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets):
    for lid, k, v in zip(layer_ids, ks, vs):
        k_cache[lid][block_ids, :, offsets, :] = k
        v_cache[lid][block_ids, :, offsets, :] = v


def measure(device: torch.device, dtype: torch.dtype, num_tokens: int) -> dict:
    torch.manual_seed(0)
    k_cache = torch.randn(
        NUM_LAYERS, NUM_BLOCKS, NUM_HEADS, BLOCK_SIZE, HEAD_DIM, device=device
    ).to(dtype)
    v_cache = torch.randn_like(k_cache)
    ks = [
        torch.randn(num_tokens, NUM_HEADS, HEAD_DIM, device=device).to(dtype)
        for _ in range(NUM_LAYERS)
    ]
    vs = [torch.randn_like(k) for k in ks]
    layer_ids = list(range(NUM_LAYERS))
    flat = torch.randperm(NUM_BLOCKS * BLOCK_SIZE, device=device)[:num_tokens]
    block_ids = (flat // BLOCK_SIZE).to(torch.int32).contiguous()
    offsets = (flat % BLOCK_SIZE).to(torch.int32).contiguous()

    k_ref, v_ref = k_cache.clone(), v_cache.clone()
    _torch_scatter(k_ref, v_ref, ks, vs, layer_ids, block_ids, offsets)
    k_out, v_out = k_cache.clone(), v_cache.clone()
    tinyops.paged_kv_write(k_out, v_out, ks, vs, block_ids, offsets, layer_ids=layer_ids)
    torch.testing.assert_close(k_out, k_ref, rtol=0, atol=0)
    torch.testing.assert_close(v_out, v_ref, rtol=0, atol=0)

    rep = max(20, min(2000, 50_000_000 // max(1, NUM_LAYERS * num_tokens * NUM_HEADS * HEAD_DIM)))
    t_fused = bench_ms(
        lambda: tinyops.paged_kv_write(
            k_cache, v_cache, ks, vs, block_ids, offsets, layer_ids=layer_ids
        ),
        10,
        rep,
    )

    def per_layer():
        for lid, k, v in zip(layer_ids, ks, vs):
            tinyops.paged_kv_write(
                k_cache, v_cache, [k], [v], block_ids, offsets, layer_ids=[lid]
            )

    t_per_layer = bench_ms(per_layer, 10, rep)
    t_torch = bench_ms(
        lambda: _torch_scatter(k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets), 10, rep
    )
    bytes_moved = NUM_LAYERS * num_tokens * NUM_HEADS * HEAD_DIM * 2 * k_cache.element_size()
    return dict(
        tokens=num_tokens,
        mb=bytes_moved / 1e6,
        t_fused=t_fused,
        t_per_layer=t_per_layer,
        t_torch=t_torch,
        bw_fused=bytes_moved / (t_fused * 1e-3) / 1e9,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)

    results: dict[str, list[dict]] = {}
    for name, dtype in DTYPES:
        results[name] = []
        for num_tokens in TOKENS:
            r = measure(device, dtype, num_tokens)
            results[name].append(r)
            print(
                f"[{name}] T={num_tokens:>5,d}  fused={r['t_fused']:.4f} ms ({r['bw_fused']:5.1f} GB/s)  "
                f"per-layer={r['t_per_layer']:.4f} ms  torch={r['t_torch']:.4f} ms  "
                f"speedup={r['t_torch'] / r['t_fused']:.2f}x"
            )

    lines = [
        f"# Paged KV Write Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak HBM bandwidth: {peak_bw:.1f} GB/s",
        f"- Configuration: {NUM_LAYERS} layers, Hk = {NUM_HEADS}, head_dim = {HEAD_DIM}, "
        f"block_size = {BLOCK_SIZE}",
        "- Baseline: per-layer torch advanced-indexing scatter (K and V separately, 2 kernels per layer)",
        "- `per-layer`: the fused op launched once per layer (8 launches); `fused`: all layers in one launch",
    ]
    for name, _ in DTYPES:
        lines += [
            "",
            f"## dtype = {name}",
            "",
            "| tokens | bytes (MB) | fused (ms) | fused GB/s | per-layer (ms) | torch scatter (ms) | speedup |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in results[name]:
            lines.append(
                f"| {r['tokens']:,} | {r['mb']:.3f} | {r['t_fused']:.4f} | {r['bw_fused']:.1f} "
                f"| {r['t_per_layer']:.4f} | {r['t_torch']:.4f} | {r['t_torch'] / r['t_fused']:.2f}x |"
            )
    (BENCH_DIR / "benchmark_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
