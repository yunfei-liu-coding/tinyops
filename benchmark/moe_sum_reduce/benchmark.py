"""Benchmark tinyops.moe_sum_reduce against a torch eager reference.

Run with::

    python benchmark/moe_sum_reduce/benchmark.py [--device cuda:0]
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

HIDDEN = 2560
NUM_EXPERTS = 64
TOPK = 8
BLOCK_SIZE = 64
TOKENS = [1, 8, 32, 128, 512]
CHECK_TOLERANCES = {
    torch.float32: dict(rtol=1e-4, atol=1e-4),
    torch.float16: dict(rtol=3e-3, atol=3e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}


def _torch_ref(x, topk_weights, sorted_ids, topk, num_tokens):
    ids = sorted_ids.to(torch.int64)
    valid = (ids >= 0) & (ids < num_tokens * topk)
    sel = ids[valid]
    tok = sel // topk
    slot = sel % topk
    out = torch.zeros(num_tokens, x.shape[1], dtype=torch.float32, device=x.device)
    out.index_add_(0, tok, x[valid].float() * topk_weights[tok, slot].unsqueeze(-1))
    return out.to(x.dtype)


def measure(device: torch.device, dtype: torch.dtype, tokens: int) -> dict:
    torch.manual_seed(0)
    topk_ids = torch.randint(0, NUM_EXPERTS, (tokens, TOPK), device=device, dtype=torch.int32)
    sorted_ids, _, _ = tinyops.moe_align_block_size(topk_ids, NUM_EXPERTS, BLOCK_SIZE)
    topk_weights = torch.softmax(torch.randn(tokens, TOPK, device=device), dim=-1)
    x = (torch.randn(sorted_ids.numel(), HIDDEN, device=device) * 0.5).to(dtype)
    out = tinyops.moe_sum_reduce(x, topk_weights, sorted_ids, TOPK, tokens)
    ref = _torch_ref(x, topk_weights, sorted_ids, TOPK, tokens)
    torch.testing.assert_close(out, ref, **CHECK_TOLERANCES[dtype])

    elem = x.element_size()
    n = tokens * TOPK
    bytes_moved = (n * HIDDEN * elem + tokens * HIDDEN * elem + n * 4)
    rep = max(10, min(200, 20_000 // max(tokens, 1)))
    t_ours = bench_ms(
        lambda: tinyops.moe_sum_reduce(x, topk_weights, sorted_ids, TOPK, tokens), 5, rep
    )
    t_torch = bench_ms(lambda: _torch_ref(x, topk_weights, sorted_ids, TOPK, tokens), 5, rep)

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    return dict(
        n=tokens,
        numel=tokens * HIDDEN,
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
        for tokens in TOKENS:
            r = measure(device, dtype, tokens)
            results[name].append(r)
            print(
                f"[{name}] tokens={tokens:>4,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "moe_sum_reduce (hidden=2560, experts=64, topk=8, block_size=64)",
        props,
        peak_bw,
        peak_tflops,
        0,
        "read x rows + fp32 weights + write out rows: (T*k*H + T*H) * elem_size + T*k*4",
        results,
        "n",
        "tokens",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "moe_sum_reduce (hidden=2560, experts=64, topk=8, block_size=64)",
        props,
        results,
        "n",
        "tokens",
        "tinyops.moe_sum_reduce",
        "torch index_add_",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
