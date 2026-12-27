"""Benchmark tinyops.grouped_gemm against a torch eager per-expert loop.

Run with::

    python benchmark/grouped_gemm/benchmark.py [--device cuda:0]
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
    dtype_peak_label,
    dtype_peak_tflops,
    peak_fp32_tflops,
    peak_memory_bandwidth_gbs,
    plot_tflops,
    write_results,
)

HIDDEN = 2560
INTER = 1024
NUM_EXPERTS = 64
TOPK = 8
BLOCK_M = 64
TOKENS = [1, 32, 128, 512]
CHECK_REL_L2 = {torch.float32: 1e-3, torch.float16: 2e-2, torch.bfloat16: 5e-2}


def _torch_ref(x, weight, expert_ids, block_m, num_rows):
    M, _ = x.shape
    E, N, _ = weight.shape
    limit = min(M, int(num_rows))
    y = torch.zeros((M, N), dtype=x.dtype, device=x.device)
    num_blocks = (M + block_m - 1) // block_m
    for b, e in enumerate(expert_ids[:num_blocks].tolist()):
        if e < 0 or e >= E:
            continue
        r0 = b * block_m
        r1 = min(M, r0 + block_m, limit)
        if r0 >= r1:
            continue
        y[r0:r1] = x[r0:r1] @ weight[e].T
    return y


def measure(device: torch.device, dtype: torch.dtype, tokens: int) -> dict:
    torch.manual_seed(0)
    topk_ids = torch.randint(0, NUM_EXPERTS, (tokens, TOPK), device=device, dtype=torch.int32)
    sorted_ids, expert_ids, num_post = tinyops.moe_align_block_size(
        topk_ids, NUM_EXPERTS, BLOCK_M
    )
    x = (torch.randn(sorted_ids.numel(), HIDDEN, device=device) * 0.5).to(dtype)
    weight = (torch.randn(NUM_EXPERTS, INTER, HIDDEN, device=device) * 0.02).to(dtype)

    y = tinyops.grouped_gemm(x, weight, expert_ids, BLOCK_M, num_rows=num_post)
    ref = _torch_ref(x, weight, expert_ids, BLOCK_M, int(num_post.item()))
    rel_l2 = (torch.linalg.vector_norm(y.float() - ref.float())
              / torch.linalg.vector_norm(ref.float()).clamp_min(1e-6))
    assert float(rel_l2) < CHECK_REL_L2[dtype], f"rel_l2={float(rel_l2):.4f}"

    active_rows = int(num_post.item())
    num_blocks = (x.shape[0] + BLOCK_M - 1) // BLOCK_M
    active_blocks = [int(e) for e in expert_ids[:num_blocks].tolist() if 0 <= int(e) < NUM_EXPERTS]
    active_blocks = active_blocks[: (active_rows + BLOCK_M - 1) // BLOCK_M]
    active_experts = len(set(active_blocks))
    flops = 2 * active_rows * INTER * HIDDEN
    elem = x.element_size()
    bytes_moved = (
        active_rows * HIDDEN * elem  # read x rows
        + active_experts * INTER * HIDDEN * elem  # read active expert weights
        + active_rows * INTER * elem  # write y rows
    )
    rep = max(5, min(30, 100_000 // max(active_rows, 1)))
    t_ours = bench_ms(
        lambda: tinyops.grouped_gemm(x, weight, expert_ids, BLOCK_M, num_rows=num_post), 5, rep
    )
    t_torch = bench_ms(
        lambda: _torch_ref(x, weight, expert_ids, BLOCK_M, active_rows), 5, rep
    )

    def tf(t_ms: float) -> float:
        return flops / (t_ms * 1e-3) / 1e12

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    return dict(
        n=tokens,
        numel=active_rows,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw(t_ours),
        tf_ours=tf(t_ours),
        t_torch=t_torch,
        bw_torch=bw(t_torch),
        tf_torch=tf(t_torch),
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
    peak_by_dtype = {name: dtype_peak_tflops(props, dtype) for name, dtype in DTYPES}
    peak_labels = {name: dtype_peak_label(dtype) for name, dtype in DTYPES}

    results: dict[str, list[dict]] = {}
    for name, dtype in DTYPES:
        results[name] = []
        for tokens in TOKENS:
            r = measure(device, dtype, tokens)
            results[name].append(r)
            print(
                f"[{name}] tokens={tokens:>4,d}  active_rows={r['numel']:>5,d}  "
                f"ours={r['t_ours']:.4f} ms ({r['tf_ours']:5.2f} TFLOPS)  "
                f"torch={r['t_torch']:.4f} ms ({r['tf_torch']:5.2f} TFLOPS)  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "grouped_gemm (N=1024, K=2560, experts=64, topk=8, block_m=64, num_rows=num_post)",
        props,
        peak_bw,
        peak_tflops,
        2 * INTER * HIDDEN,
        "read active x rows + active expert weights + write active y rows",
        results,
        "n",
        "tokens",
        peak_by_dtype=peak_by_dtype,
        peak_labels=peak_labels,
    )
    plot_tflops(
        BENCH_DIR / "benchmark.png",
        "grouped_gemm (N=1024, K=2560, experts=64, topk=8, block_m=64)",
        props,
        results,
        "n",
        "tokens",
        "tinyops.grouped_gemm",
        "torch per-expert loop",
        peak_by_dtype=peak_by_dtype,
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
