"""Benchmark tinyops.fused_experts against the unfused MoE expert pipeline.

Shape follows Qwen4-35B-A3B MoE: ``hidden=2560``, ``inter=1024``, ``experts=64``,
``topk=8``, ``block_m=64``, tokens swept from decode (1) to chunked prefill
(512). The baseline is the composed tinyops pipeline
``moe_align_block_size -> moe_permute -> grouped_gemm(w13) -> silu_and_mul ->
grouped_gemm(w2) -> moe_sum_reduce``.

Run with::

    python benchmark/fused_experts/benchmark.py [--device cuda:0]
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
    peak_tensor_tflops,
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


def _unfused_pipeline(hidden, w13, w2, topk_weights, topk_ids):
    sorted_ids, expert_ids, num_post = tinyops.moe_align_block_size(
        topk_ids, NUM_EXPERTS, BLOCK_M
    )
    xp = tinyops.moe_permute(hidden, sorted_ids, TOPK)
    gate_up = tinyops.grouped_gemm(xp, w13, expert_ids, BLOCK_M, num_rows=num_post)
    act = tinyops.silu_and_mul(gate_up[:, :INTER].contiguous(), gate_up[:, INTER:].contiguous())
    down = tinyops.grouped_gemm(act, w2, expert_ids, BLOCK_M, num_rows=num_post)
    return tinyops.moe_sum_reduce(down, topk_weights, sorted_ids, TOPK, hidden.shape[0])


def measure(device, dtype, tokens):
    torch.manual_seed(0)
    hidden = (torch.randn(tokens, HIDDEN, device=device) * 0.5).to(dtype)
    w13 = (torch.randn(NUM_EXPERTS, 2 * INTER, HIDDEN, device=device) * 0.02).to(dtype)
    w2 = (torch.randn(NUM_EXPERTS, HIDDEN, INTER, device=device) * 0.02).to(dtype)
    topk_weights, topk_ids = tinyops.topk_softmax(
        torch.randn(tokens, NUM_EXPERTS, device=device), TOPK
    )
    sorted_ids, expert_ids, num_post = tinyops.moe_align_block_size(
        topk_ids, NUM_EXPERTS, BLOCK_M
    )
    active_rows = int(num_post.item())
    active_blocks = expert_ids[: (active_rows + BLOCK_M - 1) // BLOCK_M]
    active_experts = len({int(e) for e in active_blocks.tolist() if 0 <= int(e) < NUM_EXPERTS})

    def fn_ours():
        return tinyops.fused_experts(
            hidden, w13, w2, topk_weights, topk_ids, block_m=BLOCK_M
        )

    def fn_unfused():
        return _unfused_pipeline(hidden, w13, w2, topk_weights, topk_ids)

    out = fn_ours()
    ref = fn_unfused()
    rel_l2 = torch.linalg.vector_norm(out.float() - ref.float()) / torch.linalg.vector_norm(
        ref.float()
    ).clamp_min(1e-6)
    assert float(rel_l2) < CHECK_REL_L2[dtype], f"rel_l2={float(rel_l2):.4f}"

    flops = 6 * active_rows * INTER * HIDDEN
    elem = hidden.element_size()
    weight_bytes = (2 * INTER * HIDDEN + HIDDEN * INTER) * elem
    bytes_moved = (
        active_rows * HIDDEN * elem  # gathered hidden rows
        + active_experts * weight_bytes
        + tokens * HIDDEN * elem  # output
    )
    rep = max(2, min(10, 50_000 // max(active_rows, 1)))
    t_ours = bench_ms(fn_ours, 3, rep)
    t_ref = bench_ms(fn_unfused, 3, rep)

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
        t_torch=t_ref,
        bw_torch=bw(t_ref),
        tf_torch=tf(t_ref),
        speedup=t_ref / t_ours,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)
    peak_tflops = peak_fp32_tflops(props)
    tc_tflops = peak_tensor_tflops(props)
    peak_by_dtype = {
        "float32": peak_tflops,
        "float16": tc_tflops,
        "bfloat16": tc_tflops,
    }
    peak_labels = {
        "float32": "FP32 SIMT FMA (fused_experts SIMT path)",
        "float16": "Tensor Core fp16/bf16 with FP32 accumulate",
        "bfloat16": "Tensor Core fp16/bf16 with FP32 accumulate",
    }

    results = {}
    for name, dtype in DTYPES:
        results[name] = []
        for tokens in TOKENS:
            r = measure(device, dtype, tokens)
            results[name].append(r)
            print(
                f"[{name}] tokens={tokens:>4,d}  active_rows={r['numel']:>5,d}  "
                f"ours={r['t_ours']:.4f} ms ({r['tf_ours']:5.2f} TFLOPS)  "
                f"unfused={r['t_torch']:.4f} ms ({r['tf_torch']:5.2f} TFLOPS)  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "fused_experts (H=2560, I=1024, experts=64, topk=8, block_m=64; f16/bf16 Tensor Core, f32 SIMT)",
        props,
        peak_bw,
        peak_tflops,
        6 * INTER * HIDDEN,
        "gathered hidden rows + active expert weights (w13/w2) + output "
        "(baseline: align + permute + grouped_gemm + silu_and_mul + grouped_gemm + sum_reduce)",
        results,
        "n",
        "tokens",
        peak_by_dtype=peak_by_dtype,
        peak_labels=peak_labels,
    )
    plot_tflops(
        BENCH_DIR / "benchmark.png",
        "fused_experts (H=2560, I=1024, experts=64, topk=8, block_m=64)",
        props,
        results,
        "n",
        "tokens",
        "tinyops.fused_experts",
        "unfused pipeline (align+permute+GEMM+silu+GEMM+sum)",
        peak_by_dtype=peak_by_dtype,
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
