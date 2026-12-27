"""Benchmark tinyops.grouped_gemm_w4a16 against a torch dequant + per-expert loop.

x / weight scales are bfloat16 (Qwen4-35B-A3B expert dtype); the output dtype
sweeps float32 / float16 / bfloat16. Shape matches the W8A8/W4A8 grouped GEMM
benchmarks: ``K=2560``, ``N=1024``, ``group_size=128``, ``experts=64``,
``topk=8``, ``block_m=64``.

Run with::

    python benchmark/grouped_gemm_w4a16/benchmark.py [--device cuda:0]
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
OUT_FEATURES = 1024
NUM_EXPERTS = 64
TOPK = 8
BLOCK_M = 64
GROUP_SIZE = 128
TOKENS = [1, 32, 128, 512]
X_DTYPE = torch.bfloat16
CHECK_REL_L2 = {torch.float32: 1e-3, torch.float16: 2e-2, torch.bfloat16: 5e-2}


def _torch_ref(x, w_deq, expert_ids, block_m, limit, out_dtype):
    """Eager baseline: per-expert fp32 matmul with pre-dequantized fp32 weights."""
    M, _ = x.shape
    E, N, K = w_deq.shape
    xf = x.float()
    y = torch.zeros((M, N), dtype=torch.float32, device=x.device)
    num_blocks = (M + block_m - 1) // block_m
    for b, e in enumerate(expert_ids[:num_blocks].tolist()):
        if e < 0 or e >= E:
            continue
        r0 = b * block_m
        r1 = min(M, r0 + block_m, limit)
        if r0 >= r1:
            continue
        y[r0:r1] = xf[r0:r1] @ w_deq[e].T
    return y.to(out_dtype)


def measure(device, out_dtype, tokens):
    torch.manual_seed(0)
    topk_ids = torch.randint(0, NUM_EXPERTS, (tokens, TOPK), device=device, dtype=torch.int32)
    sorted_ids, expert_ids, num_post = tinyops.moe_align_block_size(
        topk_ids, NUM_EXPERTS, BLOCK_M
    )
    M = sorted_ids.numel()
    x = (torch.randn(M, HIDDEN, device=device) * 0.5).to(X_DTYPE)
    torch.manual_seed(1)
    w = (torch.randn(NUM_EXPERTS, OUT_FEATURES, HIDDEN, device=device) * 0.02).to(X_DTYPE)
    qws, wss, qzs = [], [], []
    for e in range(NUM_EXPERTS):
        qw, sc, qz = tinyops.quantize_awq_weight(w[e], GROUP_SIZE)
        qws.append(qw)
        wss.append(sc)
        qzs.append(qz)
    qweight = torch.stack(qws, dim=0).contiguous()
    scales = torch.stack(wss, dim=0).contiguous()
    qzeros = torch.stack(qzs, dim=0).contiguous()
    groups = scales.shape[1]
    w_deq = torch.stack(
        [
            tinyops.awq_dequantize(qweight[e], scales[e], qzeros[e]).float().t().contiguous()
            for e in range(NUM_EXPERTS)
        ],
        dim=0,
    ).contiguous()

    y = tinyops.grouped_gemm_w4a16(
        x, qweight, scales, qzeros, expert_ids, BLOCK_M, num_rows=num_post, out_dtype=out_dtype
    )
    active_rows = int(num_post.item())
    ref = _torch_ref(x, w_deq, expert_ids, BLOCK_M, active_rows, out_dtype)
    rel_l2 = torch.linalg.vector_norm(y.float() - ref.float()) / torch.linalg.vector_norm(
        ref.float()
    ).clamp_min(1e-6)
    assert float(rel_l2) < CHECK_REL_L2[out_dtype], f"rel_l2={float(rel_l2):.4f}"

    num_blocks = (M + BLOCK_M - 1) // BLOCK_M
    active_blocks = [int(e) for e in expert_ids[:num_blocks].tolist() if 0 <= int(e) < NUM_EXPERTS]
    active_blocks = active_blocks[: (active_rows + BLOCK_M - 1) // BLOCK_M]
    active_experts = len(set(active_blocks))
    flops = 2 * active_rows * OUT_FEATURES * HIDDEN
    elem_x = x.element_size()
    elem_out = torch.empty((), dtype=out_dtype).element_size()
    weight_bytes = OUT_FEATURES * HIDDEN // 2 + groups * OUT_FEATURES * elem_x + groups * OUT_FEATURES // 2
    bytes_moved = (
        active_rows * HIDDEN * elem_x
        + active_experts * weight_bytes
        + active_rows * OUT_FEATURES * elem_out
    )
    rep = max(5, min(30, 100_000 // max(active_rows, 1)))
    t_ours = bench_ms(
        lambda: tinyops.grouped_gemm_w4a16(
            x, qweight, scales, qzeros, expert_ids, BLOCK_M, num_rows=num_post,
            out_dtype=out_dtype,
        ),
        5,
        rep,
    )
    t_torch = bench_ms(
        lambda: _torch_ref(x, w_deq, expert_ids, BLOCK_M, active_rows, out_dtype), 5, rep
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
    tensor_roof = peak_tensor_tflops(props)
    peak_by_dtype = {name: tensor_roof for name, _ in DTYPES}
    peak_labels = {name: "FP16/BF16 Tensor Core (FP32 accumulate)" for name, _ in DTYPES}

    results = {}
    for name, out_dtype in DTYPES:
        results[name] = []
        for tokens in TOKENS:
            r = measure(device, out_dtype, tokens)
            results[name].append(r)
            print(
                f"[x=bfloat16 out={name}] tokens={tokens:>4,d}  active_rows={r['numel']:>5,d}  "
                f"ours={r['t_ours']:.4f} ms ({r['tf_ours']:5.2f} TFLOPS)  "
                f"torch={r['t_torch']:.4f} ms ({r['tf_torch']:5.2f} TFLOPS)  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "grouped_gemm_w4a16 (x=bfloat16, N=1024, K=2560, group_size=128, experts=64, topk=8, "
        "block_m=64, num_rows=num_post)",
        props,
        peak_bw,
        peak_tflops,
        2 * OUT_FEATURES * HIDDEN,
        "read active bf16 x rows + active int4 weights/group scales/zeros + write active y rows "
        "(torch baseline: dequantized fp32 weights, per-expert fp32 matmul)",
        results,
        "n",
        "tokens",
        peak_by_dtype=peak_by_dtype,
        peak_labels=peak_labels,
    )
    plot_tflops(
        BENCH_DIR / "benchmark.png",
        "grouped_gemm_w4a16 (x=bfloat16, N=1024, K=2560, G=128, experts=64, topk=8, block_m=64)",
        props,
        results,
        "n",
        "tokens",
        "tinyops.grouped_gemm_w4a16",
        "torch dequant + per-expert loop",
        peak_by_dtype=peak_by_dtype,
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
