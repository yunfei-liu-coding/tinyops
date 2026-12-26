"""Benchmark tinyops.apply_rope against a torch composite on CUDA.

Uses pi0.5-style GQA shapes: ``q=(tokens, 8, 64)``, ``k=(tokens, 2, 64)`` and
fp32 ``cos`` / ``sin`` tables of shape ``(tokens, 64)``.

Run with::

    python docs/apply_rope/benchmark.py [--device cuda:0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

DOC_DIR = Path(__file__).resolve().parent
ROOT = DOC_DIR.parents[1]
for _p in (str(ROOT), str(DOC_DIR.parent)):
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

# Per q/k element: two multiplies and one add in the rotate-half mix.
FLOPS_PER_ELEMENT = 3
HEAD_DIM = 64
Q_HEADS = 8
K_HEADS = 2
TOKENS = [16, 128, 1024, 4096, 16384]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def torch_apply_rope(q, k, cos, sin):
    c = cos.unsqueeze(-2).to(q.dtype)
    s = sin.unsqueeze(-2).to(q.dtype)
    return q * c + rotate_half(q) * s, k * c + rotate_half(k) * s


def reference_fp32(q, k, cos, sin):
    c = cos.unsqueeze(-2).float()
    s = sin.unsqueeze(-2).float()
    qf = q.float()
    kf = k.float()
    return (
        (qf * c + rotate_half(qf) * s).to(q.dtype),
        (kf * c + rotate_half(kf) * s).to(k.dtype),
    )


def measure(device: torch.device, dtype: torch.dtype, tokens: int) -> dict:
    q = (torch.randn(tokens, Q_HEADS, HEAD_DIM, dtype=torch.float32, device=device) * 2.0).to(
        dtype
    )
    k = (torch.randn(tokens, K_HEADS, HEAD_DIM, dtype=torch.float32, device=device) * 2.0).to(
        dtype
    )
    angles = torch.randn(tokens, HEAD_DIM // 2, dtype=torch.float32, device=device)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1).contiguous()
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1).contiguous()

    q_out, k_out = tinyops.apply_rope(q, k, cos, sin)
    ref_q, ref_k = reference_fp32(q, k, cos, sin)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(k_out, ref_k, **TOLERANCES[dtype])

    numel = tokens * (Q_HEADS + K_HEADS) * HEAD_DIM
    elem = q.element_size()
    bytes_moved = 2 * numel * elem + 2 * tokens * HEAD_DIM * 4
    flops = numel * FLOPS_PER_ELEMENT
    rep = max(20, min(2000, 200_000_000 // numel))
    t_ours = bench_ms(lambda: tinyops.apply_rope(q, k, cos, sin), 10, rep)
    t_torch = bench_ms(lambda: torch_apply_rope(q, k, cos, sin), 10, rep)

    def metrics(t_ms: float) -> tuple[float, float]:
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tf_ours = metrics(t_ours)
    bw_torch, tf_torch = metrics(t_torch)
    return dict(
        tokens=tokens,
        numel=numel,
        mb=bytes_moved / 1e6,
        t_ours=t_ours,
        bw_ours=bw_ours,
        tf_ours=tf_ours,
        t_torch=t_torch,
        bw_torch=bw_torch,
        tf_torch=tf_torch,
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
                f"[{name}] tokens={tokens:>6,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s, {r['tf_ours']:5.2f} TFLOPS)  "
                f"torch={r['t_torch']:.4f} ms ({r['bw_torch']:7.1f} GB/s)  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        DOC_DIR / "benchmark_results.md",
        "Apply RoPE",
        props,
        peak_bw,
        peak_tflops,
        FLOPS_PER_ELEMENT,
        "2 * qk_numel * elem_size + 2 * tokens * head_dim * 4 (fp32 cos/sin)",
        results,
        "tokens",
        "tokens",
    )
    plot_bandwidth(
        DOC_DIR / "benchmark.png",
        "Apply RoPE benchmark (Hq=8, Hk=2, head_dim=64, fp32 cos/sin)",
        props,
        results,
        "numel",
        "q/k elements",
        "tinyops.apply_rope",
        "torch composite",
    )
    print(f"wrote {DOC_DIR / 'benchmark.png'} and {DOC_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
