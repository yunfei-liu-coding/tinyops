"""Benchmark tinyops.apply_rope against a torch composite on CUDA.

Runs two configurations:

* full rotary (pi0.5-style): ``q=(tokens, 8, 64)``, ``k=(tokens, 2, 64)``,
  fp32 ``cos`` / ``sin`` of shape ``(tokens, 64)``;
* partial rotary (Qwen3.5-style): ``q=(tokens, 8, 256)``, ``k=(tokens, 2, 256)``,
  fp32 ``cos`` / ``sin`` of shape ``(tokens, 64)`` (leading 64 channels rotated,
  trailing 192 passed through).

Run with::

    python benchmark/apply_rope/benchmark.py [--device cuda:0]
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
    TOLERANCES,
    bench_ms,
    peak_fp32_tflops,
    peak_memory_bandwidth_gbs,
    plot_bandwidth,
    write_results,
)

Q_HEADS = 8
K_HEADS = 2
TOKENS = [16, 128, 1024, 4096, 16384]
CONFIGS = [
    dict(
        name="full",
        head_dim=64,
        rotary_dim=64,
        results_name="benchmark_results.md",
        plot_name="benchmark.png",
    ),
    dict(
        name="partial",
        head_dim=256,
        rotary_dim=64,
        results_name="benchmark_partial_results.md",
        plot_name="benchmark_partial.png",
    ),
]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def torch_apply_rope(q, k, cos, sin):
    def apply(x):
        c = cos.unsqueeze(-2).to(x.dtype)
        s = sin.unsqueeze(-2).to(x.dtype)
        rotary_dim = cos.shape[-1]
        if rotary_dim < x.shape[-1]:
            xr, xp = x[..., :rotary_dim], x[..., rotary_dim:]
            return torch.cat([xr * c + rotate_half(xr) * s, xp], dim=-1)
        return x * c + rotate_half(x) * s

    return apply(q), apply(k)


def reference_fp32(q, k, cos, sin):
    def apply(x):
        rotary_dim = cos.shape[-1]
        c = cos.unsqueeze(-2).float()
        s = sin.unsqueeze(-2).float()
        xf = x.float()
        if rotary_dim < xf.shape[-1]:
            xr, xp = xf[..., :rotary_dim], xf[..., rotary_dim:]
            rot = (xr * c + rotate_half(xr) * s).to(x.dtype)
            return torch.cat([rot, xp.to(x.dtype)], dim=-1)
        return (xf * c + rotate_half(xf) * s).to(x.dtype)

    return apply(q), apply(k)


def measure(device: torch.device, dtype: torch.dtype, tokens: int, head_dim: int,
            rotary_dim: int) -> dict:
    q = (torch.randn(tokens, Q_HEADS, head_dim, dtype=torch.float32, device=device) * 2.0).to(
        dtype
    )
    k = (torch.randn(tokens, K_HEADS, head_dim, dtype=torch.float32, device=device) * 2.0).to(
        dtype
    )
    angles = torch.randn(tokens, rotary_dim // 2, dtype=torch.float32, device=device)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1).contiguous()
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1).contiguous()

    q_out, k_out = tinyops.apply_rope(q, k, cos, sin)
    ref_q, ref_k = reference_fp32(q, k, cos, sin)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(k_out, ref_k, **TOLERANCES[dtype])

    numel = tokens * (Q_HEADS + K_HEADS) * head_dim
    elem = q.element_size()
    bytes_moved = 2 * numel * elem + 2 * tokens * rotary_dim * 4
    flops = tokens * (Q_HEADS + K_HEADS) * rotary_dim * 3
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


def run_config(device: torch.device, props, cfg: dict) -> None:
    peak_bw = peak_memory_bandwidth_gbs(props)
    peak_tflops = peak_fp32_tflops(props)
    head_dim = cfg["head_dim"]
    rotary_dim = cfg["rotary_dim"]
    flops_per_element = 3.0 * rotary_dim / head_dim

    results: dict[str, list[dict]] = {}
    for name, dtype in DTYPES:
        results[name] = []
        for tokens in TOKENS:
            r = measure(device, dtype, tokens, head_dim, rotary_dim)
            results[name].append(r)
            print(
                f"[{cfg['name']}][{name}] tokens={tokens:>6,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s, {r['tf_ours']:5.2f} TFLOPS)  "
                f"torch={r['t_torch']:.4f} ms ({r['bw_torch']:7.1f} GB/s)  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / cfg["results_name"],
        f"Apply RoPE ({cfg['name']} rotary)",
        props,
        peak_bw,
        peak_tflops,
        flops_per_element,
        f"2 * qk_numel * elem_size + 2 * tokens * {rotary_dim} * 4 (fp32 cos/sin)",
        results,
        "tokens",
        "tokens",
    )
    plot_bandwidth(
        BENCH_DIR / cfg["plot_name"],
        f"Apply RoPE benchmark ({cfg['name']} rotary, Hq={Q_HEADS}, Hk={K_HEADS}, "
        f"head_dim={head_dim}, rotary_dim={rotary_dim}, fp32 cos/sin)",
        props,
        results,
        "numel",
        "q/k elements",
        "tinyops.apply_rope",
        "torch composite",
    )
    print(f"wrote {BENCH_DIR / cfg['plot_name']} and {BENCH_DIR / cfg['results_name']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    for cfg in CONFIGS:
        run_config(device, props, cfg)


if __name__ == "__main__":
    main()
