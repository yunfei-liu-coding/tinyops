"""Benchmark tinyops FP4 compressed-KV quantize + dequantize round-trip.

Qwen4 KV FP4: E2M1 codes + block-16 E4M3FN scales. Sweeps rows with ``D=512``
(32 blocks per row) against a torch reference composition.

Run with::

    python benchmark/fp4_kv/benchmark.py [--device cuda:0]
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

ROWS = [64, 256, 1024]
DIM = 512
_FP4_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _ref_scale(amax):
    return (amax / 6.0).clamp(min=2.0 ** -9, max=448.0).to(torch.float8_e4m3fn).float()


def _ref_round_fp4(x):
    mag = x.abs()
    step = torch.where(mag < 2.0, 0.5, torch.where(mag < 4.0, 1.0, 2.0))
    return torch.round(mag / step) * step * torch.sign(x)


def _ref_quantize(x):
    blocks = x.float().reshape(*x.shape[:-1], -1, 16)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = _ref_scale(amax)
    q = _ref_round_fp4((blocks / scale).clamp(-6.0, 6.0))
    mag = q.abs()
    vals = _FP4_VALUES.to(x.device)
    code = (mag.unsqueeze(-1) - vals).abs().argmin(dim=-1).to(torch.uint8)
    code = code | ((q < 0).to(torch.uint8) << 3)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).reshape(
        x.shape[:-1] + (x.shape[-1] // 2,)
    )
    scale_bits = scale.squeeze(-1).to(torch.float8_e4m3fn).view(torch.uint8)
    return packed, scale_bits


def _ref_dequant(codes, scales, out_dtype):
    low = (codes & 0x0F).long()
    high = ((codes >> 4) & 0x0F).long()
    nib = torch.stack([low, high], dim=-1).reshape(*codes.shape[:-1], -1)
    vals = _FP4_VALUES.to(codes.device)
    q = torch.where((nib & 8) != 0, -vals[nib & 7], vals[nib & 7])
    s = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return (q * s).to(out_dtype)


def measure(device, dtype, rows):
    torch.manual_seed(0)
    x = (torch.randn(rows, DIM, device=device) * 3.0).to(dtype)

    def fn_ours():
        codes, scales = tinyops.quantize_compressed_kv_fp4(x)
        return tinyops.dequant_compressed_kv_fp4(codes, scales, dtype)

    def fn_ref():
        codes, scales = _ref_quantize(x)
        return _ref_dequant(codes, scales, dtype)

    out = fn_ours()
    ref = fn_ref()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    codes, scales = tinyops.quantize_compressed_kv_fp4(x)
    ref_codes, ref_scales = _ref_quantize(x)
    torch.testing.assert_close(codes, ref_codes, rtol=0, atol=0)
    torch.testing.assert_close(scales, ref_scales, rtol=0, atol=0)

    es = x.element_size()
    bytes_moved = (
        rows * DIM * es * 2  # x read + out write
        + rows * (DIM // 2)  # packed codes write/read
        + rows * (DIM // 16)  # scales write/read
    ) * 2
    flops = rows * DIM * 4
    rep = max(2, min(20, 400_000 // max(rows, 1)))
    t_ours = bench_ms(fn_ours, 3, rep)
    t_ref = bench_ms(fn_ref, 3, rep)

    def bw(t_ms):
        return bytes_moved / (t_ms * 1e-3) / 1e9

    def tf(t_ms):
        return flops / (t_ms * 1e-3) / 1e12

    return dict(
        n=rows,
        numel=rows * DIM,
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

    results = {}
    for name, dtype in DTYPES:
        results[name] = []
        for rows in ROWS:
            r = measure(device, dtype, rows)
            results[name].append(r)
            print(
                f"[{name}] rows={rows:>4,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:6.1f} GB/s)  torch={r['t_torch']:.4f} ms "
                f"({r['bw_torch']:6.1f} GB/s)  speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "quantize_compressed_kv_fp4 + dequant_compressed_kv_fp4 (E2M1, block-16 E4M3 scale, D=512)",
        props,
        peak_bw,
        peak_tflops,
        4,
        "x read + out write + packed codes + block scales for both quantize and dequantize "
        "(baseline: torch reference composition)",
        results,
        "n",
        "rows",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "FP4 compressed-KV quantize + dequantize (D=512)",
        props,
        results,
        "n",
        "rows",
        "tinyops quantize + dequantize",
        "torch reference baseline",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
