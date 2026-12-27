"""Benchmark tinyops.qsa_mqa_logits against a torch einsum baseline.

Qwen4 QSA indexer MQA scoring: 4 index heads, ``head_dim=128``, 1 KV head.
Each row scores a 512-key window inside an 8192-key packed buffer (the rest of
the row is ``-inf``). Rows are swept from 1 (single request) to 16.

Run with::

    python benchmark/qsa_mqa/benchmark.py [--device cuda:0]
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
    plot_tflops,
    write_results,
)

ROWS = [1, 4, 16]
KEYS = 8192
WINDOW = 512
HEADS = 4
DIM = 128
TOL = {
    torch.float32: dict(rtol=1e-4, atol=1e-4),
    torch.float16: dict(rtol=1e-4, atol=1e-4),
    torch.bfloat16: dict(rtol=1e-4, atol=1e-4),
}


def _ref(q, k, starts, ends, scale):
    inv = scale if scale > 0 else 1.0 / math.sqrt(q.shape[-1])
    rows, keys = q.shape[0], k.shape[0]
    out = torch.full((rows, keys), -math.inf, device=q.device, dtype=torch.float32)
    for r in range(rows):
        s, e = int(starts[r]), int(ends[r])
        dots = q[r].float() @ k[s:e, 0].float().T  # (heads, len)
        out[r, s:e] = torch.relu(dots).sum(dim=0) * inv
    return out


def measure(device, dtype, rows):
    torch.manual_seed(0)
    q = torch.randn(rows, HEADS, DIM, device=device, dtype=dtype)
    k = torch.randn(KEYS, 1, DIM, device=device, dtype=dtype)
    starts = torch.arange(rows, device=device, dtype=torch.int32) * WINDOW
    ends = starts + WINDOW

    def fn_ours():
        return tinyops.qsa_mqa_logits(q, k, starts, ends, -1.0)

    def fn_ref():
        return _ref(q, k, starts, ends, -1.0)

    out = fn_ours()
    ref = fn_ref()
    torch.testing.assert_close(out, ref, **TOL[dtype], equal_nan=True)

    es = q.element_size()
    bytes_moved = (
        rows * HEADS * DIM * es  # q read
        + rows * WINDOW * DIM * es  # active k window
        + rows * KEYS * 4  # fp32 logits write
    )
    flops = 2 * rows * WINDOW * HEADS * DIM
    rep = max(2, min(30, 20_000 // max(rows, 1)))
    t_ours = bench_ms(fn_ours, 3, rep)
    t_ref = bench_ms(fn_ref, 3, rep)

    def bw(t_ms):
        return bytes_moved / (t_ms * 1e-3) / 1e9

    def tf(t_ms):
        return flops / (t_ms * 1e-3) / 1e12

    return dict(
        n=rows,
        numel=rows * WINDOW,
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
    peak_by_dtype = {name: peak_tflops for name, _ in DTYPES}

    results = {}
    for name, dtype in DTYPES:
        results[name] = []
        for rows in ROWS:
            r = measure(device, dtype, rows)
            results[name].append(r)
            print(
                f"[{name}] rows={rows:>2,d}  ours={r['t_ours']:.4f} ms "
                f"({r['tf_ours']:5.2f} TFLOPS)  torch={r['t_torch']:.4f} ms "
                f"({r['tf_torch']:5.2f} TFLOPS)  speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "qsa_mqa_logits (heads=4, D=128, keys=8192, window=512)",
        props,
        peak_bw,
        peak_tflops,
        2 * WINDOW * HEADS * DIM,
        "q read + active k window + fp32 logits write (baseline: per-row torch matmul/relu/sum)",
        results,
        "n",
        "rows",
        peak_by_dtype=peak_by_dtype,
        peak_labels={name: "FP32 FMA (softmax-free SIMT kernel)" for name, _ in DTYPES},
    )
    plot_tflops(
        BENCH_DIR / "benchmark.png",
        "qsa_mqa_logits (heads=4, D=128, window=512)",
        props,
        results,
        "n",
        "rows",
        "tinyops.qsa_mqa_logits",
        "torch baseline",
        peak_by_dtype=peak_by_dtype,
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
