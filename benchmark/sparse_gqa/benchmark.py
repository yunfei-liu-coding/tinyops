"""Benchmark tinyops.sparse_gqa_decode against a torch gather+attention baseline.

Qwen4 QSA sparse GQA decode / MTP verify: ``Hq=16``, ``Hkv=2``, ``D=128``,
``topk=64``, 8 requests with a 512-token context. Rows (= batch * draft width)
are swept from 8 (plain decode) to 128 (wide MTP verify).

Run with::

    python benchmark/sparse_gqa/benchmark.py [--device cuda:0]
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

ROWS = [8, 32, 128]
BATCH = 8
MAX_TOKENS = 512
SLOTS = 4096
HQ = 16
HKV = 2
DIM = 128
TOPK = 64
TOL = {
    torch.float32: dict(rtol=1e-4, atol=1e-4),
    torch.float16: dict(rtol=3e-3, atol=3e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=2e-2),
}


def _ref(q, kc, vc, r2t, row_req, indices, seq_lens, scale):
    inv = scale if scale > 0 else 1.0 / math.sqrt(q.shape[-1])
    rows, hq, dim = q.shape
    hkv = kc.shape[1]
    group = hq // hkv
    valid = (indices >= 0) & (indices < seq_lens[:, None])
    slots = r2t[row_req.long()[:, None], indices.clamp(min=0).long()]
    slots = torch.where(valid, slots, 0).long()
    k = kc[slots]  # (rows, topk, hkv, dim)
    v = vc[slots]
    k = k.repeat_interleave(group, dim=2).permute(0, 2, 1, 3)  # (rows, hq, topk, dim)
    v = v.repeat_interleave(group, dim=2).permute(0, 2, 1, 3)
    scores = torch.einsum("rhd,rhtd->rht", q.float(), k.float()) * inv
    scores = scores.masked_fill(~valid[:, None, :], -math.inf)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)
    return torch.einsum("rht,rhtd->rhd", probs, v.float()).to(q.dtype)


def measure(device, dtype, rows):
    torch.manual_seed(0)
    q = torch.randn(rows, HQ, DIM, device=device, dtype=dtype)
    kc = torch.randn(SLOTS, HKV, DIM, device=device, dtype=dtype)
    vc = torch.randn(SLOTS, HKV, DIM, device=device, dtype=dtype)
    r2t = torch.randperm(SLOTS, device=device, dtype=torch.int32)[: BATCH * MAX_TOKENS]
    r2t = r2t.reshape(BATCH, MAX_TOKENS)
    row_req = (torch.arange(rows, device=device) % BATCH).to(torch.int32)
    seq_lens = torch.full((rows,), MAX_TOKENS, device=device, dtype=torch.int32)
    indices = torch.randint(0, MAX_TOKENS, (rows, TOPK), device=device, dtype=torch.int32)

    def fn_ours():
        return tinyops.sparse_gqa_decode(q, kc, vc, r2t, row_req, indices, seq_lens, -1.0)

    def fn_ref():
        return _ref(q, kc, vc, r2t, row_req, indices, seq_lens, -1.0)

    out = fn_ours()
    ref = fn_ref()
    torch.testing.assert_close(out, ref, **TOL[dtype])

    es = q.element_size()
    bytes_moved = (
        rows * HQ * DIM * es  # q read + out write
        * 2
        + rows * TOPK * HKV * DIM * es * 2  # gathered K and V
    )
    flops = 4 * rows * HQ * TOPK * DIM
    rep = max(2, min(50, 4000 // max(rows // 8, 1)))
    t_ours = bench_ms(fn_ours, 3, rep)
    t_ref = bench_ms(fn_ref, 3, rep)

    def bw(t_ms):
        return bytes_moved / (t_ms * 1e-3) / 1e9

    def tf(t_ms):
        return flops / (t_ms * 1e-3) / 1e12

    return dict(
        n=rows,
        numel=rows * TOPK,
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
                f"[{name}] rows={rows:>3,d}  ours={r['t_ours']:.4f} ms "
                f"({r['tf_ours']:5.2f} TFLOPS)  torch={r['t_torch']:.4f} ms "
                f"({r['tf_torch']:5.2f} TFLOPS)  speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "sparse_gqa_decode (Hq=16, Hkv=2, D=128, topk=64, 8 requests x 512 tokens)",
        props,
        peak_bw,
        peak_tflops,
        4 * HQ * TOPK * DIM,
        "q read + out write + gathered K/V rows (baseline: torch gather + repeat_interleave + einsum)",
        results,
        "n",
        "rows",
        peak_by_dtype=peak_by_dtype,
        peak_labels={name: "FP32 FMA (sparse decode SIMT kernel)" for name, _ in DTYPES},
    )
    plot_tflops(
        BENCH_DIR / "benchmark.png",
        "sparse_gqa_decode (Hq=16, Hkv=2, D=128, topk=64)",
        props,
        results,
        "n",
        "rows",
        "tinyops.sparse_gqa_decode",
        "torch gather + attention baseline",
        peak_by_dtype=peak_by_dtype,
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
