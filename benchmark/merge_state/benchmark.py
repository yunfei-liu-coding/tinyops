"""Benchmark merge_state / merge_state_in_place / merge_states.

Sweeps heads=32, head_dim=128 and seq_len in {1, 4, 16, 64, 256} for float32 /
float16 / bfloat16 against PyTorch composite baselines and writes one markdown
table and plot per operator under benchmark/merge_state/.

Run with::

    python benchmark/merge_state/benchmark.py [--device cuda:0]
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

HEADS = 32
HEAD_DIM = 128
SEQ_LENS = [1, 4, 16, 64, 256]
NUM_STATES = 4


def _torch_merge(v_a, s_a, v_b, s_b):
    dtype = v_a.dtype
    sa = s_a.float()
    sb = s_b.float()
    m = torch.maximum(sa, sb)
    ea = torch.exp2(sa - m)
    eb = torch.exp2(sb - m)
    denom = ea + eb
    v = (v_a.float() * ea.unsqueeze(-1) + v_b.float() * eb.unsqueeze(-1)) / denom.unsqueeze(-1)
    s = m + torch.log2(denom)
    return v.to(dtype), s


def _metrics(t_ms: float, bytes_moved: int, flops: int):
    return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12


def measure_merge_state(device, dtype, seq_len):
    torch.manual_seed(0)
    shape = (seq_len, HEADS, HEAD_DIM)
    v_a = torch.randn(*shape, device=device, dtype=dtype)
    v_b = torch.randn(*shape, device=device, dtype=dtype)
    s_a = torch.randn(seq_len, HEADS, device=device)
    s_b = torch.randn(seq_len, HEADS, device=device)
    torch.testing.assert_close(
        tinyops.merge_state(v_a, s_a, v_b, s_b),
        _torch_merge(v_a, s_a, v_b, s_b),
        **TOLERANCES[dtype],
    )
    numel = seq_len * HEADS * HEAD_DIM
    elem = v_a.element_size()
    bytes_moved = 3 * numel * elem + 3 * seq_len * HEADS * 4
    flops = numel * 4
    rep = max(20, min(2000, 200_000_000 // max(numel, 1)))
    t_o = bench_ms(lambda: tinyops.merge_state(v_a, s_a, v_b, s_b), 10, rep)
    t_t = bench_ms(lambda: _torch_merge(v_a, s_a, v_b, s_b), 10, rep)
    bw_o, tf_o = _metrics(t_o, bytes_moved, flops)
    bw_t, tf_t = _metrics(t_t, bytes_moved, flops)
    return dict(rows=seq_len, numel=numel, mb=bytes_moved / 1e6, t_ours=t_o, bw_ours=bw_o,
                tf_ours=tf_o, t_torch=t_t, bw_torch=bw_t, tf_torch=tf_t, speedup=t_t / t_o)


def measure_merge_state_in_place(device, dtype, seq_len):
    torch.manual_seed(1)
    shape = (seq_len, HEADS, HEAD_DIM)
    v0 = torch.randn(*shape, device=device, dtype=dtype)
    v_other = torch.randn(*shape, device=device, dtype=dtype)
    s0 = torch.randn(seq_len, HEADS, device=device)
    s_other = torch.randn(seq_len, HEADS, device=device)
    mask = torch.ones(seq_len, device=device, dtype=torch.bool)

    v_o, s_o = v0.clone(), s0.clone()
    tinyops.merge_state_in_place(v_o, s_o, v_other, s_other, mask)
    torch.testing.assert_close((v_o, s_o), _torch_merge(v0, s0, v_other, s_other), **TOLERANCES[dtype])

    v_buf, s_buf = v0.clone(), s0.clone()

    def torch_fn():
        v_m, s_m = _torch_merge(v_buf, s_buf, v_other, s_other)
        v_buf.copy_(v_m)
        s_buf.copy_(s_m)

    numel = seq_len * HEADS * HEAD_DIM
    elem = v0.element_size()
    bytes_moved = 4 * numel * elem + 4 * seq_len * HEADS * 4
    flops = numel * 4
    rep = max(20, min(2000, 200_000_000 // max(numel, 1)))
    t_o = bench_ms(
        lambda: tinyops.merge_state_in_place(v_buf, s_buf, v_other, s_other, mask), 10, rep
    )
    t_t = bench_ms(torch_fn, 10, rep)
    bw_o, tf_o = _metrics(t_o, bytes_moved, flops)
    bw_t, tf_t = _metrics(t_t, bytes_moved, flops)
    return dict(rows=seq_len, numel=numel, mb=bytes_moved / 1e6, t_ours=t_o, bw_ours=bw_o,
                tf_ours=tf_o, t_torch=t_t, bw_torch=bw_t, tf_torch=tf_t, speedup=t_t / t_o)


def measure_merge_states(device, dtype, seq_len):
    torch.manual_seed(2)
    v = torch.randn(seq_len, NUM_STATES, HEADS, HEAD_DIM, device=device, dtype=dtype)
    s = torch.randn(seq_len, NUM_STATES, HEADS, device=device)

    def torch_fn():
        v_m, s_m = _torch_merge(v[:, 0], s[:, 0], v[:, 1], s[:, 1])
        for k in range(2, NUM_STATES):
            v_m, s_m = _torch_merge(v_m, s_m, v[:, k], s[:, k])
        return v_m, s_m

    torch.testing.assert_close(tinyops.merge_states(v, s), torch_fn(), **TOLERANCES[dtype])
    numel = seq_len * HEADS * HEAD_DIM
    elem = v.element_size()
    bytes_moved = (NUM_STATES + 1) * numel * elem + (NUM_STATES + 1) * seq_len * HEADS * 4
    flops = NUM_STATES * numel * 4
    rep = max(20, min(2000, 200_000_000 // max(numel, 1)))
    t_o = bench_ms(lambda: tinyops.merge_states(v, s), 10, rep)
    t_t = bench_ms(torch_fn, 10, rep)
    bw_o, tf_o = _metrics(t_o, bytes_moved, flops)
    bw_t, tf_t = _metrics(t_t, bytes_moved, flops)
    return dict(rows=seq_len, numel=numel, mb=bytes_moved / 1e6, t_ours=t_o, bw_ours=bw_o,
                tf_ours=tf_o, t_torch=t_t, bw_torch=bw_t, tf_torch=tf_t, speedup=t_t / t_o)


SWEEPS = [
    ("merge_state", measure_merge_state, "merge_state (heads=32, head_dim=128)", 4,
     "read v_a+v_b, write v_merged (+ s f32)", "benchmark_merge_state"),
    ("merge_state_in_place", measure_merge_state_in_place,
     "merge_state_in_place (heads=32, head_dim=128)", 4,
     "read v+v_other, write v (+ s f32)", "benchmark_merge_state_in_place"),
    ("merge_states", measure_merge_states,
     f"merge_states (K={NUM_STATES}, heads=32, head_dim=128)", 4 * NUM_STATES,
     f"read {NUM_STATES} states, write merged v (+ s f32)", "benchmark_merge_states"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    peak_bw = peak_memory_bandwidth_gbs(props)
    peak_tflops = peak_fp32_tflops(props)
    for op_name, fn, title, flops_per_elem, traffic, stem in SWEEPS:
        results = {}
        for name, dtype in DTYPES:
            results[name] = []
            for seq_len in SEQ_LENS:
                r = fn(device, dtype, seq_len)
                results[name].append(r)
                print(
                    f"[{op_name} {name}] seq_len={seq_len:>4,d}  ours={r['t_ours']:.4f} ms "
                    f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms  "
                    f"speedup={r['speedup']:.2f}x"
                )
        write_results(
            BENCH_DIR / f"{stem}_results.md", title, props, peak_bw, peak_tflops,
            flops_per_elem, traffic, results, "rows", "seq_len",
        )
        plot_bandwidth(
            BENCH_DIR / f"{stem}.png", title, props, results, "numel",
            "output elements (seq_len x heads x head_dim)", f"tinyops.{op_name}",
            "torch composite",
        )


if __name__ == "__main__":
    main()
