"""Benchmark tinyops.pack_rows against a torch eager reference.

Run with::

    python benchmark/pack_rows/benchmark.py [--device cuda:0]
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

HIDDEN = 4096
SEQLENS = [512, 2048, 8192]
BATCH = 1


def _torch_ref(x, mask):
    idx = mask.flatten().nonzero(as_tuple=False).squeeze(1)
    packed = x.reshape(-1, x.shape[-1]).index_select(0, idx)
    counts = mask.sum(dim=1, dtype=torch.int32)
    cu = torch.zeros(mask.shape[0] + 1, dtype=torch.int32, device=mask.device)
    cu[1:] = torch.cumsum(counts, dim=0)
    return packed, idx, cu


def measure(device: torch.device, dtype: torch.dtype, seq: int) -> dict:
    torch.manual_seed(0)
    x = torch.randn(BATCH, seq, HIDDEN, device=device, dtype=torch.float32).to(dtype)
    mask = torch.ones(BATCH, seq, dtype=torch.bool, device=device)
    mask[:, ::4] = False  # 75% valid tokens
    packed, index, cu = tinyops.pack_rows(x, mask)
    ref_packed, ref_index, ref_cu = _torch_ref(x, mask)
    torch.testing.assert_close(packed, ref_packed, rtol=0, atol=0)
    assert torch.equal(index, ref_index) and torch.equal(cu, ref_cu)
    kept = int(mask.sum().item())
    elem = x.element_size()
    bytes_moved = 2 * kept * HIDDEN * elem  # read kept rows + write packed rows
    rep = max(10, min(200, 400_000 // seq))
    t_ours = bench_ms(lambda: tinyops.pack_rows(x, mask), 5, rep)
    t_torch = bench_ms(lambda: _torch_ref(x, mask), 5, rep)

    def bw(t_ms: float) -> float:
        return bytes_moved / (t_ms * 1e-3) / 1e9

    return dict(
        n=seq,
        numel=kept * HIDDEN,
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
        for seq in SEQLENS:
            r = measure(device, dtype, seq)
            results[name].append(r)
            print(
                f"[{name}] seq={seq:>5,d}  ours={r['t_ours']:.4f} ms "
                f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms  "
                f"speedup={r['speedup']:.2f}x"
            )

    write_results(
        BENCH_DIR / "benchmark_results.md",
        "pack_rows",
        props,
        peak_bw,
        peak_tflops,
        0,
        "read kept rows + write packed rows: 2 * kept * hidden * elem_size (75% valid)",
        results,
        "n",
        "seq_len",
    )
    plot_bandwidth(
        BENCH_DIR / "benchmark.png",
        "pack_rows (B=1, hidden=4096, 75% valid)",
        props,
        results,
        "n",
        "seq_len",
        "tinyops.pack_rows",
        "torch nonzero+index_select",
    )
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
