"""Benchmark tinyops.short_conv_state / short_conv_varlen / short_conv_verify on CUDA.

Shape follows Qwen4 PLE short conv: ``channels = hidden * hc = 2560 * 4 = 10240``,
``kernel = 4``, ``dilation = 3`` (``state_len = 9``), SiLU activation.

Run with::

    python benchmark/short_conv/benchmark.py [--device cuda:0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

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
    peak_memory_bandwidth_gbs,
    results_table,
)
import matplotlib.pyplot as plt  # noqa: E402

CHANNELS = 10240
KERNEL = 4
DILATION = 3
STATE_LEN = (KERNEL - 1) * DILATION
FLOPS_PER_ELEMENT = 2 * KERNEL + 4
STATE_BATCHES = [1, 4, 16, 64, 256]
VARLEN_TOKENS = [1, 16, 64, 256, 1024, 4096]
VERIFY_TOKENS = [4, 16, 64, 256, 1024, 4096]
VERIFY_WIDTH = 4


def _state_f32(t, x_dtype):
    return t.float().to(x_dtype).float()


def _make_varlen(lengths, device):
    requests = len(lengths)
    cu = torch.tensor(
        [0] + list(torch.tensor(lengths, dtype=torch.long).cumsum(0).tolist()),
        dtype=torch.int64,
        device=device,
    )
    req_parts = [torch.full((l,), r, dtype=torch.long, device=device) for r, l in enumerate(lengths)]
    off_parts = [torch.arange(l, dtype=torch.long, device=device) for l in lengths]
    req = torch.cat(req_parts)
    off = torch.cat(off_parts)
    return cu, req, off


def _split_lengths(tokens, requests):
    base, rem = divmod(tokens, requests)
    return [base + (1 if r < rem else 0) for r in range(requests)]


# --------------------------------------------------------------------------- #
# torch baselines (vectorized per request, fp32 accumulation)
# --------------------------------------------------------------------------- #
def torch_short_conv_state(state, state_indices, x):
    batch, channels = x.shape
    state_len = state.shape[2]
    slot = state_indices.long()
    old = state[slot]
    conv_input = torch.cat([old, x.unsqueeze(-1)], dim=-1)
    upd = slot != 0
    if upd.any():
        state[slot[upd]] = conv_input[upd, :, 1:]
    return conv_input


def torch_short_conv_varlen(x, weight, state, state_indices, cu, req, off):
    tokens, channels = x.shape
    requests = state_indices.shape[0]
    out = torch.empty_like(x)
    state_ref = state.clone()
    for r in range(requests):
        start = int(cu[r])
        length = int(cu[r + 1]) - start
        if length <= 0:
            continue
        slot = int(state_indices[r])
        seq = torch.cat(
            [
                _state_f32(state[slot], x.dtype).to(x.dtype),
                x[start:start + length].transpose(0, 1),
            ],
            dim=1,
        )
        y = F.conv1d(
            seq.unsqueeze(0).float(),
            weight.float(),
            bias=None,
            stride=1,
            padding=STATE_LEN,
            dilation=DILATION,
            groups=channels,
        )[0, :, STATE_LEN:STATE_LEN + length]
        out[start:start + length] = F.silu(y.to(x.dtype).float()).to(x.dtype).transpose(0, 1)
        if slot != 0:
            state_ref[slot] = seq[:, length:length + STATE_LEN].to(state.dtype)
    return out, state_ref


def torch_short_conv_verify(x, residual, weight, state, state_indices, valid, width):
    tokens, channels = x.shape
    requests = state_indices.shape[0]
    slot = state_indices.long()
    hist = _state_f32(state[slot], x.dtype).to(x.dtype)
    xr = x.reshape(requests, width, channels).transpose(1, 2)
    seq = torch.cat([hist, xr], dim=-1)
    y = F.conv1d(
        seq.float(),
        weight.float(),
        bias=None,
        stride=1,
        padding=STATE_LEN,
        dilation=DILATION,
        groups=channels,
    )[:, :, STATE_LEN:STATE_LEN + width].transpose(1, 2).reshape(tokens, channels)
    act = F.silu(y.to(x.dtype).float()).to(x.dtype)
    out = (act.float() + residual.float()).to(x.dtype)
    return torch.where(valid.unsqueeze(-1), out, torch.zeros_like(out))


# --------------------------------------------------------------------------- #
# measurements
# --------------------------------------------------------------------------- #
def measure_state(device: torch.device, dtype: torch.dtype, batch: int) -> dict:
    torch.manual_seed(0)
    num_slots = batch + 2
    state = torch.randn(num_slots, CHANNELS, STATE_LEN, dtype=torch.float32, device=device).to(
        dtype
    )
    state[0].zero_()
    state_indices = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    if batch >= 2:
        state_indices[-1] = 0
    x = torch.randn(batch, CHANNELS, dtype=torch.float32, device=device).to(dtype)

    ref_state = state.clone()
    ref_input = torch_short_conv_state(ref_state, state_indices, x)
    state_before = state.clone()
    out_input = tinyops.short_conv_state(state, state_indices, x)
    assert torch.equal(out_input, ref_input)
    assert torch.equal(state, ref_state)

    def call_ours():
        return tinyops.short_conv_state(state, state_indices, x)

    def call_torch():
        return torch_short_conv_state(ref_state, state_indices, x)

    elem = x.element_size()
    numel = batch * CHANNELS
    bytes_moved = numel * (3 * STATE_LEN + 2) * elem
    flops = numel * FLOPS_PER_ELEMENT
    rep = max(20, min(1000, 20_000_000 // numel))
    t_ours = bench_ms(call_ours, 10, rep)
    t_torch = bench_ms(call_torch, 10, rep)

    def metrics(t_ms: float):
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tf_ours = metrics(t_ours)
    bw_torch, tf_torch = metrics(t_torch)
    return dict(
        n=batch,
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


def measure_varlen(device: torch.device, dtype: torch.dtype, tokens: int) -> dict:
    torch.manual_seed(1)
    requests = 1 if tokens <= 4 else 4
    lengths = _split_lengths(tokens, requests)
    cu, req, off = _make_varlen(lengths, device)
    num_slots = requests + 2
    state = torch.randn(num_slots, CHANNELS, STATE_LEN, dtype=torch.float32, device=device).to(
        dtype
    )
    state[0].zero_()
    state_indices = torch.arange(1, requests + 1, dtype=torch.int64, device=device)
    if requests >= 2:
        state_indices[-1] = 0
    x = torch.randn(tokens, CHANNELS, dtype=torch.float32, device=device).to(dtype)
    weight = (torch.randn(CHANNELS, 1, KERNEL, dtype=torch.float32, device=device) * 0.5).to(dtype)

    state_before = state.clone()
    ref_out, ref_state = torch_short_conv_varlen(
        x, weight, state_before.clone(), state_indices, cu, req, off
    )
    out = tinyops.short_conv_varlen(
        x, weight, state, state_indices, cu, req, off, DILATION, activation="silu"
    )
    torch.testing.assert_close(out, ref_out, **TOLERANCES[dtype])
    torch.testing.assert_close(state, ref_state, **TOLERANCES[dtype])

    state_torch = state_before.clone()

    def call_ours():
        return tinyops.short_conv_varlen(
            x, weight, state, state_indices, cu, req, off, DILATION, activation="silu"
        )

    def call_torch():
        return torch_short_conv_varlen(x, weight, state_torch, state_indices, cu, req, off)

    elem = x.element_size()
    numel = tokens * CHANNELS
    bytes_moved = (2 * numel + 2 * requests * CHANNELS * STATE_LEN) * elem
    flops = numel * FLOPS_PER_ELEMENT
    rep = max(10, min(500, 20_000_000 // numel))
    t_ours = bench_ms(call_ours, 10, rep)
    t_torch = bench_ms(call_torch, 10, rep)

    def metrics(t_ms: float):
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tf_ours = metrics(t_ours)
    bw_torch, tf_torch = metrics(t_torch)
    return dict(
        n=tokens,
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


def measure_verify(device: torch.device, dtype: torch.dtype, tokens: int) -> dict:
    torch.manual_seed(2)
    width = VERIFY_WIDTH
    requests = tokens // width
    num_slots = requests + 2
    state = torch.randn(num_slots, CHANNELS, STATE_LEN, dtype=torch.float32, device=device).to(
        dtype
    )
    state[0].zero_()
    state_indices = torch.arange(1, requests + 1, dtype=torch.int64, device=device)
    if requests >= 2:
        state_indices[-1] = 0
    x = torch.randn(tokens, CHANNELS, dtype=torch.float32, device=device).to(dtype)
    residual = torch.randn(tokens, CHANNELS, dtype=torch.float32, device=device).to(dtype)
    weight = (torch.randn(CHANNELS, 1, KERNEL, dtype=torch.float32, device=device) * 0.5).to(dtype)
    valid = torch.ones(tokens, dtype=torch.bool, device=device)
    valid[::3] = False

    ref_out = torch_short_conv_verify(x, residual, weight, state, state_indices, valid, width)
    out = tinyops.short_conv_verify(
        x, residual, weight, state, state_indices, valid, width, DILATION, activation="silu"
    )
    torch.testing.assert_close(out, ref_out, **TOLERANCES[dtype])

    elem = x.element_size()
    numel = tokens * CHANNELS
    bytes_moved = (3 * numel + requests * CHANNELS * STATE_LEN) * elem
    flops = numel * FLOPS_PER_ELEMENT
    rep = max(10, min(500, 20_000_000 // numel))
    t_ours = bench_ms(
        lambda: tinyops.short_conv_verify(
            x, residual, weight, state, state_indices, valid, width, DILATION, activation="silu"
        ),
        10,
        rep,
    )
    t_torch = bench_ms(
        lambda: torch_short_conv_verify(x, residual, weight, state, state_indices, valid, width),
        10,
        rep,
    )

    def metrics(t_ms: float):
        return bytes_moved / (t_ms * 1e-3) / 1e9, flops / (t_ms * 1e-3) / 1e12

    bw_ours, tf_ours = metrics(t_ours)
    bw_torch, tf_torch = metrics(t_torch)
    return dict(
        n=tokens,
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

    ops = [
        (
            "state",
            "short_conv_state",
            "batch",
            STATE_BATCHES,
            measure_state,
            "read state rows + x, write conv_input + advanced state: (3*L + 2) * batch * C * elem",
        ),
        (
            "varlen",
            "short_conv_varlen",
            "tokens",
            VARLEN_TOKENS,
            measure_varlen,
            "read x + state history, write out + updated state: (2*T*C + 2*R*C*L) * elem",
        ),
        (
            "verify",
            "short_conv_verify",
            "tokens",
            VERIFY_TOKENS,
            measure_verify,
            "read x + residual + state history, write out: (3*T*C + B*C*L) * elem",
        ),
    ]
    results: dict[str, dict[str, list[dict]]] = {op: {} for op, *_ in ops}
    for op, name, x_key, sweep, fn, _ in ops:
        for dtype_name, dtype in DTYPES:
            rows = []
            for n in sweep:
                r = fn(device, dtype, n)
                rows.append(r)
                print(
                    f"[{name} {dtype_name}] {x_key}={n:>5,d}  ours={r['t_ours']:.4f} ms "
                    f"({r['bw_ours']:7.1f} GB/s)  torch={r['t_torch']:.4f} ms "
                    f"({r['bw_torch']:7.1f} GB/s)  speedup={r['speedup']:.2f}x"
                )
            results[op][dtype_name] = rows

    lines = [
        f"# short_conv Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Theoretical peak bandwidth: {peak_bw:.1f} GB/s",
        f"- Shape: `channels={CHANNELS}`, `kernel={KERNEL}`, `dilation={DILATION}` "
        f"(`state_len={STATE_LEN}`), activation `silu`",
        f"- Effective FLOPs per element: {FLOPS_PER_ELEMENT} (2*K conv + 4 SiLU)",
        "- Baselines: torch vectorized `F.conv1d` (depthwise, fp32 accumulate) per request",
    ]
    for op, name, x_key, _, _, bytes_desc in ops:
        lines += ["", f"## {name}", "", f"- Bytes moved: {bytes_desc}"]
        for dtype_name, _ in DTYPES:
            lines += ["", f"### {dtype_name}", ""]
            lines += results_table(results[op][dtype_name], "n", x_key)
    (BENCH_DIR / "benchmark_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(
        len(ops), len(DTYPES), figsize=(4.8 * len(DTYPES), 4.2 * len(ops)), squeeze=False
    )
    for row, (op, name, x_key, _, _, _) in enumerate(ops):
        for col, (dtype_name, _) in enumerate(DTYPES):
            rows = results[op][dtype_name]
            xs = [r["n"] for r in rows]
            ax = axes[row][col]
            ax.plot(xs, [r["bw_ours"] for r in rows], "o-", label=f"tinyops.{name}")
            ax.plot(xs, [r["bw_torch"] for r in rows], "s--", label="torch conv1d baseline")
            ax.axhline(peak_bw, color="gray", linestyle=":", label=f"HBM peak ({peak_bw:.0f} GB/s)")
            ax.set_xscale("log", base=2)
            ax.set_xlabel(x_key)
            ax.set_ylabel("achieved bandwidth (GB/s)")
            ax.set_title(f"{name} {dtype_name}")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(loc="lower right")
    fig.suptitle(
        f"short_conv on {props.name} (C={CHANNELS}, K={KERNEL}, dilation={DILATION})"
    )
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "benchmark.png", dpi=150)
    plt.close(fig)
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
