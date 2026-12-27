"""Tests for the dilation extension of tinyops.causal_conv / causal_conv_decode."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
ACTIVATIONS = ["silu", "gelu", "gelu_tanh"]
TOLERANCES = {
    torch.float32: dict(rtol=1e-5, atol=1e-5),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _act(y, activation):
    if activation == "silu":
        return F.silu(y)
    if activation == "gelu":
        return F.gelu(y)
    return F.gelu(y, approximate="tanh")


def _ref_padded(x, weight, split_sizes, activation, dilation):
    channels = x.shape[-1]
    kernel = weight.shape[-1]
    seq = x.shape[1]
    y = F.conv1d(
        x.float().transpose(1, 2),
        weight.float(),
        bias=None,
        stride=1,
        padding=(kernel - 1) * dilation,
        dilation=dilation,
        groups=channels,
    )[:, :, :seq].transpose(1, 2)
    y = _act(y, activation).to(x.dtype)
    return tuple(torch.split(y, tuple(split_sizes), dim=-1))


def _ref_ragged(x, weight, split_sizes, cu, activation, dilation):
    result = []
    for i in range(3):
        width = split_sizes[i]
        chunks = []
        for b in range(len(cu) - 1):
            start, end = int(cu[b]), int(cu[b + 1])
            if end == start:
                chunks.append(x.new_empty(0, width))
            else:
                outs = _ref_padded(
                    x[start:end].unsqueeze(0), weight, split_sizes, activation, dilation
                )
                chunks.append(outs[i].squeeze(0))
        result.append(torch.cat(chunks, dim=0))
    return tuple(result)


def _ref_decode(x, state, weight, split_sizes, activation, dilation, state_indices=None):
    batch, channels = x.shape
    kernel = weight.shape[2]
    state_len = state.shape[2]
    state_ref = state.clone()
    rows = []
    for b in range(batch):
        slot = int(state_indices[b]) if state_indices is not None else b
        st = state_ref[slot].float()
        w = weight[:, 0, :].float()
        acc = torch.zeros(channels, dtype=torch.float32, device=x.device)
        for l in range(kernel - 1):
            acc = acc + w[:, l] * st[:, l * dilation]
        acc = acc + w[:, kernel - 1] * x[b].float()
        rows.append(_act(acc, activation).to(x.dtype))
        if state_len > 0:
            state_ref[slot] = torch.cat([st[:, 1:], x[b].float().unsqueeze(-1)], dim=1).to(
                state.dtype
            )
    y = torch.stack(rows, dim=0)
    return tuple(torch.split(y, tuple(split_sizes), dim=-1)), state_ref


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "x_shape,split_sizes,kernel,dilation",
    [
        ((2, 7, 8), (2, 2, 4), 4, 3),
        ((1, 1, 12), (4, 4, 4), 4, 3),
        ((3, 17, 24), (8, 8, 8), 4, 3),
        ((2, 33, 10), (3, 3, 4), 3, 2),
        ((2, 20, 16), (4, 4, 8), 2, 4),
        ((2, 64, 128), (32, 32, 64), 4, 1),
    ],
    ids=lambda v: str(v),
)
def test_causal_conv_dilation_padded(device, dtype, x_shape, split_sizes, kernel, dilation):
    torch.manual_seed(0)
    channels = x_shape[-1]
    x = (torch.randn(x_shape, device=device) * 2.0).to(dtype)
    weight = (torch.randn(channels, 1, kernel, device=device) * 0.5).to(dtype)
    x_before, w_before = x.clone(), weight.clone()

    outs = tinyops.causal_conv(x, weight, split_sizes, "silu", dilation=dilation)

    refs = _ref_padded(x, weight, split_sizes, "silu", dilation)
    for out, ref, width in zip(outs, refs, split_sizes):
        assert out.shape == (*x_shape[:2], width)
        assert out.dtype == dtype
        assert out.device == x.device
        assert out.is_contiguous()
        torch.testing.assert_close(out, ref, **TOLERANCES[dtype])
    assert torch.equal(x, x_before)
    assert torch.equal(weight, w_before)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_causal_conv_dilation_activations(device, dtype, activation):
    torch.manual_seed(1)
    x = (torch.randn(2, 15, 8, device=device) * 2.0).to(dtype)
    weight = (torch.randn(8, 1, 4, device=device) * 0.5).to(dtype)
    split_sizes = (2, 2, 4)
    outs = tinyops.causal_conv(x, weight, split_sizes, activation, dilation=3)
    refs = _ref_padded(x, weight, split_sizes, activation, 3)
    for out, ref in zip(outs, refs):
        torch.testing.assert_close(out, ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "kernel,dilation", [(4, 3), (3, 2), (4, 1), (2, 4), (5, 3)], ids=lambda v: str(v)
)
def test_causal_conv_decode_dilation_matches_prefill(device, dtype, kernel, dilation):
    torch.manual_seed(2)
    batch, seq, channels = 2, 12, 8
    split_sizes = (2, 2, 4)
    x = (torch.randn(batch, seq, channels, device=device) * 2.0).to(dtype)
    weight = (torch.randn(channels, 1, kernel, device=device) * 0.5).to(dtype)
    state_len = (kernel - 1) * dilation
    state = torch.zeros(batch, channels, state_len, device=device, dtype=dtype)

    prefill = tinyops.causal_conv(x, weight, split_sizes, "silu", dilation=dilation)
    decoded = [torch.empty(batch, seq, w, device=device, dtype=dtype) for w in split_sizes]
    for t in range(seq):
        step = tinyops.causal_conv_decode(
            x[:, t, :].contiguous(), state, weight, split_sizes, "silu", dilation=dilation
        )
        for i in range(3):
            decoded[i][:, t, :] = step[i]
    for i in range(3):
        torch.testing.assert_close(decoded[i], prefill[i], **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "x_shape,split_sizes,kernel,dilation,cu",
    [
        ((7, 8), (2, 2, 4), 4, 3, [0, 0, 3, 7]),
        ((17, 24), (8, 8, 8), 3, 2, [0, 5, 5, 17]),
    ],
    ids=lambda v: str(v),
)
def test_causal_conv_dilation_ragged(device, dtype, x_shape, split_sizes, kernel, dilation, cu):
    torch.manual_seed(3)
    x = (torch.randn(x_shape, device=device) * 2.0).to(dtype)
    weight = (torch.randn(x_shape[-1], 1, kernel, device=device) * 0.5).to(dtype)
    cu_t = torch.tensor(cu, dtype=torch.int32, device=device)

    outs = tinyops.causal_conv(
        x, weight, split_sizes, "silu", dilation=dilation, cu_seqlens=cu_t
    )

    refs = _ref_ragged(x, weight, split_sizes, cu, "silu", dilation)
    for out, ref in zip(outs, refs):
        assert out.shape == (x_shape[0], ref.shape[-1])
        torch.testing.assert_close(out, ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("kernel,dilation", [(4, 3), (3, 2), (4, 1)], ids=lambda v: str(v))
def test_causal_conv_decode_dilation_state_indices(device, dtype, kernel, dilation):
    torch.manual_seed(4)
    batch, channels = 3, 8
    split_sizes = (2, 2, 4)
    state_len = (kernel - 1) * dilation
    x = (torch.randn(batch, channels, device=device) * 2.0).to(dtype)
    weight = (torch.randn(channels, 1, kernel, device=device) * 0.5).to(dtype)
    state = (torch.randn(5, channels, state_len, device=device) * 0.5).to(dtype)
    state_indices = torch.tensor([3, 0, 1], dtype=torch.int32, device=device)
    state_before = state.clone()

    outs = tinyops.causal_conv_decode(
        x, state, weight, split_sizes, "silu", dilation=dilation, state_indices=state_indices
    )

    refs, ref_state = _ref_decode(x, state_before, weight, split_sizes, "silu", dilation, state_indices)
    for out, ref in zip(outs, refs):
        torch.testing.assert_close(out, ref, **TOLERANCES[dtype])
    assert torch.equal(state, ref_state)


def test_causal_conv_dilation_validation():
    x = torch.randn(2, 6, 8)
    weight = torch.randn(8, 1, 4)
    split_sizes = (2, 2, 4)
    with pytest.raises(RuntimeError, match="dilation must be > 0"):
        tinyops.causal_conv(x, weight, split_sizes, "silu", dilation=0)
    with pytest.raises(RuntimeError, match="dilation must be > 0"):
        tinyops.causal_conv(x, weight, split_sizes, "silu", dilation=-2)
    xd = torch.randn(2, 8)
    state = torch.zeros(2, 8, 3)  # kernel - 1, not (kernel - 1) * dilation
    with pytest.raises(RuntimeError, match="dilation must be > 0"):
        tinyops.causal_conv_decode(xd, state, weight, split_sizes, "silu", dilation=0)
    with pytest.raises(RuntimeError, match=r"does not match \(kernel - 1\) \* dilation"):
        tinyops.causal_conv_decode(xd, state, weight, split_sizes, "silu", dilation=3)
    state9 = torch.zeros(2, 8, 9)
    outs = tinyops.causal_conv_decode(xd, state9, weight, split_sizes, "silu", dilation=3)
    assert len(outs) == 3 and outs[0].shape == (2, 2)


@requires_cuda
@pytest.mark.parametrize("op", ["padded", "decode"])
def test_causal_conv_dilation_cuda_graph(op):
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.manual_seed(5)
    channels, kernel, dilation = 16, 4, 3
    split_sizes = (4, 4, 8)
    weight = torch.randn(channels, 1, kernel, device=device, dtype=dtype)
    if op == "padded":
        x = torch.randn(2, 10, channels, device=device, dtype=dtype)

        def call():
            return tinyops.causal_conv(x, weight, split_sizes, "silu", dilation=dilation)
    else:
        x = torch.randn(2, channels, device=device, dtype=dtype)
        state = torch.randn(2, channels, 9, device=device, dtype=dtype)

        def call():
            return tinyops.causal_conv_decode(
                x, state, weight, split_sizes, "silu", dilation=dilation
            )

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            call()
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = call()
    torch.cuda.synchronize()
    if op == "padded":
        graph.replay()
        torch.cuda.synchronize()
        ref = _ref_padded(x, weight, split_sizes, "silu", dilation)
        for o, r in zip(out, ref):
            torch.testing.assert_close(o, r, **TOLERANCES[dtype])
    else:
        state_snapshot = state.clone()
        graph.replay()
        torch.cuda.synchronize()
        ref, ref_state = _ref_decode(x, state_snapshot, weight, split_sizes, "silu", dilation)
        for o, r in zip(out, ref):
            torch.testing.assert_close(o, r, **TOLERANCES[dtype])
        assert torch.equal(state, ref_state)


@requires_cuda
def test_causal_conv_dilation_non_default_stream():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.manual_seed(6)
    x = torch.randn(2, 9, 16, device=device, dtype=dtype)
    weight = torch.randn(16, 1, 4, device=device, dtype=dtype)
    split_sizes = (4, 4, 8)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        out = tinyops.causal_conv(x, weight, split_sizes, "silu", dilation=3, stream=stream)
        xd = torch.randn(2, 16, device=device, dtype=dtype)
        state = torch.randn(2, 16, 9, device=device, dtype=dtype)
        state_ref = state.clone()
        dec = tinyops.causal_conv_decode(
            xd, state, weight, split_sizes, "silu", dilation=3, stream=stream
        )
    stream.synchronize()
    refs = _ref_padded(x, weight, split_sizes, "silu", 3)
    for o, r in zip(out, refs):
        torch.testing.assert_close(o, r, **TOLERANCES[dtype])
    ref_dec, ref_state = _ref_decode(xd, state_ref, weight, split_sizes, "silu", 3)
    for o, r in zip(dec, ref_dec):
        torch.testing.assert_close(o, r, **TOLERANCES[dtype])
    assert torch.equal(state, ref_state)
