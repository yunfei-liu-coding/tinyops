"""Tests for ragged causal_conv and incremental causal_conv_decode."""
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


def _make_weight(channels, kernel, dtype, device, seed=0):
    torch.manual_seed(seed)
    return (torch.randn(channels, 1, kernel, dtype=torch.float32, device=device) * 0.5).to(dtype)


def _reference(x, weight, split_sizes, activation="silu"):
    """Padded reference: x (B, S, C) -> tuple of 3 (B, S, s_i) tensors."""
    channels = x.shape[-1]
    kernel = weight.shape[-1]
    seq = x.shape[1]
    y = F.conv1d(
        x.float().transpose(1, 2),
        weight.float(),
        bias=None,
        stride=1,
        padding=kernel - 1,
        groups=channels,
    )[:, :, :seq].transpose(1, 2)
    if activation == "silu":
        y = F.silu(y)
    elif activation == "gelu":
        y = F.gelu(y)
    else:
        y = F.gelu(y, approximate="tanh")
    y = y.to(x.dtype)
    return tuple(torch.split(y, tuple(split_sizes), dim=-1))


def _reference_ragged(x, weight, cu_seqlens, split_sizes, activation="silu"):
    """Ragged reference: x (T, C) + cu_seqlens -> tuple of 3 (T, s_i) tensors."""
    cu = cu_seqlens.tolist()
    pieces = [[], [], []]
    for b in range(len(cu) - 1):
        start, end = cu[b], cu[b + 1]
        if end == start:
            continue
        seg_refs = _reference(x[start:end].unsqueeze(0), weight, split_sizes, activation)
        for i in range(3):
            pieces[i].append(seg_refs[i][0])
    out = []
    for i in range(3):
        if pieces[i]:
            out.append(torch.cat(pieces[i], dim=0))
        else:
            out.append(x.new_empty((0, split_sizes[i])))
    return tuple(out)


def _assert_outs(outs, refs, dtype, tol=TOLERANCES):
    assert isinstance(outs, tuple) and len(outs) == 3
    for out, ref in zip(outs, refs):
        assert out.shape == ref.shape
        assert out.dtype == ref.dtype
        assert out.device == ref.device
        assert out.is_contiguous()
        torch.testing.assert_close(out, ref, **tol[dtype])


# --------------------------------------------------------------------------- #
# Ragged causal_conv
# --------------------------------------------------------------------------- #
RAGGED_CASES = [
    # (lengths, split_sizes, kernel)
    ([3, 5], (2, 2, 4), 4),
    ([1, 0, 4, 1], (2, 2, 4), 4),
    ([0, 0], (2, 2, 4), 4),
    ([7, 2, 6], (8, 8, 8), 3),
    ([1, 1, 1, 1], (3, 3, 4), 2),
    ([5], (6, 6, 4), 1),
    ([9, 4], (6, 6, 4), 7),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("lengths,split_sizes,kernel", RAGGED_CASES, ids=str)
def test_causal_conv_ragged(device, dtype, activation, lengths, split_sizes, kernel):
    torch.manual_seed(0)
    total = sum(lengths)
    channels = sum(split_sizes)
    x = (torch.randn(total, channels, dtype=torch.float32, device=device) * 2.0).to(dtype)
    weight = _make_weight(channels, kernel, dtype, device, seed=1)
    cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int32,
                      device=device)

    outs = tinyops.causal_conv(x, weight, split_sizes, activation, cu_seqlens=cu)

    refs = _reference_ragged(x, weight, cu, split_sizes, activation)
    _assert_outs(outs, refs, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_causal_conv_ragged_int64_cu_seqlens(device, dtype):
    torch.manual_seed(2)
    lengths = [4, 3, 5]
    total = sum(lengths)
    x = torch.randn(total, 16, dtype=torch.float32, device=device).to(dtype)
    weight = _make_weight(16, 4, dtype, device, seed=2)
    cu = torch.tensor([0, 4, 7, 12], dtype=torch.int64, device=device)
    outs = tinyops.causal_conv(x, weight, (6, 6, 4), "silu", cu_seqlens=cu)
    refs = _reference_ragged(x, weight, cu, (6, 6, 4), "silu")
    _assert_outs(outs, refs, dtype)


def test_causal_conv_ragged_single_sequence_matches_padded():
    torch.manual_seed(3)
    x = torch.randn(1, 6, 12, dtype=torch.float32)
    weight = _make_weight(12, 4, torch.float32, "cpu", seed=3)
    padded = tinyops.causal_conv(x, weight, (4, 4, 4), "silu")
    cu = torch.tensor([0, 6], dtype=torch.int32)
    ragged = tinyops.causal_conv(x[0], weight, (4, 4, 4), "silu", cu_seqlens=cu)
    for a, b in zip(padded, ragged):
        torch.testing.assert_close(a[0], b, rtol=0, atol=0)


def test_causal_conv_ragged_resets_history_at_boundaries():
    torch.manual_seed(4)
    # Two segments [0..4) and [4..8); changing tokens in segment 0 must not
    # affect segment 1 and vice versa.
    x = torch.randn(8, 8, dtype=torch.float32)
    weight = _make_weight(8, 4, torch.float32, "cpu", seed=4)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    base = tinyops.causal_conv(x, weight, (2, 2, 4), "silu", cu_seqlens=cu)

    x2 = x.clone()
    x2[:4] = torch.randn_like(x2[:4]) * 5.0
    changed0 = tinyops.causal_conv(x2, weight, (2, 2, 4), "silu", cu_seqlens=cu)
    for a, b in zip(base, changed0):
        torch.testing.assert_close(b[4:], a[4:], rtol=0, atol=0)

    x3 = x.clone()
    x3[4:] = torch.randn_like(x3[4:]) * 5.0
    changed1 = tinyops.causal_conv(x3, weight, (2, 2, 4), "silu", cu_seqlens=cu)
    for a, b in zip(base, changed1):
        torch.testing.assert_close(b[:4], a[:4], rtol=0, atol=0)


def test_causal_conv_ragged_torch_ops_namespace():
    torch.manual_seed(5)
    x = torch.randn(7, 8, dtype=torch.float32)
    weight = _make_weight(8, 4, torch.float32, "cpu", seed=5)
    cu = torch.tensor([0, 3, 7], dtype=torch.int32)
    outs = torch.ops.tinyops.causal_conv(x, weight, [2, 2, 4], "silu", cu)
    refs = _reference_ragged(x, weight, cu, (2, 2, 4), "silu")
    _assert_outs(tuple(outs), refs, torch.float32)


def test_causal_conv_ragged_validation():
    x = torch.randn(6, 8, dtype=torch.float32)
    weight = _make_weight(8, 4, torch.float32, "cpu")
    cu = torch.tensor([0, 3, 6], dtype=torch.int32)

    with pytest.raises(RuntimeError, match="x must be 2-D"):
        tinyops.causal_conv(torch.randn(1, 6, 8), weight, (2, 2, 4), "silu", cu_seqlens=cu)
    with pytest.raises(RuntimeError, match="cu_seqlens must be int32 or int64"):
        tinyops.causal_conv(x, weight, (2, 2, 4), "silu", cu_seqlens=cu.float())
    with pytest.raises(RuntimeError, match="cu_seqlens must be 1-D"):
        tinyops.causal_conv(x, weight, (2, 2, 4), "silu", cu_seqlens=cu.view(3, 1))
    with pytest.raises(RuntimeError, match="cu_seqlens must be 1-D"):
        tinyops.causal_conv(x, weight, (2, 2, 4), "silu", cu_seqlens=torch.tensor([0]))
    with pytest.raises(RuntimeError, match="cu_seqlens must be contiguous"):
        tinyops.causal_conv(
            x, weight, (2, 2, 4), "silu", cu_seqlens=torch.tensor([0, 2, 4, 6])[::2]
        )
    with pytest.raises(RuntimeError, match="cu_seqlens\\[0\\] must be 0"):
        tinyops.causal_conv(x, weight, (2, 2, 4), "silu",
                            cu_seqlens=torch.tensor([1, 3, 6], dtype=torch.int32))
    with pytest.raises(RuntimeError, match="non-decreasing"):
        tinyops.causal_conv(x, weight, (2, 2, 4), "silu",
                            cu_seqlens=torch.tensor([0, 4, 2, 6], dtype=torch.int32))
    with pytest.raises(RuntimeError, match="cu_seqlens\\[-1\\] must equal total tokens"):
        tinyops.causal_conv(x, weight, (2, 2, 4), "silu",
                            cu_seqlens=torch.tensor([0, 3, 5], dtype=torch.int32))
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="cu_seqlens must be on the same device"):
            tinyops.causal_conv(x, weight, (2, 2, 4), "silu",
                                cu_seqlens=cu.to("cuda:0"))


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_causal_conv_ragged_cuda_graph_and_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(6)
    channels, kernel = 32, 4
    total = 40
    static_x = torch.randn(total, channels, dtype=torch.float32, device=device).to(dtype)
    static_w = _make_weight(channels, kernel, dtype, device, seed=6)
    static_cu = torch.tensor([0, 10, 25, 40], dtype=torch.int32, device=device)

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.causal_conv(static_x, static_w, (8, 8, 16), "silu", cu_seqlens=static_cu)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_outs = tinyops.causal_conv(static_x, static_w, (8, 8, 16), "silu",
                                          cu_seqlens=static_cu)

    new_cu = torch.tensor([0, 5, 5, 40], dtype=torch.int32, device=device)
    static_x.copy_(torch.randn_like(static_x) * 1.5)
    static_cu.copy_(new_cu)
    graph.replay()
    refs = _reference_ragged(static_x, static_w, new_cu, (8, 8, 16), "silu")
    _assert_outs(tuple(static_outs), refs, dtype)

    # Non-default stream.
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        outs = tinyops.causal_conv(static_x, static_w, (8, 8, 16), "silu", cu_seqlens=new_cu)
    stream.synchronize()
    _assert_outs(outs, refs, dtype)


# --------------------------------------------------------------------------- #
# Decode: causal_conv_decode
# --------------------------------------------------------------------------- #
def _make_decode_inputs(batch, seq, channels, kernel, dtype, device, seed=0):
    torch.manual_seed(seed)
    x = (torch.randn(batch, seq, channels, dtype=torch.float32, device=device) * 2.0).to(dtype)
    weight = _make_weight(channels, kernel, dtype, device, seed=seed + 1)
    return x, weight


def _expected_state(x, kernel):
    """Expected decode state after consuming all tokens of x (B, S, C)."""
    batch, seq, channels = x.shape
    state_len = kernel - 1
    state = torch.zeros(batch, channels, state_len, dtype=x.dtype, device=x.device)
    for j in range(state_len):
        src_t = seq - state_len + j
        if src_t >= 0:
            state[:, :, j] = x[:, src_t, :]
    return state


def _simulate_decode(x, weight, split_sizes, activation, slots_per_step, num_slots):
    """fp32 simulation of causal_conv_decode for arbitrary state slots."""
    batch, seq, channels = x.shape
    kernel = weight.shape[-1]
    state_len = kernel - 1
    state = torch.zeros(num_slots, channels, state_len, dtype=x.dtype, device=x.device)
    w = weight[:, 0, :].float()
    outs = []
    for t in range(seq):
        y = torch.empty(batch, channels, dtype=torch.float32, device=x.device)
        for b in range(batch):
            s = slots_per_step[t][b]
            acc = torch.zeros(channels, dtype=torch.float32, device=x.device)
            for j in range(state_len):
                acc += w[:, j] * state[s, :, j].float()
            acc += w[:, kernel - 1] * x[b, t, :].float()
            y[b] = acc
            if state_len > 0:
                state[s, :, :-1] = state[s, :, 1:]
                state[s, :, -1] = x[b, t, :]
        if activation == "silu":
            y = F.silu(y)
        elif activation == "gelu":
            y = F.gelu(y)
        else:
            y = F.gelu(y, approximate="tanh")
        y = y.to(x.dtype)
        outs.append(tuple(torch.split(y, tuple(split_sizes), dim=-1)))
    return outs, state


DECODE_CONFIGS = [
    ((2, 9, 16), (6, 6, 4), 4),
    ((1, 1, 12), (4, 4, 4), 4),
    ((3, 6, 24), (8, 8, 8), 3),
    ((2, 5, 10), (3, 3, 4), 1),
    ((2, 8, 32), (8, 8, 16), 7),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("x_shape,split_sizes,kernel", DECODE_CONFIGS, ids=str)
def test_causal_conv_decode_matches_prefill(device, dtype, activation, x_shape, split_sizes,
                                            kernel):
    batch, seq, channels = x_shape
    x, weight = _make_decode_inputs(batch, seq, channels, kernel, dtype, device, seed=0)
    refs = _reference(x, weight, split_sizes, activation)

    state = torch.zeros(batch, channels, kernel - 1, dtype=dtype, device=device)
    for t in range(seq):
        outs = tinyops.causal_conv_decode(
            x[:, t, :].contiguous(), state, weight, split_sizes, activation
        )
        assert isinstance(outs, tuple) and len(outs) == 3
        for i, (out, ref) in enumerate(zip(outs, refs)):
            assert out.shape == (batch, split_sizes[i])
            assert out.dtype == x.dtype and out.device == x.device and out.is_contiguous()
            torch.testing.assert_close(out, ref[:, t, :], **TOLERANCES[dtype])

    expected_state = _expected_state(x, kernel)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_causal_conv_decode_3d_input_shape(device, dtype):
    batch, seq, channels, kernel = 2, 6, 16, 4
    x, weight = _make_decode_inputs(batch, seq, channels, kernel, dtype, device, seed=2)
    refs = _reference(x, weight, (6, 6, 4), "silu")
    state2 = torch.zeros(batch, channels, kernel - 1, dtype=dtype, device=device)
    state3 = torch.zeros_like(state2)
    for t in range(seq):
        outs2 = tinyops.causal_conv_decode(
            x[:, t, :].contiguous(), state2, weight, (6, 6, 4), "silu"
        )
        outs3 = tinyops.causal_conv_decode(
            x[:, t:t + 1, :].contiguous(), state3, weight, (6, 6, 4), "silu"
        )
        for i, width in enumerate((6, 6, 4)):
            assert outs3[i].shape == (batch, 1, width)
            torch.testing.assert_close(outs3[i], outs2[i].unsqueeze(1), rtol=0, atol=0)
            torch.testing.assert_close(outs2[i], refs[i][:, t, :], **TOLERANCES[dtype])
    torch.testing.assert_close(state2, state3, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64], ids=str)
def test_causal_conv_decode_state_pool_indices(device, dtype, idx_dtype):
    batch, seq, channels, kernel = 3, 7, 16, 4
    x, weight = _make_decode_inputs(batch, seq, channels, kernel, dtype, device, seed=3)
    refs = _reference(x, weight, (6, 6, 4), "silu")
    num_slots = 6
    slots = torch.tensor([4, 0, 2], dtype=idx_dtype, device=device)
    state = torch.zeros(num_slots, channels, kernel - 1, dtype=dtype, device=device)
    # Fill unused slots with sentinels to verify they stay untouched.
    state[1].fill_(3.25)
    state[3].fill_(-1.5)
    state[5].fill_(7.0)
    untouched = state.clone()

    for t in range(seq):
        outs = tinyops.causal_conv_decode(
            x[:, t, :].contiguous(), state, weight, (6, 6, 4), "silu", state_indices=slots
        )
        for i in range(3):
            torch.testing.assert_close(outs[i], refs[i][:, t, :], **TOLERANCES[dtype])

    expected_state = _expected_state(x, kernel)
    for b, s in enumerate(slots.tolist()):
        torch.testing.assert_close(state[s], expected_state[b], rtol=0, atol=0)
    for s in (1, 3, 5):
        torch.testing.assert_close(state[s], untouched[s], rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_causal_conv_decode_continue_from_prefill_state(device, dtype):
    batch, seq, channels, kernel = 2, 8, 16, 4
    x, weight = _make_decode_inputs(batch, seq, channels, kernel, dtype, device, seed=4)
    refs = _reference(x, weight, (6, 6, 4), "silu")
    prefix = 5
    # Prefill the first `prefix` tokens normally.
    _ = tinyops.causal_conv(x[:, :prefix, :].contiguous(), weight, (6, 6, 4), "silu")
    state = _expected_state(x[:, :prefix, :], kernel)
    for t in range(prefix, seq):
        outs = tinyops.causal_conv_decode(
            x[:, t, :].contiguous(), state, weight, (6, 6, 4), "silu"
        )
        for i in range(3):
            torch.testing.assert_close(outs[i], refs[i][:, t, :], **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
def test_causal_conv_decode_empty_batch(device):
    channels, kernel = 8, 4
    x = torch.empty(0, channels, dtype=torch.float32, device=device)
    weight = _make_weight(channels, kernel, torch.float32, device)
    state = torch.randn(2, channels, kernel - 1, dtype=torch.float32, device=device)
    state_before = state.clone()
    outs = tinyops.causal_conv_decode(x, state, weight, (2, 2, 4), "silu")
    assert [o.shape for o in outs] == [(0, 2), (0, 2), (0, 4)]
    torch.testing.assert_close(state, state_before, rtol=0, atol=0)


def test_causal_conv_decode_torch_ops_namespace():
    torch.manual_seed(5)
    x = torch.randn(2, 8, dtype=torch.float32)
    weight = _make_weight(8, 4, torch.float32, "cpu", seed=5)
    state = torch.zeros(2, 8, 3, dtype=torch.float32)
    outs = torch.ops.tinyops.causal_conv_decode(x, state, weight, [2, 2, 4], "silu")
    full = torch.randn(2, 1, 8, dtype=torch.float32)
    full[:, 0, :] = x
    refs = _reference(full, weight, (2, 2, 4), "silu")
    for i in range(3):
        torch.testing.assert_close(outs[i], refs[i][:, 0, :], **TOLERANCES[torch.float32])


def test_causal_conv_decode_validation():
    channels, kernel = 8, 4
    x = torch.randn(2, channels, dtype=torch.float32)
    weight = _make_weight(channels, kernel, torch.float32, "cpu")
    state = torch.zeros(2, channels, kernel - 1, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.causal_conv_decode(
            torch.randn(2, channels, dtype=torch.float32).t(),
            state, weight, (2, 2, 4), "silu",
        )
    with pytest.raises(RuntimeError, match="x must be"):
        tinyops.causal_conv_decode(torch.randn(2, 2, channels), state, weight, (2, 2, 4), "silu")
    with pytest.raises(RuntimeError, match="x must be"):
        tinyops.causal_conv_decode(torch.randn(2, 1, 1, channels), state, weight, (2, 2, 4),
                                   "silu")
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.causal_conv_decode(x.int(), state.int(), weight.int(), (2, 2, 4), "silu")
    with pytest.raises(RuntimeError, match="weight must be 3-D"):
        tinyops.causal_conv_decode(x, state, torch.ones(channels, kernel), (2, 2, 4), "silu")
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.causal_conv_decode(x, state, weight.half(), (2, 2, 4), "silu")
    with pytest.raises(RuntimeError, match="conv_state must be contiguous"):
        tinyops.causal_conv_decode(
            x, torch.zeros(2, kernel - 1, channels, dtype=torch.float32).transpose(1, 2),
            weight, (2, 2, 4), "silu",
        )
    with pytest.raises(RuntimeError, match="conv_state must be 3-D"):
        tinyops.causal_conv_decode(x, torch.zeros(2, channels, dtype=torch.float32), weight,
                                   (2, 2, 4), "silu")
    with pytest.raises(RuntimeError, match="conv_state channels"):
        tinyops.causal_conv_decode(x, torch.zeros(2, 6, kernel - 1, dtype=torch.float32), weight,
                                   (2, 2, 4), "silu")
    with pytest.raises(RuntimeError, match="state length"):
        tinyops.causal_conv_decode(x, torch.zeros(2, channels, 2, dtype=torch.float32), weight,
                                   (2, 2, 4), "silu")
    with pytest.raises(RuntimeError, match="conv_state must have the same dtype"):
        tinyops.causal_conv_decode(x, state.half(), weight, (2, 2, 4), "silu")
    with pytest.raises(RuntimeError, match="conv_state has 2 slots"):
        tinyops.causal_conv_decode(torch.randn(3, channels, dtype=torch.float32), state, weight,
                                   (2, 2, 4), "silu")
    with pytest.raises(RuntimeError, match="state_indices must be int32 or int64"):
        tinyops.causal_conv_decode(x, state, weight, (2, 2, 4), "silu",
                                   state_indices=torch.tensor([0.0, 1.0]))
    with pytest.raises(RuntimeError, match="state_indices must be 1-D"):
        tinyops.causal_conv_decode(x, state, weight, (2, 2, 4), "silu",
                                   state_indices=torch.tensor([[0, 1]], dtype=torch.int32))
    with pytest.raises(RuntimeError, match="state_indices must be 1-D"):
        tinyops.causal_conv_decode(x, state, weight, (2, 2, 4), "silu",
                                   state_indices=torch.tensor([0, 1, 1], dtype=torch.int32))
    with pytest.raises(RuntimeError, match="state index .* out of range"):
        tinyops.causal_conv_decode(x, state, weight, (2, 2, 4), "silu",
                                   state_indices=torch.tensor([0, 5], dtype=torch.int32))
    with pytest.raises(RuntimeError, match="state index .* out of range"):
        tinyops.causal_conv_decode(x, state, weight, (2, 2, 4), "silu",
                                   state_indices=torch.tensor([-1, 0], dtype=torch.int64))
    with pytest.raises(RuntimeError, match="split_sizes must have 3 entries"):
        tinyops.causal_conv_decode(x, state, weight, (4, 4), "silu")
    with pytest.raises(RuntimeError, match="unsupported activation"):
        tinyops.causal_conv_decode(x, state, weight, (2, 2, 4), "relu")
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="conv_state must be on the same device"):
            tinyops.causal_conv_decode(x, state.to("cuda:0"), weight, (2, 2, 4), "silu")
        with pytest.raises(RuntimeError, match="state_indices must be on the same device"):
            tinyops.causal_conv_decode(x, state, weight, (2, 2, 4), "silu",
                                       state_indices=torch.tensor([0, 1], dtype=torch.int32,
                                                                  device="cuda:0"))


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("kernel", [1, 4], ids=str)
def test_causal_conv_decode_cuda_graph_capture_replay(dtype, kernel):
    device = torch.device("cuda:0")
    torch.manual_seed(6)
    batch, seq, channels = 2, 5, 32
    split_sizes = (8, 8, 16)
    x, weight = _make_decode_inputs(batch, seq, channels, kernel, dtype, device, seed=6)
    num_slots = 4
    # State slots change every step; build the expected outputs / final state
    # with an explicit fp32 simulation of the same state machine.
    slots_per_step = [[2, 0] if t % 2 == 0 else [3, 1] for t in range(seq)]
    sim_outs, sim_state = _simulate_decode(x, weight, split_sizes, "silu", slots_per_step,
                                           num_slots)
    static_state = torch.zeros(num_slots, channels, kernel - 1, dtype=dtype, device=device)
    static_x = x[:, 0, :].contiguous()
    static_idx = torch.tensor([2, 0], dtype=torch.int32, device=device)

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.causal_conv_decode(static_x, static_state, weight, split_sizes, "silu",
                                           state_indices=static_idx)
    torch.cuda.current_stream(device).wait_stream(side)

    # Reset state before capture.
    static_state.zero_()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_outs = tinyops.causal_conv_decode(static_x, static_state, weight, split_sizes,
                                                 "silu", state_indices=static_idx)

    for t in range(seq):
        slots = torch.tensor(slots_per_step[t], dtype=torch.int32, device=device)
        static_x.copy_(x[:, t, :].contiguous())
        static_idx.copy_(slots)
        graph.replay()
        for i in range(3):
            torch.testing.assert_close(static_outs[i], sim_outs[t][i], **TOLERANCES[dtype])
    torch.testing.assert_close(static_state, sim_state, rtol=0, atol=0)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_causal_conv_decode_non_default_stream_and_explicit(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(7)
    batch, channels, kernel = 2, 64, 4
    x = torch.randn(batch, channels, dtype=torch.float32, device=device).to(dtype)
    weight = _make_weight(channels, kernel, dtype, device, seed=7)
    full = torch.zeros(batch, 1, channels, dtype=dtype, device=device)
    full[:, 0, :] = x
    refs = _reference(full, weight, (16, 16, 32), "silu")

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    state = torch.zeros(batch, channels, kernel - 1, dtype=dtype, device=device)
    with torch.cuda.stream(stream):
        outs = tinyops.causal_conv_decode(x, state, weight, (16, 16, 32), "silu")
    stream.synchronize()
    for i in range(3):
        torch.testing.assert_close(outs[i], refs[i][:, 0, :], **TOLERANCES[dtype])

    # Explicit stream= keyword argument.
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    state2 = torch.zeros_like(state)
    outs2 = tinyops.causal_conv_decode(x, state2, weight, (16, 16, 32), "silu", stream=side)
    side.synchronize()
    for i in range(3):
        torch.testing.assert_close(outs2[i], refs[i][:, 0, :], **TOLERANCES[dtype])
