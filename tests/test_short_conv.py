"""Tests for tinyops.short_conv_state / short_conv_varlen / short_conv_verify."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: dict(rtol=1e-5, atol=1e-5),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _state_f32(t, x_dtype):
    """Round a state value to x's dtype and return float32 (matches .to(x_dtype))."""
    return t.float().to(x_dtype).float()


def _act(x, activation):
    if activation == "silu":
        return F.silu(x)
    if activation == "gelu":
        return F.gelu(x)
    return F.gelu(x, approximate="tanh")


# --------------------------------------------------------------------------- #
# short_conv_state
# --------------------------------------------------------------------------- #
def _ref_short_conv_state(state, state_indices, x):
    batch, channels = x.shape
    state_len = state.shape[2]
    slot = state_indices.long()
    old = state[slot].clone()
    conv_input = torch.empty(batch, channels, state_len + 1, dtype=x.dtype, device=x.device)
    conv_input[..., :state_len] = old
    conv_input[..., state_len] = x
    state_ref = state.clone()
    upd = slot != 0
    if upd.any():
        new_rows = torch.cat([old[:, :, 1:], x.unsqueeze(-1)], dim=-1)
        state_ref[slot[upd]] = new_rows[upd].to(state.dtype)
    return conv_input, state_ref


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "batch,channels,state_len,slots,num_slots",
    [
        (3, 8, 9, [0, 2, 1], 5),
        (1, 16, 1, [3], 4),
        (4, 64, 16, [1, 2, 0, 3], 5),
        (0, 8, 4, [], 3),
    ],
    ids=lambda v: str(v),
)
def test_short_conv_state(device, dtype, batch, channels, state_len, slots, num_slots):
    torch.manual_seed(0)
    state = torch.randn(num_slots, channels, state_len, device=device, dtype=dtype)
    state[0].zero_()
    state_indices = torch.tensor(slots, dtype=torch.int64, device=device)
    x = torch.randn(batch, channels, device=device, dtype=dtype)
    state_before = state.clone()

    conv_input = tinyops.short_conv_state(state, state_indices, x)

    ref_input, ref_state = _ref_short_conv_state(state_before, state_indices, x)
    assert conv_input.shape == (batch, channels, state_len + 1)
    assert conv_input.dtype == dtype
    assert conv_input.device == state.device
    assert conv_input.is_contiguous()
    assert torch.equal(conv_input, ref_input)
    assert torch.equal(state, ref_state)
    assert torch.equal(state[0], torch.zeros_like(state[0]))


# --------------------------------------------------------------------------- #
# short_conv_varlen
# --------------------------------------------------------------------------- #
def _build_varlen_indices(lengths, device):
    requests = len(lengths)
    cu = torch.tensor(
        [0] + list(torch.tensor(lengths, dtype=torch.long).cumsum(0).tolist()),
        dtype=torch.int64,
        device=device,
    )
    req_parts = [torch.full((l,), r, dtype=torch.long, device=device) for r, l in enumerate(lengths)]
    off_parts = [torch.arange(l, dtype=torch.long, device=device) for l in lengths]
    req_indices = torch.cat(req_parts) if req_parts else torch.empty(0, dtype=torch.long, device=device)
    token_offsets = torch.cat(off_parts) if off_parts else torch.empty(0, dtype=torch.long, device=device)
    return cu, req_indices, token_offsets, requests


def _make_varlen_inputs(
    device, dtype, state_dtype, channels, kernel, dilation, lengths, with_track, seed=0
):
    torch.manual_seed(seed)
    state_len = (kernel - 1) * dilation
    cu, req_indices, token_offsets, requests = _build_varlen_indices(lengths, device)
    tokens = int(cu[-1]) if requests > 0 else 0
    num_slots = 2 * requests + 2
    state = torch.randn(num_slots, channels, state_len, device=device, dtype=state_dtype)
    state[0].zero_()
    state_indices = torch.arange(1, requests + 1, dtype=torch.int64, device=device)
    if requests >= 2:
        state_indices[-1] = 0
    x = torch.randn(tokens, channels, device=device, dtype=dtype)
    weight = (torch.randn(channels, 1, kernel, device=device) * 0.5).to(dtype)
    track_indices = None
    track_offsets = None
    if with_track:
        track_indices = torch.arange(
            requests + 1, 2 * requests + 1, dtype=torch.int64, device=device
        )
        offsets = []
        for r, l in enumerate(lengths):
            cand = [0, 1, max(state_len - 1, 0), state_len, 2 * state_len + 1][r % 5]
            offsets.append(min(l, cand))
        track_offsets = torch.tensor(offsets, dtype=torch.int64, device=device)
    return x, weight, state, state_indices, cu, req_indices, token_offsets, track_indices, track_offsets


def _ref_short_conv_varlen(
    x,
    weight,
    state,
    state_indices,
    cu,
    req_indices,
    token_offsets,
    dilation,
    activation="silu",
    track_indices=None,
    track_offsets=None,
):
    device = x.device
    tokens, channels = x.shape
    kernel = weight.shape[2]
    state_len = state.shape[2]
    requests = state_indices.shape[0]
    out = torch.empty_like(x)
    x_f = x.float()
    w_f = weight[:, 0, :].float()
    for t in range(tokens):
        req = int(req_indices[t])
        off = int(token_offsets[t])
        start = int(cu[req])
        slot = int(state_indices[req])
        acc = torch.zeros(channels, dtype=torch.float32, device=device)
        for j in range(kernel):
            source_col = off - (kernel - 1 - j) * dilation
            if source_col >= 0:
                v = x_f[start + source_col]
            else:
                v = _state_f32(state[slot, :, state_len + source_col], x.dtype)
            acc = acc + v * w_f[:, j]
        conv_r = acc.to(x.dtype).float()
        out[t] = _act(conv_r, activation).to(x.dtype)

    state_ref = state.clone()
    for r in range(requests):
        start = int(cu[r])
        length = int(cu[r + 1]) - start
        if length <= 0:
            continue
        slot = int(state_indices[r])
        old = _state_f32(state[slot], x.dtype).to(x.dtype)

        def window(offset):
            cols = []
            for out_col in range(state_len):
                source_col = offset - state_len + out_col
                if source_col >= 0:
                    cols.append(x[start + source_col])
                else:
                    cols.append(old[:, state_len + source_col])
            return torch.stack(cols, dim=1)

        if slot != 0:
            state_ref[slot] = window(length).to(state.dtype)
        if track_indices is not None:
            track_slot = int(track_indices[r])
            track_offset = int(track_offsets[r])
            if track_slot != 0:
                state_ref[track_slot] = window(track_offset).to(state.dtype)
    return out, state_ref


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("state_is_float", [False, True], ids=["state_same", "state_f32"])
@pytest.mark.parametrize(
    "channels,kernel,dilation,lengths",
    [
        (8, 4, 3, [0, 2, 5]),
        (12, 3, 2, [3, 1, 0, 4]),
        (16, 5, 4, [1]),
        (10, 4, 3, [0]),
    ],
    ids=lambda v: str(v),
)
@pytest.mark.parametrize("with_track", [False, True], ids=["no_track", "track"])
def test_short_conv_varlen(device, dtype, state_is_float, channels, kernel, dilation, lengths, with_track):
    state_dtype = torch.float32 if state_is_float else dtype
    x, weight, state, state_indices, cu, req_indices, token_offsets, ti, to = (
        _make_varlen_inputs(
            device, dtype, state_dtype, channels, kernel, dilation, lengths, with_track, seed=1
        )
    )
    state_before = state.clone()

    out = tinyops.short_conv_varlen(
        x,
        weight,
        state,
        state_indices,
        cu,
        req_indices,
        token_offsets,
        dilation,
        track_indices=ti,
        track_offsets=to,
    )

    ref_out, ref_state = _ref_short_conv_varlen(
        x, weight, state_before, state_indices, cu, req_indices, token_offsets, dilation,
        "silu", ti, to,
    )
    assert out.shape == x.shape
    assert out.dtype == dtype
    assert out.device == x.device
    assert out.is_contiguous()
    torch.testing.assert_close(out, ref_out, **TOLERANCES[dtype])
    assert torch.equal(state, ref_state)
    assert torch.equal(state[0], torch.zeros_like(state[0]))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("activation", ["silu", "gelu", "gelu_tanh"])
def test_short_conv_varlen_activations(device, dtype, activation):
    x, weight, state, state_indices, cu, req_indices, token_offsets, ti, to = (
        _make_varlen_inputs(device, dtype, dtype, 8, 4, 3, [2, 3], False, seed=2)
    )
    state_before = state.clone()
    out = tinyops.short_conv_varlen(
        x, weight, state, state_indices, cu, req_indices, token_offsets, 3, activation=activation
    )
    ref_out, ref_state = _ref_short_conv_varlen(
        x, weight, state_before, state_indices, cu, req_indices, token_offsets, 3, activation
    )
    torch.testing.assert_close(out, ref_out, **TOLERANCES[dtype])
    assert torch.equal(state, ref_state)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64], ids=["i32", "i64"])
def test_short_conv_varlen_index_dtypes(device, dtype, idx_dtype):
    x, weight, state, state_indices, cu, req_indices, token_offsets, ti, to = (
        _make_varlen_inputs(device, dtype, dtype, 8, 4, 3, [2, 3], True, seed=3)
    )
    state_before = state.clone()
    si, cu2 = state_indices.to(idx_dtype), cu.to(idx_dtype)
    ri, tok = req_indices.to(idx_dtype), token_offsets.to(idx_dtype)
    ti2, to2 = ti.to(idx_dtype), to.to(idx_dtype)
    out = tinyops.short_conv_varlen(
        x, weight, state, si, cu2, ri, tok, 3, track_indices=ti2, track_offsets=to2
    )
    ref_out, ref_state = _ref_short_conv_varlen(
        x, weight, state_before, state_indices, cu, req_indices, token_offsets, 3, "silu", ti, to
    )
    torch.testing.assert_close(out, ref_out, **TOLERANCES[dtype])
    assert torch.equal(state, ref_state)


# --------------------------------------------------------------------------- #
# short_conv_verify
# --------------------------------------------------------------------------- #
def _make_verify_inputs(
    device,
    dtype,
    state_dtype,
    requests,
    width,
    channels,
    kernel,
    dilation,
    valid=None,
    inter_dtype=None,
    with_inter_idx=False,
    cache_rows=None,
    cache_width=None,
    seed=0,
):
    torch.manual_seed(seed)
    state_len = (kernel - 1) * dilation
    tokens = requests * width
    x = torch.randn(tokens, channels, device=device, dtype=dtype)
    residual = torch.randn(tokens, channels, device=device, dtype=dtype)
    weight = (torch.randn(channels, 1, kernel, device=device) * 0.5).to(dtype)
    num_slots = requests + 2
    state = torch.randn(num_slots, channels, state_len, device=device, dtype=state_dtype)
    state[0].zero_()
    state_indices = torch.arange(1, requests + 1, dtype=torch.int64, device=device)
    if requests >= 2:
        state_indices[-1] = 0
    if valid is None:
        valid = torch.ones(tokens, dtype=torch.bool, device=device)
        if tokens >= 2:
            valid[::3] = False
    else:
        valid = valid.to(device=device)
    intermediate = None
    intermediate_state_indices = None
    if inter_dtype is not None:
        rows = cache_rows if cache_rows is not None else requests + 1
        cw = cache_width if cache_width is not None else width + 1
        intermediate = torch.randn(rows, cw, channels, state_len, device=device, dtype=inter_dtype)
        if with_inter_idx:
            intermediate_state_indices = (
                torch.arange(rows - 1, rows - 1 - requests, -1, dtype=torch.int64, device=device)
                .contiguous()
            )
    return x, residual, weight, state, state_indices, valid, intermediate, intermediate_state_indices


def _ref_short_conv_verify(
    x,
    residual,
    weight,
    state,
    state_indices,
    valid,
    width,
    dilation,
    activation="silu",
    intermediate=None,
    intermediate_state_indices=None,
):
    device = x.device
    tokens, channels = x.shape
    kernel = weight.shape[2]
    state_len = state.shape[2]
    requests = state_indices.shape[0]
    out = torch.empty_like(x)
    x_f = x.float()
    w_f = weight[:, 0, :].float()
    for r in range(requests):
        slot = int(state_indices[r])
        for s in range(width):
            t = r * width + s
            if not bool(valid[t]):
                out[t] = torch.zeros(channels, dtype=x.dtype, device=device)
                continue
            acc = torch.zeros(channels, dtype=torch.float32, device=device)
            for j in range(kernel):
                col = s + j * dilation
                if col < state_len:
                    v = _state_f32(state[slot, :, col], x.dtype)
                else:
                    v = x_f[r * width + (col - state_len)]
                acc = acc + v * w_f[:, j]
            conv_r = acc.to(x.dtype).float()
            act = _act(conv_r, activation).to(x.dtype).float()
            out[t] = (act + residual[t].float()).to(x.dtype)

    inter_ref = intermediate.clone() if intermediate is not None else None
    if intermediate is not None and state_len > 0:
        for r in range(requests):
            slot = int(state_indices[r])
            cache_row = (
                int(intermediate_state_indices[r])
                if intermediate_state_indices is not None
                else r
            )
            for s in range(width):
                if not bool(valid[r * width + s]):
                    inter_ref[cache_row, s] = torch.zeros(
                        channels, state_len, dtype=inter_ref.dtype, device=device
                    )
                    continue
                for k in range(state_len):
                    col = s + 1 + k
                    if col < state_len:
                        v = _state_f32(state[slot, :, col], x.dtype)
                    else:
                        v = x_f[r * width + (col - state_len)]
                    inter_ref[cache_row, s, :, k] = v.to(x.dtype).to(inter_ref.dtype)
    return out, inter_ref


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("state_is_float", [False, True], ids=["state_same", "state_f32"])
@pytest.mark.parametrize(
    "requests,width,channels,kernel,dilation",
    [
        (2, 4, 8, 4, 3),
        (1, 1, 16, 4, 3),
        (3, 5, 12, 3, 2),
        (2, 3, 16, 5, 4),
        (1, 2, 8, 4, 1),
    ],
    ids=lambda v: str(v),
)
def test_short_conv_verify(device, dtype, state_is_float, requests, width, channels, kernel, dilation):
    state_dtype = torch.float32 if state_is_float else dtype
    x, residual, weight, state, state_indices, valid, _, _ = _make_verify_inputs(
        device, dtype, state_dtype, requests, width, channels, kernel, dilation, seed=4
    )
    state_before = state.clone()

    out = tinyops.short_conv_verify(x, residual, weight, state, state_indices, valid, width, dilation)

    ref, _ = _ref_short_conv_verify(x, residual, weight, state, state_indices, valid, width, dilation)
    assert out.shape == x.shape
    assert out.dtype == dtype
    assert out.device == x.device
    assert out.is_contiguous()
    torch.testing.assert_close(out, ref, **TOLERANCES[dtype])
    assert torch.equal(state, state_before)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("inter_is_float", [False, True], ids=["inter_same", "inter_f32"])
@pytest.mark.parametrize("with_inter_idx", [False, True], ids=["row_req", "row_idx"])
@pytest.mark.parametrize(
    "requests,width,channels,kernel,dilation",
    [(2, 4, 8, 4, 3), (2, 3, 12, 3, 2)],
    ids=lambda v: str(v),
)
def test_short_conv_verify_intermediate(
    device, dtype, inter_is_float, with_inter_idx, requests, width, channels, kernel, dilation
):
    inter_dtype = torch.float32 if inter_is_float else dtype
    x, residual, weight, state, state_indices, valid, inter, inter_idx = _make_verify_inputs(
        device,
        dtype,
        dtype,
        requests,
        width,
        channels,
        kernel,
        dilation,
        inter_dtype=inter_dtype,
        with_inter_idx=with_inter_idx,
        cache_rows=requests + 2,
        cache_width=width + 2,
        seed=5,
    )
    inter_before = inter.clone()

    out = tinyops.short_conv_verify(
        x,
        residual,
        weight,
        state,
        state_indices,
        valid,
        width,
        dilation,
        intermediate=inter,
        intermediate_state_indices=inter_idx,
    )

    ref_out, ref_inter = _ref_short_conv_verify(
        x, residual, weight, state, state_indices, valid, width, dilation, "silu", inter_before,
        inter_idx,
    )
    torch.testing.assert_close(out, ref_out, **TOLERANCES[dtype])
    assert torch.equal(inter, ref_inter)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("state_is_float", [False, True], ids=["state_same", "state_f32"])
def test_short_conv_verify_f32_state_and_intermediate(device, dtype, state_is_float):
    state_dtype = torch.float32 if state_is_float else dtype
    x, residual, weight, state, state_indices, valid, inter, inter_idx = _make_verify_inputs(
        device,
        dtype,
        state_dtype,
        2,
        3,
        8,
        4,
        3,
        inter_dtype=torch.float32,
        with_inter_idx=True,
        seed=6,
    )
    inter_before = inter.clone()
    out = tinyops.short_conv_verify(
        x,
        residual,
        weight,
        state,
        state_indices,
        valid,
        3,
        3,
        intermediate=inter,
        intermediate_state_indices=inter_idx,
    )
    ref_out, ref_inter = _ref_short_conv_verify(
        x, residual, weight, state, state_indices, valid, 3, 3, "silu", inter_before, inter_idx
    )
    torch.testing.assert_close(out, ref_out, **TOLERANCES[dtype])
    assert torch.equal(inter, ref_inter)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "mask_kind", ["all_true", "all_false", "alternating", "only_last"]
)
def test_short_conv_verify_valid_masks(device, dtype, mask_kind):
    requests, width = 2, 4
    tokens = requests * width
    if mask_kind == "all_true":
        mask = torch.ones(tokens, dtype=torch.bool)
    elif mask_kind == "all_false":
        mask = torch.zeros(tokens, dtype=torch.bool)
    elif mask_kind == "alternating":
        mask = torch.tensor([i % 2 == 0 for i in range(tokens)], dtype=torch.bool)
    else:
        mask = torch.zeros(tokens, dtype=torch.bool)
        mask[-1] = True
    x, residual, weight, state, state_indices, valid, inter, _ = _make_verify_inputs(
        device,
        dtype,
        dtype,
        requests,
        width,
        8,
        4,
        3,
        valid=mask,
        inter_dtype=dtype,
        seed=7,
    )
    inter_before = inter.clone()
    out = tinyops.short_conv_verify(
        x, residual, weight, state, state_indices, valid, width, 3, intermediate=inter
    )
    ref_out, ref_inter = _ref_short_conv_verify(
        x, residual, weight, state, state_indices, valid, width, 3, "silu", inter_before
    )
    torch.testing.assert_close(out, ref_out, **TOLERANCES[dtype])
    assert torch.equal(inter, ref_inter)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("width", [1, 2], ids=str)
def test_short_conv_verify_state_len_zero(device, dtype, width):
    requests, channels = 2, 8
    x, residual, weight, state, state_indices, valid, inter, _ = _make_verify_inputs(
        device, dtype, dtype, requests, width, channels, 1, 1, inter_dtype=dtype, seed=8
    )
    assert state.shape[2] == 0
    inter_before = inter.clone()
    out = tinyops.short_conv_verify(
        x, residual, weight, state, state_indices, valid, width, 1, intermediate=inter
    )
    ref_out, ref_inter = _ref_short_conv_verify(
        x, residual, weight, state, state_indices, valid, width, 1, "silu", inter_before
    )
    torch.testing.assert_close(out, ref_out, **TOLERANCES[dtype])
    assert torch.equal(inter, ref_inter)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("activation", ["silu", "gelu", "gelu_tanh"])
def test_short_conv_verify_activations(device, dtype, activation):
    x, residual, weight, state, state_indices, valid, _, _ = _make_verify_inputs(
        device, dtype, dtype, 2, 3, 8, 4, 3, seed=9
    )
    out = tinyops.short_conv_verify(
        x, residual, weight, state, state_indices, valid, 3, 3, activation=activation
    )
    ref_out, _ = _ref_short_conv_verify(
        x, residual, weight, state, state_indices, valid, 3, 3, activation
    )
    torch.testing.assert_close(out, ref_out, **TOLERANCES[dtype])


# --------------------------------------------------------------------------- #
# Validation / namespace / CUDA graph / stream
# --------------------------------------------------------------------------- #
def test_short_conv_state_validation():
    state = torch.randn(4, 8, 9, dtype=torch.float32)
    state_indices = torch.tensor([1, 2], dtype=torch.int64)
    x = torch.randn(2, 8, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="x has unsupported dtype"):
        tinyops.short_conv_state(state, state_indices, x.int())
    with pytest.raises(RuntimeError, match="x must be 2-D"):
        tinyops.short_conv_state(state, state_indices, x.unsqueeze(1))
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.short_conv_state(state, state_indices, torch.randn(8, 2).t())
    with pytest.raises(RuntimeError, match="state must be contiguous"):
        tinyops.short_conv_state(torch.randn(8, 9, 4).transpose(0, 1), state_indices, x)
    with pytest.raises(RuntimeError, match="state must have the same dtype as x"):
        tinyops.short_conv_state(state.half(), state_indices, x)
    with pytest.raises(RuntimeError, match="state must be 3-D"):
        tinyops.short_conv_state(torch.randn(4, 8), state_indices, x)
    with pytest.raises(RuntimeError, match="state channels"):
        tinyops.short_conv_state(torch.randn(4, 4, 9), state_indices, x)
    with pytest.raises(RuntimeError, match="state_len must be in"):
        tinyops.short_conv_state(torch.randn(4, 8, 0), state_indices, x)
    with pytest.raises(RuntimeError, match="state_len must be in"):
        tinyops.short_conv_state(torch.randn(4, 8, 17), state_indices, x)
    with pytest.raises(RuntimeError, match="state_indices must be int32 or int64"):
        tinyops.short_conv_state(state, state_indices.float(), x)
    with pytest.raises(RuntimeError, match="state_indices must be 1-D"):
        tinyops.short_conv_state(state, state_indices.unsqueeze(0), x)
    with pytest.raises(RuntimeError, match="state_indices length"):
        tinyops.short_conv_state(state, state_indices[:1], x)
    with pytest.raises(RuntimeError, match="out of range"):
        tinyops.short_conv_state(state, torch.tensor([1, 9], dtype=torch.int64), x)
    with pytest.raises(RuntimeError, match="out of range"):
        tinyops.short_conv_state(state, torch.tensor([-1, 1], dtype=torch.int64), x)


def test_short_conv_varlen_validation():
    channels, kernel, dilation = 8, 4, 3
    state_len = (kernel - 1) * dilation
    state = torch.randn(4, channels, state_len, dtype=torch.float32)
    state_indices = torch.tensor([1], dtype=torch.int64)
    cu = torch.tensor([0, 3], dtype=torch.int64)
    req = torch.zeros(3, dtype=torch.int64)
    off = torch.arange(3, dtype=torch.int64)
    x = torch.randn(3, channels, dtype=torch.float32)
    weight = torch.randn(channels, 1, kernel, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="x must be 2-D"):
        tinyops.short_conv_varlen(x.unsqueeze(0), weight, state, state_indices, cu, req, off, dilation)
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.short_conv_varlen(torch.randn(channels, 3).t(), weight, state, state_indices, cu, req, off, dilation)
    with pytest.raises(RuntimeError, match="dilation must be > 0"):
        tinyops.short_conv_varlen(x, weight, state, state_indices, cu, req, off, 0)
    with pytest.raises(RuntimeError, match="weight must be 3-D"):
        tinyops.short_conv_varlen(x, weight.squeeze(1), state, state_indices, cu, req, off, dilation)
    with pytest.raises(RuntimeError, match="weight channels"):
        tinyops.short_conv_varlen(x, torch.randn(channels + 1, 1, kernel), state, state_indices, cu, req, off, dilation)
    with pytest.raises(RuntimeError, match="groups dimension must be 1"):
        tinyops.short_conv_varlen(x, torch.randn(channels, 2, kernel), state, state_indices, cu, req, off, dilation)
    with pytest.raises(RuntimeError, match="weight must have the same dtype as x"):
        tinyops.short_conv_varlen(x, weight.half(), state, state_indices, cu, req, off, dilation)
    with pytest.raises(RuntimeError, match=r"\(kernel - 1\) \* dilation"):
        tinyops.short_conv_varlen(
            x, torch.randn(channels, 1, 4), state, state_indices, cu, req, off, 6
        )
    with pytest.raises(RuntimeError, match=r"\(kernel - 1\) \* dilation"):
        tinyops.short_conv_varlen(
            x, torch.randn(channels, 1, 1), state, state_indices, cu, req, off, 1
        )
    with pytest.raises(RuntimeError, match="state dtype must match x dtype or be float32"):
        tinyops.short_conv_varlen(x, weight, state.half(), state_indices, cu, req, off, dilation)
    with pytest.raises(RuntimeError, match="state channels"):
        tinyops.short_conv_varlen(x, weight, torch.randn(4, 4, state_len), state_indices, cu, req, off, dilation)
    with pytest.raises(RuntimeError, match="state_len"):
        tinyops.short_conv_varlen(x, weight, torch.randn(4, channels, 3), state_indices, cu, req, off, dilation)
    with pytest.raises(RuntimeError, match="query_start_loc must have requests"):
        tinyops.short_conv_varlen(x, weight, state, state_indices, cu[:1], req, off, dilation)
    with pytest.raises(RuntimeError, match="req_indices must have tokens"):
        tinyops.short_conv_varlen(x, weight, state, state_indices, cu, req[:2], off, dilation)
    with pytest.raises(RuntimeError, match="token_offsets must have tokens"):
        tinyops.short_conv_varlen(x, weight, state, state_indices, cu, req, off[:2], dilation)
    with pytest.raises(RuntimeError, match="must be provided together"):
        tinyops.short_conv_varlen(
            x, weight, state, state_indices, cu, req, off, dilation, track_indices=state_indices
        )
    with pytest.raises(RuntimeError, match="track_indices must have requests"):
        tinyops.short_conv_varlen(
            x, weight, state, state_indices, cu, req, off, dilation,
            track_indices=torch.tensor([1, 2], dtype=torch.int64),
            track_offsets=torch.tensor([0, 1], dtype=torch.int64),
        )
    with pytest.raises(RuntimeError, match="unsupported activation"):
        tinyops.short_conv_varlen(
            x, weight, state, state_indices, cu, req, off, dilation, activation="relu"
        )
    with pytest.raises(RuntimeError, match="query_start_loc\\[0\\] must be 0"):
        tinyops.short_conv_varlen(x, weight, state, state_indices, torch.tensor([1, 3]), req, off, dilation)
    with pytest.raises(RuntimeError, match="non-decreasing"):
        tinyops.short_conv_varlen(
            x, weight, torch.randn(4, channels, state_len), torch.tensor([1, 2, 3], dtype=torch.int64),
            torch.tensor([0, 2, 1, 3]), req, off, dilation,
        )
    with pytest.raises(RuntimeError, match="query_start_loc\\[-1\\] must equal tokens"):
        tinyops.short_conv_varlen(x, weight, state, state_indices, torch.tensor([0, 2]), req, off, dilation)
    with pytest.raises(RuntimeError, match="state_indices"):
        tinyops.short_conv_varlen(x, weight, state, torch.tensor([9]), cu, req, off, dilation)
    with pytest.raises(RuntimeError, match="req_indices"):
        tinyops.short_conv_varlen(
            x, weight, state, state_indices, cu, torch.tensor([0, 1, 0]), off, dilation
        )
    with pytest.raises(RuntimeError, match="token_offsets"):
        tinyops.short_conv_varlen(
            x, weight, state, state_indices, cu, req, torch.tensor([0, 1, 3]), dilation
        )
    with pytest.raises(RuntimeError, match="track_indices"):
        tinyops.short_conv_varlen(
            x, weight, state, state_indices, cu, req, off, dilation,
            track_indices=torch.tensor([9]), track_offsets=torch.tensor([0]),
        )

    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="must be on the same device as x"):
            tinyops.short_conv_varlen(x.cuda(), weight, state, state_indices, cu, req, off, dilation)


def test_short_conv_verify_validation():
    requests, width, channels, kernel, dilation = 2, 3, 8, 4, 3
    state_len = (kernel - 1) * dilation
    tokens = requests * width
    x = torch.randn(tokens, channels, dtype=torch.float32)
    residual = torch.randn(tokens, channels, dtype=torch.float32)
    weight = torch.randn(channels, 1, kernel, dtype=torch.float32)
    state = torch.randn(4, channels, state_len, dtype=torch.float32)
    state_indices = torch.tensor([1, 2], dtype=torch.int64)
    valid = torch.ones(tokens, dtype=torch.bool)
    inter = torch.randn(3, width, channels, state_len, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="x must be 2-D"):
        tinyops.short_conv_verify(x.unsqueeze(0), residual, weight, state, state_indices, valid, width, dilation)
    with pytest.raises(RuntimeError, match="width must be in"):
        tinyops.short_conv_verify(x, residual, weight, state, state_indices, valid, 0, dilation)
    with pytest.raises(RuntimeError, match="width must be in"):
        tinyops.short_conv_verify(x, residual, weight, state, state_indices, valid, 33, dilation)
    with pytest.raises(RuntimeError, match="residual must have the same dtype as x"):
        tinyops.short_conv_verify(x, residual.half(), weight, state, state_indices, valid, width, dilation)
    with pytest.raises(RuntimeError, match="residual shape"):
        tinyops.short_conv_verify(x, residual[:2], weight, state, state_indices, valid, width, dilation)
    with pytest.raises(RuntimeError, match="residual must be contiguous"):
        tinyops.short_conv_verify(x, torch.randn(channels, tokens).t(), weight, state, state_indices, valid, width, dilation)
    with pytest.raises(RuntimeError, match="dilation must be > 0"):
        tinyops.short_conv_verify(x, residual, weight, state, state_indices, valid, width, 0)
    with pytest.raises(RuntimeError, match="state dtype must match x dtype or be float32"):
        tinyops.short_conv_verify(
            x, residual, weight, state.half(), state_indices, valid, width, dilation
        )
    with pytest.raises(RuntimeError, match="state_len"):
        tinyops.short_conv_verify(x, residual, weight, torch.randn(4, channels, 3), state_indices, valid, width, dilation)
    with pytest.raises(RuntimeError, match="state_indices must be 1-D"):
        tinyops.short_conv_verify(x, residual, weight, state, state_indices.unsqueeze(0), valid, width, dilation)
    with pytest.raises(RuntimeError, match="tokens"):
        tinyops.short_conv_verify(x, residual, weight, state, state_indices, valid[:2], width, dilation)
    with pytest.raises(RuntimeError, match="valid must be bool"):
        tinyops.short_conv_verify(x, residual, weight, state, state_indices, valid.int(), width, dilation)
    with pytest.raises(RuntimeError, match="valid must be 1-D"):
        tinyops.short_conv_verify(x, residual, weight, state, state_indices, valid.unsqueeze(0), width, dilation)
    with pytest.raises(RuntimeError, match="valid must be contiguous"):
        tinyops.short_conv_verify(
            x, residual, weight, state, state_indices, torch.ones(tokens, dtype=torch.bool)[::2], width, dilation
        )
    with pytest.raises(RuntimeError, match="intermediate must be 4-D"):
        tinyops.short_conv_verify(
            x, residual, weight, state, state_indices, valid, width, dilation,
            intermediate=inter.reshape(3, width, -1),
        )
    with pytest.raises(RuntimeError, match="intermediate rows"):
        tinyops.short_conv_verify(
            x, residual, weight, state, state_indices, valid, width, dilation,
            intermediate=inter[:1],
        )
    with pytest.raises(RuntimeError, match="intermediate width"):
        tinyops.short_conv_verify(
            x, residual, weight, state, state_indices, valid, width, dilation,
            intermediate=torch.randn(3, 2, channels, state_len),
        )
    with pytest.raises(RuntimeError, match="intermediate trailing shape"):
        tinyops.short_conv_verify(
            x, residual, weight, state, state_indices, valid, width, dilation,
            intermediate=torch.randn(3, width, channels, state_len + 1),
        )
    with pytest.raises(RuntimeError, match="intermediate dtype"):
        tinyops.short_conv_verify(
            x, residual, weight, state, state_indices, valid, width, dilation,
            intermediate=inter.half(),
        )
    with pytest.raises(RuntimeError, match="requires intermediate"):
        tinyops.short_conv_verify(
            x, residual, weight, state, state_indices, valid, width, dilation,
            intermediate_state_indices=state_indices,
        )
    with pytest.raises(RuntimeError, match="intermediate_state_indices must have requests"):
        tinyops.short_conv_verify(
            x, residual, weight, state, state_indices, valid, width, dilation,
            intermediate=inter, intermediate_state_indices=torch.tensor([0], dtype=torch.int64),
        )
    with pytest.raises(RuntimeError, match="unsupported activation"):
        tinyops.short_conv_verify(
            x, residual, weight, state, state_indices, valid, width, dilation, activation="relu"
        )
    with pytest.raises(RuntimeError, match="out of range"):
        tinyops.short_conv_verify(
            x, residual, weight, state, torch.tensor([1, 9]), valid, width, dilation
        )
    with pytest.raises(RuntimeError, match="out of range"):
        tinyops.short_conv_verify(
            x, residual, weight, state, state_indices, valid, width, dilation,
            intermediate=inter, intermediate_state_indices=torch.tensor([0, 5]),
        )


def test_short_conv_torch_ops_namespace():
    torch.manual_seed(10)
    state = torch.randn(4, 8, 9, dtype=torch.float32)
    state_indices = torch.tensor([1, 2], dtype=torch.int64)
    x = torch.randn(2, 8, dtype=torch.float32)
    state_before = state.clone()
    conv_input = torch.ops.tinyops.short_conv_state(state, state_indices, x)
    ref_input, _ = _ref_short_conv_state(state_before, state_indices, x)
    assert torch.equal(conv_input, ref_input)

    channels, kernel, dilation = 8, 4, 3
    state_len = (kernel - 1) * dilation
    state2 = torch.randn(4, channels, state_len, dtype=torch.float32)
    state2[0].zero_()
    xv = torch.randn(3, channels, dtype=torch.float32)
    weight = torch.randn(channels, 1, kernel, dtype=torch.float32)
    cu = torch.tensor([0, 3], dtype=torch.int64)
    req = torch.zeros(3, dtype=torch.int64)
    off = torch.arange(3, dtype=torch.int64)
    si = torch.tensor([1], dtype=torch.int64)
    state_before = state2.clone()
    out = torch.ops.tinyops.short_conv_varlen(
        xv, weight, state2, si, cu, req, off, dilation, "silu", None, None
    )
    ref_out, ref_state = _ref_short_conv_varlen(
        xv, weight, state_before, si, cu, req, off, dilation
    )
    torch.testing.assert_close(out, ref_out, **TOLERANCES[torch.float32])
    assert torch.equal(state2, ref_state)

    state3 = torch.randn(4, channels, state_len, dtype=torch.float32)
    state3[0].zero_()
    residual = torch.randn(6, channels, dtype=torch.float32)
    x3 = torch.randn(6, channels, dtype=torch.float32)
    valid = torch.ones(6, dtype=torch.bool)
    si3 = torch.tensor([1, 2], dtype=torch.int64)
    out3 = torch.ops.tinyops.short_conv_verify(
        x3, residual, weight, state3, si3, valid, 3, dilation, "silu", None, None
    )
    ref3, _ = _ref_short_conv_verify(x3, residual, weight, state3, si3, valid, 3, dilation)
    torch.testing.assert_close(out3, ref3, **TOLERANCES[torch.float32])


@requires_cuda
@pytest.mark.parametrize("op", ["state", "varlen", "verify"])
def test_short_conv_cuda_graph_capture_replay(op):
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    channels, kernel, dilation = 16, 4, 3
    state_len = (kernel - 1) * dilation
    torch.manual_seed(11)
    weight = torch.randn(channels, 1, kernel, device=device, dtype=dtype)
    if op == "state":
        state = torch.randn(4, channels, state_len, device=device, dtype=dtype)
        state[0].zero_()
        si = torch.tensor([1, 2], dtype=torch.int64, device=device)
        x = torch.randn(2, channels, device=device, dtype=dtype)

        def call():
            return tinyops.short_conv_state(state, si, x)
    elif op == "varlen":
        state = torch.randn(4, channels, state_len, device=device, dtype=dtype)
        state[0].zero_()
        si = torch.tensor([1, 2], dtype=torch.int64, device=device)
        cu = torch.tensor([0, 2, 5], dtype=torch.int64, device=device)
        req = torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64, device=device)
        off = torch.tensor([0, 1, 0, 1, 2], dtype=torch.int64, device=device)
        x = torch.randn(5, channels, device=device, dtype=dtype)

        def call():
            return tinyops.short_conv_varlen(x, weight, state, si, cu, req, off, dilation)
    else:
        state = torch.randn(4, channels, state_len, device=device, dtype=dtype)
        state[0].zero_()
        si = torch.tensor([1, 2], dtype=torch.int64, device=device)
        x = torch.randn(6, channels, device=device, dtype=dtype)
        residual = torch.randn(6, channels, device=device, dtype=dtype)
        valid = torch.tensor([True, False, True, True, False, True], device=device)
        inter = torch.zeros(3, 3, channels, state_len, device=device, dtype=dtype)

        def call():
            return tinyops.short_conv_verify(
                x, residual, weight, state, si, valid, 3, dilation, intermediate=inter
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

    for trial in range(2):
        state_snapshot = state.clone()
        if op == "state":
            ref_out, ref_state = _ref_short_conv_state(state_snapshot, si, x)
        elif op == "varlen":
            ref_out, ref_state = _ref_short_conv_varlen(
                x, weight, state_snapshot, si, cu, req, off, dilation
            )
        else:
            inter.copy_(torch.randn_like(inter))
            inter_snapshot = inter.clone()
            ref_out, ref_inter = _ref_short_conv_verify(
                x, residual, weight, state_snapshot, si, valid, 3, dilation, "silu", inter_snapshot
            )
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref_out, **TOLERANCES[dtype])
        if op == "verify":
            assert torch.equal(inter, ref_inter)
        else:
            assert torch.equal(state, ref_state)


@requires_cuda
def test_short_conv_non_default_stream():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.manual_seed(12)
    channels, kernel, dilation = 16, 4, 3
    state_len = (kernel - 1) * dilation
    state = torch.randn(4, channels, state_len, device=device, dtype=dtype)
    state[0].zero_()
    si = torch.tensor([1, 2], dtype=torch.int64, device=device)
    x = torch.randn(5, channels, device=device, dtype=dtype)
    weight = torch.randn(channels, 1, kernel, device=device, dtype=dtype)
    cu = torch.tensor([0, 2, 5], dtype=torch.int64, device=device)
    req = torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64, device=device)
    off = torch.tensor([0, 1, 0, 1, 2], dtype=torch.int64, device=device)
    residual = torch.randn(5, channels, device=device, dtype=dtype)
    valid = torch.ones(5, dtype=torch.bool, device=device)

    state_v = state.clone()
    state_s = state.clone()
    state_f = state.clone()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        out_state = tinyops.short_conv_state(state_s, si, x[:2].contiguous())
        out_v = tinyops.short_conv_varlen(
            x, weight, state_v, si, cu, req, off, dilation, stream=stream
        )
        out_f = tinyops.short_conv_verify(
            x[:4].contiguous(), residual[:4].contiguous(), weight, state_f, si, valid[:4], 2,
            dilation, stream=stream,
        )
    stream.synchronize()

    ref_s, ref_state_s = _ref_short_conv_state(state.clone(), si, x[:2].contiguous())
    ref_v, ref_state_v = _ref_short_conv_varlen(x, weight, state.clone(), si, cu, req, off, dilation)
    ref_f, _ = _ref_short_conv_verify(
        x[:4].contiguous(), residual[:4].contiguous(), weight, state.clone(), si, valid[:4], 2,
        dilation,
    )
    assert torch.equal(out_state, ref_s)
    assert torch.equal(state_s, ref_state_s)
    torch.testing.assert_close(out_v, ref_v, **TOLERANCES[dtype])
    assert torch.equal(state_v, ref_state_v)
    torch.testing.assert_close(out_f, ref_f, **TOLERANCES[dtype])


@requires_cuda
def test_short_conv_varlen_grid_stride_large():
    """tokens > 65535 exercises the grid-stride loop over tokens."""
    device = torch.device("cuda:0")
    dtype = torch.float32
    tokens, channels, kernel, dilation = 70_000, 4, 4, 3
    state_len = (kernel - 1) * dilation
    torch.manual_seed(13)
    x = torch.randn(tokens, channels, device=device, dtype=dtype)
    weight = torch.randn(channels, 1, kernel, device=device, dtype=dtype)
    state = torch.zeros(2, channels, state_len, device=device, dtype=dtype)
    si = torch.tensor([1], dtype=torch.int64, device=device)
    cu = torch.tensor([0, tokens], dtype=torch.int64, device=device)
    req = torch.zeros(tokens, dtype=torch.int64, device=device)
    off = torch.arange(tokens, dtype=torch.int64, device=device)

    out = tinyops.short_conv_varlen(x, weight, state, si, cu, req, off, dilation)
    # Compare a few windows against the torch reference (full python loop is slow).
    for start in [0, 1, 12, 5000, tokens - 40]:
        sl = slice(start, min(start + 20, tokens))
        # Build a small sub-problem with the same history (initial state is zero).
        st0 = torch.zeros_like(state)
        hist = x[max(0, start - state_len):start]
        if hist.shape[0] < state_len:
            pad = torch.zeros(state_len - hist.shape[0], channels, device=device, dtype=dtype)
            hist = torch.cat([pad, hist], dim=0)
        st0[1] = hist.t()
        local_len = sl.stop - start
        cu_l = torch.tensor([0, local_len], dtype=torch.int64, device=device)
        req_l = torch.zeros(local_len, dtype=torch.int64, device=device)
        off_l = torch.arange(local_len, dtype=torch.int64, device=device)
        ref_out, _ = _ref_short_conv_varlen(
            x[sl].contiguous(), weight, st0, si, cu_l, req_l, off_l, dilation
        )
        torch.testing.assert_close(out[sl], ref_out, **TOLERANCES[dtype])
