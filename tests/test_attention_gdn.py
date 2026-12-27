"""Tests for tinyops.attention_gdn against an fp32 recurrent reference."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOL = {
    torch.float32: dict(rtol=1e-4, atol=1e-4),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}
STATE_TOL = dict(rtol=5e-4, atol=5e-4)
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _gdn_reference(
    q,
    k,
    v,
    a,
    b,
    a_log,
    dt_bias,
    *,
    scale,
    use_qk_l2norm=True,
    l2norm_eps=1e-6,
    initial_state=None,
    cu_seqlens=None,
):
    """fp32 recurrent reference on CPU, matching the op's layout conventions."""
    qf = q.cpu().float()
    kf = k.cpu().float()
    vf = v.cpu().float()
    af = a.cpu().float()
    bf = b.cpu().float()
    a_log = a_log.cpu().float()
    dt_bias = dt_bias.cpu().float()
    out_dtype = q.dtype
    num_heads = qf.shape[-2]
    head_dim = qf.shape[-1]
    num_v_heads = vf.shape[-2]
    group = num_v_heads // num_heads
    qf = qf.repeat_interleave(group, dim=-2)
    kf = kf.repeat_interleave(group, dim=-2)
    if use_qk_l2norm:
        qf = qf * torch.rsqrt(qf.square().sum(-1, keepdim=True) + l2norm_eps)
        kf = kf * torch.rsqrt(kf.square().sum(-1, keepdim=True) + l2norm_eps)
    g = -a_log.exp() * F.softplus(af + dt_bias)
    beta = bf.sigmoid()
    if q.dim() == 4:
        batch, seq = qf.shape[:2]
        qf = qf.reshape(batch * seq, num_v_heads, head_dim)
        kf = kf.reshape(batch * seq, num_v_heads, head_dim)
        vf = vf.reshape(batch * seq, num_v_heads, head_dim)
        g = g.reshape(batch * seq, num_v_heads)
        beta = beta.reshape(batch * seq, num_v_heads)
        offsets = list(range(0, (batch + 1) * seq, seq))
    else:
        offsets = cu_seqlens.cpu().tolist()
    num_seq = len(offsets) - 1
    state = (
        initial_state.cpu().float().clone()
        if initial_state is not None
        else torch.zeros(num_seq, num_v_heads, head_dim, head_dim)
    )
    out = torch.empty_like(vf)
    for bi, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        for t in range(start, end):
            state[bi] *= g[t].exp()[:, None, None]
            memory = torch.einsum("hvk,hk->hv", state[bi], kf[t])
            delta = (vf[t] - memory) * beta[t, :, None]
            state[bi] += delta[:, :, None] * kf[t, :, None, :]
            out[t] = torch.einsum("hvk,hk->hv", state[bi], qf[t]) * scale
    out = out.reshape(q.shape[:-2] + (num_v_heads, head_dim)).to(out_dtype)
    return out, state


def _make_inputs(shape, num_heads, num_v_heads, head_dim, dtype, device, *, seed=0):
    torch.manual_seed(seed)
    q = torch.randn((*shape, num_heads, head_dim), device=device, dtype=torch.float32).to(dtype)
    k = torch.randn_like(q, dtype=torch.float32).to(dtype)
    v = torch.randn((*shape, num_v_heads, head_dim), device=device, dtype=torch.float32).to(dtype)
    a = torch.randn((*shape, num_v_heads), device=device, dtype=torch.float32).to(dtype)
    b = torch.randn((*shape, num_v_heads), device=device, dtype=torch.float32).to(dtype)
    a_log = torch.randn(num_v_heads, device=device, dtype=torch.float32) * 0.5
    dt_bias = torch.randn(num_v_heads, device=device, dtype=torch.float32).to(dtype)
    return q, k, v, a, b, a_log, dt_bias


# --------------------------------------------------------------------------- #
# Padded prefill
# --------------------------------------------------------------------------- #
PADDED_CONFIGS = [
    # (batch, seq, num_heads, num_v_heads, head_dim)
    (2, 5, 2, 2, 8),
    (1, 1, 2, 4, 16),
    (2, 33, 2, 4, 16),
    (1, 65, 2, 2, 32),
    (2, 7, 1, 1, 4),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("config", PADDED_CONFIGS, ids=str)
def test_attention_gdn_padded(device, dtype, config):
    batch, seq, num_heads, num_v_heads, head_dim = config
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (batch, seq), num_heads, num_v_heads, head_dim, dtype, device
    )
    initial_state = (
        torch.randn(batch, num_v_heads, head_dim, head_dim, device=device) * 0.05
    )
    initial_state_before = initial_state.clone()
    output_state = torch.empty_like(initial_state)
    scale = 1.0 / math.sqrt(head_dim)

    out, final_state = tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias,
        initial_state=initial_state,
        output_state=output_state,
    )

    ref_out, ref_state = _gdn_reference(
        q, k, v, a, b, a_log, dt_bias,
        scale=scale,
        initial_state=initial_state_before,
    )
    assert out.shape == v.shape and out.dtype == v.dtype and out.device == v.device
    assert out.is_contiguous()
    assert final_state is output_state
    torch.testing.assert_close(out.cpu(), ref_out, **TOL[dtype])
    torch.testing.assert_close(output_state.cpu(), ref_state, **STATE_TOL)
    # initial_state is left untouched when a separate output_state is provided.
    torch.testing.assert_close(initial_state, initial_state_before, rtol=0, atol=0)


# --------------------------------------------------------------------------- #
# Ragged prefill
# --------------------------------------------------------------------------- #
RAGGED_CONFIGS = [
    ([3, 2], 2, 2, 16),
    ([1, 0, 4], 2, 4, 16),
    ([64, 3, 17], 2, 2, 32),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("lengths,num_heads,num_v_heads,head_dim", RAGGED_CONFIGS, ids=str)
def test_attention_gdn_ragged(device, dtype, lengths, num_heads, num_v_heads, head_dim):
    total = sum(lengths)
    batch = len(lengths)
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (total,), num_heads, num_v_heads, head_dim, dtype, device
    )
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device=device)
    initial_state = (
        torch.randn(batch, num_v_heads, head_dim, head_dim, device=device) * 0.05
    )
    output_state = torch.empty_like(initial_state)
    scale = 1.0 / math.sqrt(head_dim)

    out, final_state = tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias,
        cu_seqlens=cu_seqlens,
        initial_state=initial_state,
        output_state=output_state,
    )

    ref_out, ref_state = _gdn_reference(
        q, k, v, a, b, a_log, dt_bias,
        scale=scale,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
    )
    assert out.shape == v.shape and out.dtype == v.dtype
    assert final_state is output_state
    torch.testing.assert_close(out.cpu(), ref_out, **TOL[dtype])
    torch.testing.assert_close(output_state.cpu(), ref_state, **STATE_TOL)


# --------------------------------------------------------------------------- #
# Decode: in-place state, separate output state, and state pool
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_gdn_decode_inplace_state(device, dtype):
    batch, num_heads, num_v_heads, head_dim = 3, 2, 4, 16
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (batch, 1), num_heads, num_v_heads, head_dim, dtype, device
    )
    state = torch.randn(batch, num_v_heads, head_dim, head_dim, device=device) * 0.05
    state_before = state.clone()
    scale = 1.0 / math.sqrt(head_dim)

    out, final_state = tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias, initial_state=state
    )

    ref_out, ref_state = _gdn_reference(
        q, k, v, a, b, a_log, dt_bias, scale=scale, initial_state=state_before
    )
    assert final_state is state
    torch.testing.assert_close(out.cpu(), ref_out, **TOL[dtype])
    torch.testing.assert_close(state.cpu(), ref_state, **STATE_TOL)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_gdn_decode_state_pool(device, dtype):
    batch, num_heads, num_v_heads, head_dim = 3, 2, 4, 16
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (batch, 1), num_heads, num_v_heads, head_dim, dtype, device
    )
    pool = torch.randn(6, num_v_heads, head_dim, head_dim, device=device) * 0.05
    pool_before = pool.clone()
    state_indices = torch.tensor([4, -1, 1], dtype=torch.int32, device=device)
    output_state_indices = torch.tensor([2, -1, 1], dtype=torch.int32, device=device)
    scale = 1.0 / math.sqrt(head_dim)

    out, final_state = tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias,
        initial_state=pool,
        state_indices=state_indices,
        output_state_indices=output_state_indices,
    )

    assert final_state is pool
    assert torch.all(out[1] == 0)
    for batch_idx, (in_slot, out_slot) in ((0, (4, 2)), (2, (1, 1))):
        ref_out, ref_state = _gdn_reference(
            q[batch_idx : batch_idx + 1],
            k[batch_idx : batch_idx + 1],
            v[batch_idx : batch_idx + 1],
            a[batch_idx : batch_idx + 1],
            b[batch_idx : batch_idx + 1],
            a_log,
            dt_bias,
            scale=scale,
            initial_state=pool_before[in_slot : in_slot + 1],
        )
        torch.testing.assert_close(out[batch_idx].cpu(), ref_out[0], **TOL[dtype])
        torch.testing.assert_close(pool[out_slot].cpu(), ref_state[0], **STATE_TOL)
    for untouched in (0, 3, 4, 5):
        torch.testing.assert_close(pool[untouched], pool_before[untouched], rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_gdn_decode_pool_default_output_indices(device, dtype):
    batch, num_heads, num_v_heads, head_dim = 2, 1, 2, 8
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (batch, 1), num_heads, num_v_heads, head_dim, dtype, device
    )
    pool = torch.randn(4, num_v_heads, head_dim, head_dim, device=device) * 0.05
    pool_before = pool.clone()
    state_indices = torch.tensor([3, 0], dtype=torch.int32, device=device)
    scale = 1.0 / math.sqrt(head_dim)

    out, _ = tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias,
        initial_state=pool,
        state_indices=state_indices,
    )

    for batch_idx, slot in ((0, 3), (1, 0)):
        ref_out, ref_state = _gdn_reference(
            q[batch_idx : batch_idx + 1],
            k[batch_idx : batch_idx + 1],
            v[batch_idx : batch_idx + 1],
            a[batch_idx : batch_idx + 1],
            b[batch_idx : batch_idx + 1],
            a_log,
            dt_bias,
            scale=scale,
            initial_state=pool_before[slot : slot + 1],
        )
        torch.testing.assert_close(out[batch_idx].cpu(), ref_out[0], **TOL[dtype])
        torch.testing.assert_close(pool[slot].cpu(), ref_state[0], **STATE_TOL)
    torch.testing.assert_close(pool[1], pool_before[1], rtol=0, atol=0)
    torch.testing.assert_close(pool[2], pool_before[2], rtol=0, atol=0)


# --------------------------------------------------------------------------- #
# State output combinations
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_gdn_output_state_without_initial(device, dtype):
    batch, seq, num_heads, num_v_heads, head_dim = 2, 6, 2, 2, 8
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (batch, seq), num_heads, num_v_heads, head_dim, dtype, device
    )
    output_state = torch.full(
        (batch, num_v_heads, head_dim, head_dim), float("nan"), device=device
    )
    scale = 1.0 / math.sqrt(head_dim)

    out, final_state = tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias, output_state=output_state
    )

    ref_out, ref_state = _gdn_reference(q, k, v, a, b, a_log, dt_bias, scale=scale)
    assert final_state is output_state
    torch.testing.assert_close(out.cpu(), ref_out, **TOL[dtype])
    torch.testing.assert_close(output_state.cpu(), ref_state, **STATE_TOL)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_gdn_no_state(device, dtype):
    batch, seq, num_heads, num_v_heads, head_dim = 1, 9, 2, 2, 16
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (batch, seq), num_heads, num_v_heads, head_dim, dtype, device
    )
    scale = 1.0 / math.sqrt(head_dim)

    out, final_state = tinyops.attention_gdn(q, k, v, a, b, a_log, dt_bias)

    ref_out, _ = _gdn_reference(q, k, v, a, b, a_log, dt_bias, scale=scale)
    assert final_state is None
    torch.testing.assert_close(out.cpu(), ref_out, **TOL[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_gdn_l2norm_disabled(device, dtype):
    batch, seq, num_heads, num_v_heads, head_dim = 2, 7, 2, 2, 16
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (batch, seq), num_heads, num_v_heads, head_dim, dtype, device
    )
    scale = 1.0 / math.sqrt(head_dim)

    out, _ = tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias, use_qk_l2norm=False
    )

    ref_out, _ = _gdn_reference(
        q, k, v, a, b, a_log, dt_bias, scale=scale, use_qk_l2norm=False
    )
    torch.testing.assert_close(out.cpu(), ref_out, **TOL[dtype])


def test_attention_gdn_default_scale_and_l2norm_eps():
    batch, seq, num_heads, num_v_heads, head_dim = 1, 5, 2, 2, 8
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (batch, seq), num_heads, num_v_heads, head_dim, torch.float32, "cpu"
    )
    default_out, _ = tinyops.attention_gdn(q, k, v, a, b, a_log, dt_bias)
    explicit_out, _ = tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias, scale=1.0 / math.sqrt(head_dim)
    )
    torch.testing.assert_close(default_out, explicit_out, rtol=0, atol=0)

    eps_out, _ = tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias, l2norm_eps=1e-2
    )
    ref_out, _ = _gdn_reference(
        q, k, v, a, b, a_log, dt_bias,
        scale=1.0 / math.sqrt(head_dim),
        l2norm_eps=1e-2,
    )
    torch.testing.assert_close(eps_out, ref_out, **TOL[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_attention_gdn_int64_indices(device):
    # int64 cu_seqlens for ragged prefill.
    lengths = [3, 2]
    total = sum(lengths)
    num_heads, num_v_heads, head_dim = 2, 2, 8
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (total,), num_heads, num_v_heads, head_dim, torch.float32, device
    )
    cu_seqlens = torch.tensor([0, 3, 5], dtype=torch.int64, device=device)
    out, _ = tinyops.attention_gdn(q, k, v, a, b, a_log, dt_bias, cu_seqlens=cu_seqlens)
    ref_out, _ = _gdn_reference(
        q, k, v, a, b, a_log, dt_bias,
        scale=1.0 / math.sqrt(head_dim),
        cu_seqlens=cu_seqlens,
    )
    torch.testing.assert_close(out.cpu(), ref_out, **TOL[torch.float32])

    # int64 state indices for decode pool.
    batch = 2
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (batch, 1), num_heads, num_v_heads, head_dim, torch.float32, device
    )
    pool = torch.randn(4, num_v_heads, head_dim, head_dim, device=device) * 0.05
    pool_before = pool.clone()
    state_indices = torch.tensor([2, -1], dtype=torch.int64, device=device)
    output_indices = torch.tensor([0, -1], dtype=torch.int64, device=device)
    out, _ = tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias,
        initial_state=pool,
        state_indices=state_indices,
        output_state_indices=output_indices,
    )
    ref_out, ref_state = _gdn_reference(
        q[:1], k[:1], v[:1], a[:1], b[:1], a_log, dt_bias,
        scale=1.0 / math.sqrt(head_dim),
        initial_state=pool_before[2:3],
    )
    assert torch.all(out[1] == 0)
    torch.testing.assert_close(out[:1].cpu(), ref_out, **TOL[torch.float32])
    torch.testing.assert_close(pool[0].cpu(), ref_state[0], **STATE_TOL)


# --------------------------------------------------------------------------- #
# Empty inputs and causality
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
def test_attention_gdn_empty_seq_copies_state(device):
    batch, num_heads, num_v_heads, head_dim = 2, 2, 2, 8
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (batch, 0), num_heads, num_v_heads, head_dim, torch.float32, device
    )
    initial_state = torch.randn(batch, num_v_heads, head_dim, head_dim, device=device)
    output_state = torch.empty_like(initial_state)

    out, final_state = tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias,
        initial_state=initial_state,
        output_state=output_state,
    )

    assert out.shape == (batch, 0, num_v_heads, head_dim)
    assert final_state is output_state
    torch.testing.assert_close(output_state, initial_state, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_attention_gdn_empty_ragged_tokens(device):
    num_heads, num_v_heads, head_dim = 2, 2, 8
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (0,), num_heads, num_v_heads, head_dim, torch.float32, device
    )
    cu_seqlens = torch.tensor([0, 0, 0], dtype=torch.int32, device=device)
    output_state = torch.full(
        (2, num_v_heads, head_dim, head_dim), float("nan"), device=device
    )

    out, final_state = tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias,
        cu_seqlens=cu_seqlens,
        output_state=output_state,
    )

    assert out.shape == (0, num_v_heads, head_dim)
    assert final_state is output_state
    torch.testing.assert_close(output_state, torch.zeros_like(output_state), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_attention_gdn_empty_batch(device):
    num_heads, num_v_heads, head_dim = 2, 2, 8
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (0, 4), num_heads, num_v_heads, head_dim, torch.float32, device
    )
    out, final_state = tinyops.attention_gdn(q, k, v, a, b, a_log, dt_bias)
    assert out.shape == (0, 4, num_v_heads, head_dim)
    assert final_state is None


@pytest.mark.parametrize("device", DEVICES)
def test_attention_gdn_is_causal(device):
    batch, seq, num_heads, num_v_heads, head_dim = 1, 8, 2, 2, 8
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (batch, seq), num_heads, num_v_heads, head_dim, torch.float32, device
    )
    base_out, _ = tinyops.attention_gdn(q, k, v, a, b, a_log, dt_bias)

    future_q = q.clone()
    future_k = k.clone()
    future_v = v.clone()
    future_q[:, 5:] = torch.randn_like(future_q[:, 5:]) * 3.0
    future_k[:, 5:] = torch.randn_like(future_k[:, 5:]) * 3.0
    future_v[:, 5:] = torch.randn_like(future_v[:, 5:]) * 3.0
    pert_out, _ = tinyops.attention_gdn(
        future_q, future_k, future_v, a, b, a_log, dt_bias
    )
    torch.testing.assert_close(pert_out[:, :5], base_out[:, :5], rtol=0, atol=0)


# --------------------------------------------------------------------------- #
# Validation and namespace
# --------------------------------------------------------------------------- #
def test_attention_gdn_rejects_bad_inputs():
    batch, seq, num_heads, num_v_heads, head_dim = 2, 5, 2, 4, 8
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (batch, seq), num_heads, num_v_heads, head_dim, torch.float32, "cpu"
    )
    state = torch.zeros(batch, num_v_heads, head_dim, head_dim)

    with pytest.raises(RuntimeError, match="q must be 3-D"):
        tinyops.attention_gdn(q[0, 0], k[0, 0], v[0, 0], a[0, 0], b[0, 0], a_log, dt_bias)
    with pytest.raises(RuntimeError, match="k must have the same shape as q"):
        tinyops.attention_gdn(q, k[:, :4], v, a, b, a_log, dt_bias)
    with pytest.raises(RuntimeError, match="v must have the same rank as q"):
        tinyops.attention_gdn(q, k, v[0], a, b, a_log, dt_bias)
    with pytest.raises(RuntimeError, match="v head dim"):
        tinyops.attention_gdn(q, k, v[..., :4], a, b, a_log, dt_bias)
    q_three = torch.randn(batch, seq, 3, head_dim)
    k_three = torch.randn(batch, seq, 3, head_dim)
    with pytest.raises(RuntimeError, match="must be a multiple"):
        tinyops.attention_gdn(
            q_three,
            k_three,
            v,
            a,
            b,
            a_log,
            dt_bias,
        )
    q_big, k_big, v_big, a_big, b_big, a_log_big, dt_bias_big = _make_inputs(
        (1, 1), 1, 1, 512, torch.float32, "cpu"
    )
    with pytest.raises(RuntimeError, match="head_dim must be <= 256"):
        tinyops.attention_gdn(
            q_big, k_big, v_big, a_big, b_big, a_log_big, dt_bias_big
        )
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.attention_gdn(q.int(), k.int(), v.int(), a.int(), b.int(), a_log, dt_bias)
    with pytest.raises(RuntimeError, match="must share the same dtype"):
        tinyops.attention_gdn(q, k.double(), v, a, b, a_log, dt_bias)
    with pytest.raises(RuntimeError, match="a_log must be float32"):
        tinyops.attention_gdn(q, k, v, a, b, a_log.half(), dt_bias)
    with pytest.raises(RuntimeError, match="dt_bias must be float32, float16 or bfloat16"):
        tinyops.attention_gdn(q, k, v, a, b, a_log, dt_bias.int())
    with pytest.raises(RuntimeError, match="a and b must have shape"):
        tinyops.attention_gdn(
            q, k, v, torch.randn(batch, seq, num_v_heads - 1), b, a_log, dt_bias
        )
    with pytest.raises(RuntimeError, match="a_log must have shape"):
        tinyops.attention_gdn(q, k, v, a, b, a_log[:1], dt_bias)
    with pytest.raises(RuntimeError, match="dt_bias must have shape"):
        tinyops.attention_gdn(q, k, v, a, b, a_log, dt_bias[:1])
    q_nc = torch.randn(batch, seq, num_heads, head_dim * 2)[..., ::2]
    assert not q_nc.is_contiguous()
    with pytest.raises(RuntimeError, match="q must be contiguous"):
        tinyops.attention_gdn(q_nc, k, v, a, b, a_log, dt_bias)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.attention_gdn(q, k.to("cuda:0"), v, a, b, a_log, dt_bias)

    # Ragged / cu_seqlens validation.
    q3, k3, v3, a3, b3, _, _ = _make_inputs(
        (5,), num_heads, num_v_heads, head_dim, torch.float32, "cpu"
    )
    with pytest.raises(RuntimeError, match="3-D \\(ragged\\) inputs require cu_seqlens"):
        tinyops.attention_gdn(q3, k3, v3, a3, b3, a_log, dt_bias)
    with pytest.raises(RuntimeError, match="must not pass cu_seqlens"):
        tinyops.attention_gdn(
            q, k, v, a, b, a_log, dt_bias,
            cu_seqlens=torch.tensor([0, seq, 2 * seq], dtype=torch.int32),
        )
    with pytest.raises(RuntimeError, match="cu_seqlens must be a 1-D tensor"):
        tinyops.attention_gdn(
            q3, k3, v3, a3, b3, a_log, dt_bias,
            cu_seqlens=torch.tensor([[0, 5]], dtype=torch.int32),
        )
    with pytest.raises(RuntimeError, match="cu_seqlens must be int32 or int64"):
        tinyops.attention_gdn(
            q3, k3, v3, a3, b3, a_log, dt_bias,
            cu_seqlens=torch.tensor([0.0, 5.0]),
        )
    with pytest.raises(RuntimeError, match="cu_seqlens must be contiguous"):
        cu_nc = torch.tensor([0, 2, 5], dtype=torch.int32)[::2]
        assert not cu_nc.is_contiguous()
        tinyops.attention_gdn(q3, k3, v3, a3, b3, a_log, dt_bias, cu_seqlens=cu_nc)

    # State validation.
    with pytest.raises(RuntimeError, match="initial_state must be float32"):
        tinyops.attention_gdn(
            q, k, v, a, b, a_log, dt_bias, initial_state=state.half()
        )
    with pytest.raises(RuntimeError, match="initial_state must have shape"):
        tinyops.attention_gdn(
            q, k, v, a, b, a_log, dt_bias,
            initial_state=torch.zeros(batch, num_v_heads, head_dim, head_dim * 2),
        )
    with pytest.raises(RuntimeError, match="initial_state must have 2 rows"):
        tinyops.attention_gdn(
            q, k, v, a, b, a_log, dt_bias,
            initial_state=torch.zeros(batch + 1, num_v_heads, head_dim, head_dim),
        )
    with pytest.raises(RuntimeError, match="output_state must have 2 rows"):
        tinyops.attention_gdn(
            q, k, v, a, b, a_log, dt_bias,
            output_state=torch.zeros(batch + 1, num_v_heads, head_dim, head_dim),
        )
    with pytest.raises(RuntimeError, match="initial_state must be contiguous"):
        state_nc = torch.zeros(batch, num_v_heads, head_dim, head_dim * 2)[..., ::2]
        tinyops.attention_gdn(q, k, v, a, b, a_log, dt_bias, initial_state=state_nc)

    # Decode state-pool validation.
    qd, kd, vd, ad, bd, _, _ = _make_inputs(
        (batch, 1), num_heads, num_v_heads, head_dim, torch.float32, "cpu"
    )
    idx = torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="state_indices is only supported for decode"):
        tinyops.attention_gdn(
            q, k, v, a, b, a_log, dt_bias,
            initial_state=state, state_indices=idx,
        )
    with pytest.raises(RuntimeError, match="state_indices requires initial_state"):
        tinyops.attention_gdn(
            qd, kd, vd, ad, bd, a_log, dt_bias, state_indices=idx
        )
    with pytest.raises(RuntimeError, match="output_state must be None"):
        tinyops.attention_gdn(
            qd, kd, vd, ad, bd, a_log, dt_bias,
            initial_state=state, output_state=torch.zeros_like(state),
            state_indices=idx,
        )
    with pytest.raises(RuntimeError, match="state_indices must have shape"):
        tinyops.attention_gdn(
            qd, kd, vd, ad, bd, a_log, dt_bias,
            initial_state=state, state_indices=torch.tensor([0], dtype=torch.int32),
        )
    with pytest.raises(RuntimeError, match="state_indices must be int32 or int64"):
        tinyops.attention_gdn(
            qd, kd, vd, ad, bd, a_log, dt_bias,
            initial_state=state, state_indices=idx.float(),
        )
    with pytest.raises(RuntimeError, match="output_state_indices requires state_indices"):
        tinyops.attention_gdn(
            qd, kd, vd, ad, bd, a_log, dt_bias,
            initial_state=state, output_state_indices=idx,
        )
    with pytest.raises(RuntimeError, match="output_state_indices must have shape"):
        tinyops.attention_gdn(
            qd, kd, vd, ad, bd, a_log, dt_bias,
            initial_state=state, state_indices=idx,
            output_state_indices=torch.tensor([0], dtype=torch.int32),
        )
    with pytest.raises(RuntimeError, match="output_state_indices must be int32 or int64"):
        tinyops.attention_gdn(
            qd, kd, vd, ad, bd, a_log, dt_bias,
            initial_state=state, state_indices=idx,
            output_state_indices=idx.float(),
        )


def test_torch_ops_namespace():
    batch, seq, num_heads, num_v_heads, head_dim = 1, 4, 2, 2, 8
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (batch, seq), num_heads, num_v_heads, head_dim, torch.float32, "cpu"
    )
    results = torch.ops.tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias,
        1.0 / math.sqrt(head_dim), True, 1e-6,
        None, None, None, None, None,
    )
    assert len(results) == 1
    ref_out, _ = _gdn_reference(
        q, k, v, a, b, a_log, dt_bias, scale=1.0 / math.sqrt(head_dim)
    )
    torch.testing.assert_close(results[0], ref_out, **TOL[torch.float32])


# --------------------------------------------------------------------------- #
# CUDA Graph and non-default stream
# --------------------------------------------------------------------------- #
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_attention_gdn_cuda_graph_prefill(dtype):
    device = torch.device("cuda:0")
    batch, seq, num_heads, num_v_heads, head_dim = 1, 16, 2, 4, 32
    static = list(
        _make_inputs((batch, seq), num_heads, num_v_heads, head_dim, dtype, device, seed=1)
    )
    initial_state = (
        torch.randn(batch, num_v_heads, head_dim, head_dim, device=device) * 0.05
    )
    output_state = torch.zeros_like(initial_state)
    scale = 1.0 / math.sqrt(head_dim)

    def forward():
        return tinyops.attention_gdn(
            *static, initial_state=initial_state, output_state=output_state
        )

    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            forward()
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, _ = forward()

    for seed in (2, 3):
        fresh = _make_inputs(
            (batch, seq), num_heads, num_v_heads, head_dim, dtype, device, seed=seed
        )
        for dst, src in zip(static, fresh):
            dst.copy_(src)
        graph.replay()
        ref_out, ref_state = _gdn_reference(
            *static, scale=scale, initial_state=initial_state
        )
        torch.testing.assert_close(out.cpu(), ref_out, **TOL[dtype])
        torch.testing.assert_close(output_state.cpu(), ref_state, **STATE_TOL)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_attention_gdn_cuda_graph_decode_pool(dtype):
    device = torch.device("cuda:0")
    batch, num_heads, num_v_heads, head_dim = 2, 2, 2, 16
    static = list(
        _make_inputs((batch, 1), num_heads, num_v_heads, head_dim, dtype, device, seed=5)
    )
    pool = torch.randn(4, num_v_heads, head_dim, head_dim, device=device) * 0.05
    state_indices = torch.tensor([2, 0], dtype=torch.int32, device=device)
    scale = 1.0 / math.sqrt(head_dim)

    def forward():
        return tinyops.attention_gdn(
            *static, initial_state=pool, state_indices=state_indices
        )

    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            forward()
    torch.cuda.current_stream(device).wait_stream(side_stream)

    # Reset the pool before capture so replays start from a known state.
    pool.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, _ = forward()

    ref_pool = torch.zeros(pool.shape, dtype=pool.dtype)
    idx_cpu = state_indices.cpu()
    for seed in (6, 7):
        fresh = _make_inputs(
            (batch, 1), num_heads, num_v_heads, head_dim, dtype, device, seed=seed
        )
        for dst, src in zip(static, fresh):
            dst.copy_(src)
        graph.replay()
        torch.cuda.synchronize()
        ref_out, ref_state = _gdn_reference(
            *static, scale=scale, initial_state=ref_pool[idx_cpu]
        )
        ref_pool[idx_cpu] = ref_state
        torch.testing.assert_close(out.cpu(), ref_out, **TOL[dtype])
        torch.testing.assert_close(pool.cpu(), ref_pool, **STATE_TOL)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_gdn_non_default_stream(dtype):
    device = torch.device("cuda:0")
    batch, seq, num_heads, num_v_heads, head_dim = 2, 24, 2, 4, 32
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (batch, seq), num_heads, num_v_heads, head_dim, dtype, device
    )
    initial_state = (
        torch.randn(batch, num_v_heads, head_dim, head_dim, device=device) * 0.05
    )
    output_state = torch.empty_like(initial_state)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        out, _ = tinyops.attention_gdn(
            q, k, v, a, b, a_log, dt_bias,
            initial_state=initial_state,
            output_state=output_state,
        )
    stream.synchronize()

    ref_out, ref_state = _gdn_reference(
        q, k, v, a, b, a_log, dt_bias,
        scale=1.0 / math.sqrt(head_dim),
        initial_state=initial_state,
    )
    torch.testing.assert_close(out.cpu(), ref_out, **TOL[dtype])
    torch.testing.assert_close(output_state.cpu(), ref_state, **STATE_TOL)


@requires_cuda
@pytest.mark.parametrize("head_dim", [32, 64, 128])
def test_attention_gdn_chunked_prefill_opt_in(monkeypatch, head_dim):
    device = torch.device("cuda:0")
    batch, seq, num_heads, num_v_heads = 1, 96, 2, 4
    q, k, v, a, b, a_log, dt_bias = _make_inputs(
        (batch, seq), num_heads, num_v_heads, head_dim, torch.float32, device
    )
    initial_state = (
        torch.randn(batch, num_v_heads, head_dim, head_dim, device=device) * 0.05
    )
    state_default = torch.empty_like(initial_state)
    out_default, _ = tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias,
        initial_state=initial_state,
        output_state=state_default,
    )
    monkeypatch.setenv("TINYOPS_GDN_CHUNKED_PREFILL", "1")
    state_chunked = torch.empty_like(initial_state)
    out_chunked, _ = tinyops.attention_gdn(
        q, k, v, a, b, a_log, dt_bias,
        initial_state=initial_state,
        output_state=state_chunked,
    )
    ref_out, ref_state = _gdn_reference(
        q, k, v, a, b, a_log, dt_bias,
        scale=1.0 / math.sqrt(head_dim),
        initial_state=initial_state,
    )
    torch.testing.assert_close(out_chunked.cpu(), ref_out, **TOL[torch.float32])
    torch.testing.assert_close(state_chunked.cpu(), ref_state, **STATE_TOL)
    torch.testing.assert_close(out_chunked, out_default, **TOL[torch.float32])
    torch.testing.assert_close(state_chunked, state_default, **STATE_TOL)
