from __future__ import annotations

import math

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: dict(rtol=1e-5, atol=1e-5),
    torch.float16: dict(rtol=3e-3, atol=3e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=2e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _exp2_weights(s, m):
    """exp2(s - m) with -inf inputs mapped to 0 (avoids -inf - (-inf) NaN)."""
    w = torch.where(torch.isfinite(s), torch.exp2(s - m), torch.zeros_like(s))
    return torch.where(torch.isfinite(m), w, torch.zeros_like(w))


def _ref_merge(v_a, s_a, v_b, s_b):
    dtype = v_a.dtype
    va = v_a.float()
    vb = v_b.float()
    sa = s_a.float()
    sb = s_b.float()
    m = torch.maximum(sa, sb)
    ea = _exp2_weights(sa, m)
    eb = _exp2_weights(sb, m)
    denom = ea + eb
    inv = torch.where(denom > 0, 1.0 / denom, torch.zeros_like(denom))
    v_out = ((va * ea.unsqueeze(-1) + vb * eb.unsqueeze(-1)) * inv.unsqueeze(-1)).to(dtype)
    s_out = torch.where(denom > 0, m + torch.log2(denom.clamp_min(1e-30)), torch.full_like(m, -math.inf))
    return v_out, s_out


def _ref_merge_many(v, s):
    """Iterative online merge over K states along dim 1."""
    dtype = v.dtype
    rows, k, heads, dim = v.shape
    acc = torch.zeros(rows, heads, dim, dtype=torch.float32, device=v.device)
    m = torch.full((rows, heads), -math.inf, dtype=torch.float32, device=v.device)
    denom = torch.zeros(rows, heads, dtype=torch.float32, device=v.device)
    for i in range(k):
        s_k = s[:, i].float()
        m_new = torch.maximum(m, s_k)
        ea = _exp2_weights(m, m_new)
        eb = _exp2_weights(s_k, m_new)
        acc = acc * ea.unsqueeze(-1) + v[:, i].float() * eb.unsqueeze(-1)
        denom = denom * ea + eb
        m = m_new
    inv = torch.where(denom > 0, 1.0 / denom, torch.zeros_like(denom))
    v_out = (acc * inv.unsqueeze(-1)).to(dtype)
    s_out = torch.where(denom > 0, m + torch.log2(denom.clamp_min(1e-30)), torch.full_like(m, -math.inf))
    return v_out, s_out


# --------------------------------------------------------------------------- #
# merge_state
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(4, 2, 16), (1, 3, 32), (7, 4, 8)])
def test_merge_state(device, dtype, shape):
    torch.manual_seed(0)
    rows, heads, dim = shape
    v_a = torch.randn(rows, heads, dim, device=device, dtype=dtype)
    v_b = torch.randn(rows, heads, dim, device=device, dtype=dtype)
    s_a = torch.randn(rows, heads, device=device, dtype=torch.float32) * 3.0
    s_b = torch.randn(rows, heads, device=device, dtype=torch.float32) * 3.0
    v_out, s_out = tinyops.merge_state(v_a, s_a, v_b, s_b)
    v_ref, s_ref = _ref_merge(v_a, s_a, v_b, s_b)
    assert v_out.shape == v_a.shape and v_out.dtype == dtype
    assert s_out.shape == s_a.shape and s_out.dtype == torch.float32
    torch.testing.assert_close(v_out, v_ref, **TOLERANCES[dtype])
    torch.testing.assert_close(s_out, s_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_merge_state_inf_and_extreme_scales(device, dtype):
    torch.manual_seed(1)
    rows, heads, dim = 8, 2, 8
    v_a = torch.randn(rows, heads, dim, device=device, dtype=dtype)
    v_b = torch.randn(rows, heads, dim, device=device, dtype=dtype)
    s_a = torch.randn(rows, heads, device=device, dtype=torch.float32)
    s_b = torch.randn(rows, heads, device=device, dtype=torch.float32)
    # row 0: both -inf, row 1: only a is -inf, row 2: only b is -inf
    s_a[0] = -math.inf
    s_b[0] = -math.inf
    s_a[1] = -math.inf
    s_b[2] = -math.inf
    # rows 3..5: large scale differences (one side dominates)
    s_a[3] = 120.0
    s_b[3] = -120.0
    s_a[4] = -120.0
    s_b[4] = 120.0
    s_a[5] = 5.0
    s_b[5] = 5.0
    # rows 6..7: equal / tiny differences
    s_a[6] = 0.0
    s_b[6] = 0.0
    s_a[7] = 1.0
    s_b[7] = 1.0 + 1e-6

    v_out, s_out = tinyops.merge_state(v_a, s_a, v_b, s_b)
    v_ref, s_ref = _ref_merge(v_a, s_a, v_b, s_b)
    assert torch.isfinite(v_out).all()
    torch.testing.assert_close(v_out, v_ref, **TOLERANCES[dtype])
    torch.testing.assert_close(s_out, s_ref, rtol=1e-5, atol=1e-5)
    # both -inf -> zero vector and -inf score
    assert torch.all(v_out[0] == 0)
    assert torch.isneginf(s_out[0]).all()
    # one side -inf -> the other side is returned
    torch.testing.assert_close(v_out[1], v_b[1], rtol=0, atol=0)
    torch.testing.assert_close(s_out[1], s_b[1], rtol=0, atol=0)
    torch.testing.assert_close(v_out[2], v_a[2], rtol=0, atol=0)
    torch.testing.assert_close(s_out[2], s_a[2], rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_merge_state_empty_rows(device, dtype):
    v_a = torch.empty(0, 2, 8, device=device, dtype=dtype)
    v_b = torch.empty(0, 2, 8, device=device, dtype=dtype)
    s_a = torch.empty(0, 2, device=device, dtype=torch.float32)
    s_b = torch.empty(0, 2, device=device, dtype=torch.float32)
    v_out, s_out = tinyops.merge_state(v_a, s_a, v_b, s_b)
    assert v_out.shape == (0, 2, 8) and v_out.dtype == dtype
    assert s_out.shape == (0, 2) and s_out.dtype == torch.float32


def test_merge_state_validation():
    v_a = torch.randn(2, 2, 8)
    v_b = torch.randn(2, 2, 8)
    s_a = torch.randn(2, 2)
    s_b = torch.randn(2, 2)
    with pytest.raises(RuntimeError, match="tinyops.merge_state"):
        tinyops.merge_state(v_a.half(), s_a, v_b, s_b)
    with pytest.raises(RuntimeError, match="tinyops.merge_state"):
        tinyops.merge_state(v_a, s_a.half(), v_b, s_b)
    with pytest.raises(RuntimeError, match="tinyops.merge_state"):
        tinyops.merge_state(v_a, s_a, v_b[:1], s_b)
    with pytest.raises(RuntimeError, match="tinyops.merge_state"):
        tinyops.merge_state(v_a, s_a[:, :1], v_b, s_b)
    with pytest.raises(RuntimeError, match="tinyops.merge_state"):
        tinyops.merge_state(v_a.transpose(0, 1), s_a, v_b, s_b)
    with pytest.raises(RuntimeError, match="tinyops.merge_state"):
        tinyops.merge_state(v_a[0], s_a, v_b[0], s_b)
    with pytest.raises(RuntimeError, match="tinyops.merge_state"):
        tinyops.merge_state(v_a, s_a[0], v_b, s_b[0])
    with pytest.raises(RuntimeError, match="tinyops.merge_state"):
        tinyops.merge_state(v_a.double(), s_a, v_b.double(), s_b)


@requires_cuda
def test_merge_state_device_mismatch():
    v_a = torch.randn(2, 2, 8, device="cuda:0")
    v_b = torch.randn(2, 2, 8, device="cuda:0")
    s_a = torch.randn(2, 2, device="cuda:0")
    s_b = torch.randn(2, 2)
    with pytest.raises(RuntimeError, match="tinyops.merge_state"):
        tinyops.merge_state(v_a, s_a, v_b, s_b)


# --------------------------------------------------------------------------- #
# merge_state_in_place
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("mask_dtype", [None, torch.bool, torch.int32, torch.int64], ids=str)
def test_merge_state_in_place(device, dtype, mask_dtype):
    torch.manual_seed(2)
    rows, heads, dim = 6, 3, 12
    v = torch.randn(rows, heads, dim, device=device, dtype=dtype)
    v_other = torch.randn(rows, heads, dim, device=device, dtype=dtype)
    s = torch.randn(rows, heads, device=device, dtype=torch.float32) * 2.0
    s_other = torch.randn(rows, heads, device=device, dtype=torch.float32) * 2.0
    v_ref, s_ref = _ref_merge(v, s, v_other, s_other)

    mask = None
    keep = torch.zeros(rows, dtype=torch.bool)
    if mask_dtype is not None:
        if mask_dtype == torch.bool:
            mask = torch.tensor([True, False, True, True, False, True], device=device)
        else:
            mask = torch.tensor([1, 0, 2, 1, 0, 1], device=device, dtype=mask_dtype)
        keep = mask != 0

    v_in = v.clone()
    s_in = s.clone()
    ret = tinyops.merge_state_in_place(v_in, s_in, v_other, s_other, mask)
    assert ret is None
    if mask is not None:
        v_ref = torch.where(keep[:, None, None], v_ref, v)
        s_ref = torch.where(keep[:, None], s_ref, s)
    assert v_in.dtype == dtype and s_in.dtype == torch.float32
    torch.testing.assert_close(v_in, v_ref, **TOLERANCES[dtype])
    torch.testing.assert_close(s_in, s_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_merge_state_in_place_both_neg_inf(device, dtype):
    rows, heads, dim = 3, 2, 8
    v = torch.randn(rows, heads, dim, device=device, dtype=dtype)
    v_other = torch.randn(rows, heads, dim, device=device, dtype=dtype)
    s = torch.randn(rows, heads, device=device, dtype=torch.float32)
    s_other = torch.randn(rows, heads, device=device, dtype=torch.float32)
    s[1] = -math.inf
    s_other[1] = -math.inf
    mask = torch.tensor([True, True, False], device=device)
    v_before_row2 = v[2].clone()
    tinyops.merge_state_in_place(v, s, v_other, s_other, mask)
    assert torch.all(v[1] == 0)
    assert torch.isneginf(s[1]).all()
    torch.testing.assert_close(v[2], v_before_row2, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_merge_state_in_place_empty_rows(device):
    v = torch.empty(0, 2, 8, device=device)
    s = torch.empty(0, 2, device=device)
    v_other = torch.empty(0, 2, 8, device=device)
    s_other = torch.empty(0, 2, device=device)
    mask = torch.empty(0, device=device, dtype=torch.bool)
    assert tinyops.merge_state_in_place(v, s, v_other, s_other, mask) is None


def test_merge_state_in_place_validation():
    v = torch.randn(4, 2, 8)
    s = torch.randn(4, 2)
    v_other = torch.randn(4, 2, 8)
    s_other = torch.randn(4, 2)
    with pytest.raises(RuntimeError, match="tinyops.merge_state_in_place"):
        tinyops.merge_state_in_place(v, s, v_other, s_other, torch.ones(3, dtype=torch.bool))
    with pytest.raises(RuntimeError, match="tinyops.merge_state_in_place"):
        tinyops.merge_state_in_place(v, s, v_other, s_other, torch.ones(4))
    with pytest.raises(RuntimeError, match="tinyops.merge_state_in_place"):
        tinyops.merge_state_in_place(v, s, v_other, s_other, torch.ones(4, dtype=torch.bool)[::2])
    with pytest.raises(RuntimeError, match="tinyops.merge_state_in_place"):
        tinyops.merge_state_in_place(v, s.half(), v_other, s_other)
    with pytest.raises(RuntimeError, match="tinyops.merge_state_in_place"):
        tinyops.merge_state_in_place(v.half(), s, v_other, s_other)
    with pytest.raises(RuntimeError, match="tinyops.merge_state_in_place"):
        tinyops.merge_state_in_place(v, s, v_other[:2], s_other)


# --------------------------------------------------------------------------- #
# merge_states
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("num_states", [0, 1, 2, 4])
def test_merge_states(device, dtype, num_states):
    torch.manual_seed(3)
    rows, heads, dim = 5, 2, 10
    v = torch.randn(rows, num_states, heads, dim, device=device, dtype=dtype)
    s = torch.randn(rows, num_states, heads, device=device, dtype=torch.float32) * 2.0
    v_out, s_out = tinyops.merge_states(v, s)
    v_ref, s_ref = _ref_merge_many(v, s)
    assert v_out.shape == (rows, heads, dim) and v_out.dtype == dtype
    assert s_out.shape == (rows, heads) and s_out.dtype == torch.float32
    torch.testing.assert_close(v_out, v_ref, **TOLERANCES[dtype])
    torch.testing.assert_close(s_out, s_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_merge_states_inf_and_extreme_scales(device, dtype):
    torch.manual_seed(4)
    rows, num_states, heads, dim = 3, 4, 2, 8
    v = torch.randn(rows, num_states, heads, dim, device=device, dtype=dtype)
    s = torch.randn(rows, num_states, heads, device=device, dtype=torch.float32)
    s[0] = -math.inf  # all states -inf
    s[1, 0] = -math.inf
    s[1, 2] = -math.inf
    s[2, 1] = 120.0
    s[2, 3] = -120.0
    v_out, s_out = tinyops.merge_states(v, s)
    v_ref, s_ref = _ref_merge_many(v, s)
    assert torch.isfinite(v_out).all()
    torch.testing.assert_close(v_out, v_ref, **TOLERANCES[dtype])
    torch.testing.assert_close(s_out, s_ref, rtol=1e-5, atol=1e-5)
    assert torch.all(v_out[0] == 0)
    assert torch.isneginf(s_out[0]).all()


@pytest.mark.parametrize("device", DEVICES)
def test_merge_states_k2_matches_merge_state(device):
    torch.manual_seed(5)
    rows, heads, dim = 6, 3, 16
    v = torch.randn(rows, 2, heads, dim, device=device, dtype=torch.bfloat16)
    s = torch.randn(rows, 2, heads, device=device, dtype=torch.float32)
    v_out, s_out = tinyops.merge_states(v, s)
    v_ref, s_ref = tinyops.merge_state(
        v[:, 0].contiguous(), s[:, 0].contiguous(), v[:, 1].contiguous(), s[:, 1].contiguous()
    )
    torch.testing.assert_close(v_out, v_ref, **TOLERANCES[torch.bfloat16])
    torch.testing.assert_close(s_out, s_ref, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_merge_states_empty_rows(device, dtype):
    v = torch.empty(0, 3, 2, 8, device=device, dtype=dtype)
    s = torch.empty(0, 3, 2, device=device, dtype=torch.float32)
    v_out, s_out = tinyops.merge_states(v, s)
    assert v_out.shape == (0, 2, 8) and v_out.dtype == dtype
    assert s_out.shape == (0, 2) and s_out.dtype == torch.float32


def test_merge_states_validation():
    v = torch.randn(4, 3, 2, 8)
    s = torch.randn(4, 3, 2)
    with pytest.raises(RuntimeError, match="tinyops.merge_states"):
        tinyops.merge_states(v[0], s[0])
    with pytest.raises(RuntimeError, match="tinyops.merge_states"):
        tinyops.merge_states(v, s[0])
    with pytest.raises(RuntimeError, match="tinyops.merge_states"):
        tinyops.merge_states(v, torch.randn(4, 3, 3))
    with pytest.raises(RuntimeError, match="tinyops.merge_states"):
        tinyops.merge_states(v, s.half())
    with pytest.raises(RuntimeError, match="tinyops.merge_states"):
        tinyops.merge_states(v.double(), s)
    with pytest.raises(RuntimeError, match="tinyops.merge_states"):
        tinyops.merge_states(v.transpose(0, 1), s.transpose(0, 1))


# --------------------------------------------------------------------------- #
# CUDA graph / non-default stream
# --------------------------------------------------------------------------- #
@requires_cuda
def test_merge_state_cuda_graph():
    device = "cuda:0"
    torch.manual_seed(6)
    v_a = torch.randn(4, 2, 16, device=device, dtype=torch.bfloat16)
    v_b = torch.randn(4, 2, 16, device=device, dtype=torch.bfloat16)
    s_a = torch.randn(4, 2, device=device)
    s_b = torch.randn(4, 2, device=device)
    v = torch.randn(4, 2, 16, device=device, dtype=torch.bfloat16)
    s = torch.randn(4, 2, device=device)
    mask = torch.tensor([True, False, True, True], device=device)
    vm = torch.randn(4, 3, 2, 16, device=device, dtype=torch.bfloat16)
    sm = torch.randn(4, 3, 2, device=device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_v, out_s = tinyops.merge_state(v_a, s_a, v_b, s_b)
        tinyops.merge_state_in_place(v, s, v_b, s_b, mask)
        many_v, many_s = tinyops.merge_states(vm, sm)
    v_a.copy_(torch.randn_like(v_a))
    v_b.copy_(torch.randn_like(v_b))
    s_a.copy_(torch.randn_like(s_a))
    s_b.copy_(torch.randn_like(s_b))
    v.copy_(torch.randn_like(v))
    s.copy_(torch.randn_like(s))
    vm.copy_(torch.randn_like(vm))
    sm.copy_(torch.randn_like(sm))
    v_init, s_init = v.clone(), s.clone()
    g.replay()
    ref_v, ref_s = tinyops.merge_state(v_a, s_a, v_b, s_b)
    v_ref, s_ref = v_init, s_init
    tinyops.merge_state_in_place(v_ref, s_ref, v_b, s_b, mask)
    many_v_ref, many_s_ref = tinyops.merge_states(vm, sm)
    torch.testing.assert_close(out_v, ref_v, rtol=0, atol=0)
    torch.testing.assert_close(out_s, ref_s, rtol=0, atol=0)
    torch.testing.assert_close(v, v_ref, rtol=0, atol=0)
    torch.testing.assert_close(s, s_ref, rtol=0, atol=0)
    torch.testing.assert_close(many_v, many_v_ref, rtol=0, atol=0)
    torch.testing.assert_close(many_s, many_s_ref, rtol=0, atol=0)


@requires_cuda
def test_merge_state_non_default_stream():
    device = "cuda:0"
    torch.manual_seed(7)
    v_a = torch.randn(8, 4, 32, device=device, dtype=torch.bfloat16)
    v_b = torch.randn(8, 4, 32, device=device, dtype=torch.bfloat16)
    s_a = torch.randn(8, 4, device=device)
    s_b = torch.randn(8, 4, device=device)
    side = torch.cuda.Stream(device=device)
    torch.cuda.synchronize()
    ref_v, ref_s = tinyops.merge_state(v_a, s_a, v_b, s_b)
    with torch.cuda.stream(side):
        out_v, out_s = tinyops.merge_state(v_a, s_a, v_b, s_b, stream=side)
    side.synchronize()
    torch.testing.assert_close(out_v, ref_v, rtol=0, atol=0)
    torch.testing.assert_close(out_s, ref_s, rtol=0, atol=0)
