"""Tests for tinyops.apply_rope against a PyTorch rotate-half reference."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: dict(rtol=1e-5, atol=1e-5),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}
# (q_shape, k_shape, cos_shape); cos/sin have shape q.shape[:-2] + (rotary_dim,)
SHAPES = [
    ((5, 4, 8), (5, 2, 8), (5, 8)),  # ragged 3-D, GQA
    ((2, 3, 4, 16), (2, 3, 2, 16), (2, 3, 16)),  # 4-D, GQA
    ((17, 8, 64), (17, 8, 64), (17, 64)),  # vectorized path
    ((7, 3, 12), (7, 3, 12), (7, 12)),  # half=6 -> scalar path
    ((1, 1, 4), (1, 1, 4), (1, 4)),  # tiny
    ((4, 8, 256), (4, 2, 256), (4, 64)),  # partial rotary, vectorized (Qwen3.5)
    ((3, 2, 4, 256), (3, 2, 2, 256), (3, 2, 64)),  # partial rotary 4-D (M-RoPE layout)
    ((6, 3, 12), (6, 2, 12), (6, 4)),  # partial rotary, scalar path (half=2, tail=8)
]
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _make_cos_sin(cos_shape, dtype, device):
    half = cos_shape[-1] // 2
    angles = torch.randn(cos_shape[:-1] + (half,), dtype=torch.float32, device=device)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1).to(dtype).contiguous()
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1).to(dtype).contiguous()
    return cos, sin


def _make_inputs(q_shape, k_shape, cos_shape, dtype, device, cos_dtype=None):
    q = (torch.randn(q_shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    k = (torch.randn(k_shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    cos, sin = _make_cos_sin(cos_shape, cos_dtype or dtype, device)
    return q, k, cos, sin


def _reference(q, k, cos, sin):
    def rotate_half(x):
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def apply(x):
        rotary_dim = cos.shape[-1]
        xf = x.float()
        c = cos.unsqueeze(-2).float()
        s = sin.unsqueeze(-2).float()
        if rotary_dim < xf.shape[-1]:
            xr, xp = xf[..., :rotary_dim], xf[..., rotary_dim:]
            rot = (xr * c + rotate_half(xr) * s).to(x.dtype)
            return torch.cat([rot, xp.to(x.dtype)], dim=-1)
        return (xf * c + rotate_half(xf) * s).to(x.dtype)

    return apply(q), apply(k)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("q_shape,k_shape,cos_shape", SHAPES, ids=str)
def test_apply_rope(device, dtype, q_shape, k_shape, cos_shape):
    torch.manual_seed(0)
    q, k, cos, sin = _make_inputs(q_shape, k_shape, cos_shape, dtype, device)
    q_before, k_before = q.clone(), k.clone()
    cos_before, sin_before = cos.clone(), sin.clone()

    q_out, k_out = tinyops.apply_rope(q, k, cos, sin)

    assert q_out.shape == q.shape
    assert q_out.dtype == q.dtype
    assert q_out.device == q.device
    assert q_out.is_contiguous()
    assert k_out.shape == k.shape
    assert k_out.dtype == k.dtype
    assert k_out.device == k.device
    assert k_out.is_contiguous()
    ref_q, ref_k = _reference(q, k, cos, sin)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(k_out, ref_k, **TOLERANCES[dtype])
    torch.testing.assert_close(q, q_before, rtol=0, atol=0)
    torch.testing.assert_close(k, k_before, rtol=0, atol=0)
    torch.testing.assert_close(cos, cos_before, rtol=0, atol=0)
    torch.testing.assert_close(sin, sin_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("q_dtype", DTYPES, ids=str)
@pytest.mark.parametrize("cos_dtype", DTYPES, ids=str)
def test_apply_rope_mixed_cos_dtype(device, q_dtype, cos_dtype):
    torch.manual_seed(1)
    q_shape, k_shape, cos_shape = (5, 4, 16), (5, 2, 16), (5, 16)
    q, k, cos, sin = _make_inputs(
        q_shape, k_shape, cos_shape, q_dtype, device, cos_dtype=cos_dtype
    )
    q_out, k_out = tinyops.apply_rope(q, k, cos, sin)
    ref_q, ref_k = _reference(q, k, cos, sin)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[q_dtype])
    torch.testing.assert_close(k_out, ref_k, **TOLERANCES[q_dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("q_dtype", DTYPES, ids=str)
@pytest.mark.parametrize("cos_dtype", DTYPES, ids=str)
def test_apply_rope_partial_mixed_cos_dtype(device, q_dtype, cos_dtype):
    torch.manual_seed(8)
    q_shape, k_shape, cos_shape = (5, 4, 256), (5, 2, 256), (5, 64)
    q, k, cos, sin = _make_inputs(
        q_shape, k_shape, cos_shape, q_dtype, device, cos_dtype=cos_dtype
    )
    q_out, k_out = tinyops.apply_rope(q, k, cos, sin)
    ref_q, ref_k = _reference(q, k, cos, sin)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[q_dtype])
    torch.testing.assert_close(k_out, ref_k, **TOLERANCES[q_dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_apply_rope_extreme_cos_sin(device, dtype):
    q = torch.randn(3, 2, 8, dtype=torch.float32, device=device).to(dtype)
    k = torch.randn(3, 2, 8, dtype=torch.float32, device=device).to(dtype)
    ones = torch.ones(3, 8, dtype=torch.float32, device=device).to(dtype)
    zeros = torch.zeros(3, 8, dtype=torch.float32, device=device).to(dtype)
    # cos=1, sin=0 must be the identity.
    q_out, k_out = tinyops.apply_rope(q, k, ones, zeros)
    torch.testing.assert_close(q_out, q, rtol=0, atol=0)
    torch.testing.assert_close(k_out, k, rtol=0, atol=0)
    # cos=0, sin=1 must be rotate_half.
    q_out, k_out = tinyops.apply_rope(q, k, zeros, ones)
    ref_q, ref_k = _reference(q, k, zeros, ones)
    torch.testing.assert_close(q_out, ref_q, rtol=0, atol=0)
    torch.testing.assert_close(k_out, ref_k, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_apply_rope_partial_identity_and_tail(device, dtype):
    torch.manual_seed(6)
    q = torch.randn(5, 2, 24, dtype=torch.float32, device=device).to(dtype)
    k = torch.randn(5, 1, 24, dtype=torch.float32, device=device).to(dtype)
    ones = torch.ones(5, 8, dtype=torch.float32, device=device).to(dtype)
    zeros = torch.zeros(5, 8, dtype=torch.float32, device=device).to(dtype)

    q_out, k_out = tinyops.apply_rope(q, k, ones, zeros)

    torch.testing.assert_close(q_out, q, rtol=0, atol=0)
    torch.testing.assert_close(k_out, k, rtol=0, atol=0)
    torch.testing.assert_close(q_out[..., 8:], q[..., 8:], rtol=0, atol=0)
    torch.testing.assert_close(k_out[..., 8:], k[..., 8:], rtol=0, atol=0)


def _qwen35_mrope_cos_sin(position_ids, inv_freq, mrope_section):
    """Interleaved 3-D M-RoPE (Qwen3.5 / Qwen3-VL) half-duplicated cos/sin."""
    freqs = position_ids.unsqueeze(-1).float() * inv_freq  # (3, B, S, R/2)
    freqs_t = freqs[0].clone()
    for dim, offset in enumerate((1, 2), start=1):
        length = mrope_section[dim] * 3
        idx = slice(offset, length, 3)
        freqs_t[..., idx] = freqs[dim, ..., idx]
    emb = torch.cat([freqs_t, freqs_t], dim=-1)
    return emb.cos().contiguous(), emb.sin().contiguous()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_apply_rope_qwen35_partial_mrope(device, dtype):
    torch.manual_seed(5)
    batch, seq, head_dim, rotary_dim = 2, 7, 256, 64
    q_heads, k_heads = 8, 2
    mrope_section = (11, 11, 10)
    q = (torch.randn(batch, seq, q_heads, head_dim, dtype=torch.float32, device=device) * 2.0).to(
        dtype
    )
    k = (torch.randn(batch, seq, k_heads, head_dim, dtype=torch.float32, device=device) * 2.0).to(
        dtype
    )
    arange = torch.arange(seq, dtype=torch.int64, device=device)
    position_ids = torch.stack(
        [
            arange.unsqueeze(0).expand(batch, seq),
            (arange // 2).unsqueeze(0).expand(batch, seq),
            (arange % 3).unsqueeze(0).expand(batch, seq),
        ]
    )
    inv_freq = 1.0 / (
        10000.0
        ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim)
    )
    cos, sin = _qwen35_mrope_cos_sin(position_ids, inv_freq, mrope_section)
    cos, sin = cos.to(dtype), sin.to(dtype)

    q_out, k_out = tinyops.apply_rope(q, k, cos, sin)

    assert cos.shape == (batch, seq, rotary_dim)
    ref_q, ref_k = _reference(q, k, cos, sin)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(k_out, ref_k, **TOLERANCES[dtype])
    torch.testing.assert_close(q_out[..., rotary_dim:], q[..., rotary_dim:], rtol=0, atol=0)
    torch.testing.assert_close(k_out[..., rotary_dim:], k[..., rotary_dim:], rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_apply_rope_empty_tokens(device):
    q = torch.empty((0, 4, 8), dtype=torch.float32, device=device)
    k = torch.empty((0, 2, 8), dtype=torch.float32, device=device)
    cos = torch.empty((0, 8), dtype=torch.float32, device=device)
    sin = torch.empty((0, 8), dtype=torch.float32, device=device)
    q_out, k_out = tinyops.apply_rope(q, k, cos, sin)
    assert q_out.shape == q.shape
    assert k_out.shape == k.shape


@pytest.mark.parametrize("device", DEVICES)
def test_apply_rope_empty_heads(device):
    q = torch.empty((3, 0, 8), dtype=torch.float32, device=device)
    k = torch.randn(3, 2, 8, dtype=torch.float32, device=device)
    cos, sin = _make_cos_sin((3, 8), torch.float32, device)
    q_out, k_out = tinyops.apply_rope(q, k, cos, sin)
    assert q_out.shape == q.shape
    ref_k = _reference(q, k, cos, sin)[1]
    torch.testing.assert_close(k_out, ref_k, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_apply_rope_rejects_non_contiguous(device):
    q = torch.randn(4, 8, 16, dtype=torch.float32, device=device)
    k = torch.randn(4, 8, 16, dtype=torch.float32, device=device)
    cos, sin = _make_cos_sin((4, 16), torch.float32, device)

    with pytest.raises(RuntimeError, match="q must be contiguous"):
        tinyops.apply_rope(q.transpose(0, 1), k, cos, sin)
    with pytest.raises(RuntimeError, match="k must be contiguous"):
        tinyops.apply_rope(q, k.transpose(0, 1), cos, sin)
    with pytest.raises(RuntimeError, match="cos must be contiguous"):
        tinyops.apply_rope(q, k, cos.t().contiguous().t(), sin)
    with pytest.raises(RuntimeError, match="sin must be contiguous"):
        tinyops.apply_rope(q, k, cos, sin.t().contiguous().t())


def test_apply_rope_rejects_bad_shapes():
    q = torch.randn(4, 2, 16)
    k = torch.randn(4, 2, 16)
    cos = torch.randn(4, 16)
    sin = torch.randn(4, 16)

    with pytest.raises(RuntimeError, match="at least 2 dimensions"):
        tinyops.apply_rope(torch.randn(16), torch.randn(16), cos, sin)
    with pytest.raises(RuntimeError, match="head dimension must be even"):
        tinyops.apply_rope(torch.randn(4, 2, 15), torch.randn(4, 2, 15), torch.randn(4, 15), sin)
    with pytest.raises(RuntimeError, match="same rank"):
        tinyops.apply_rope(q, torch.randn(4, 2, 16, 1), cos, sin)
    with pytest.raises(RuntimeError, match="share leading dimensions"):
        tinyops.apply_rope(q, torch.randn(5, 2, 16), cos, sin)
    with pytest.raises(RuntimeError, match="head dimensions must match"):
        tinyops.apply_rope(q, torch.randn(4, 2, 8), cos, sin)
    with pytest.raises(RuntimeError, match="cos must have shape"):
        tinyops.apply_rope(q, k, torch.randn(5, 16), torch.randn(5, 16))
    with pytest.raises(RuntimeError, match="sin shape must match cos shape"):
        tinyops.apply_rope(q, k, cos, torch.randn(4, 8))
    with pytest.raises(RuntimeError, match="cos last dim must be > 0"):
        tinyops.apply_rope(q, k, torch.randn(4, 0), torch.randn(4, 0))
    with pytest.raises(RuntimeError, match="cos last dim must be even"):
        tinyops.apply_rope(q, k, torch.randn(4, 7), torch.randn(4, 7))
    with pytest.raises(RuntimeError, match="cos last dim must be <= head_dim"):
        tinyops.apply_rope(q, k, torch.randn(4, 32), torch.randn(4, 32))


def test_apply_rope_rejects_dtype_mismatch():
    q = torch.randn(4, 2, 16)
    k = torch.randn(4, 2, 16)
    cos = torch.randn(4, 16)
    sin = torch.randn(4, 16)
    with pytest.raises(RuntimeError, match="q and k must have the same dtype"):
        tinyops.apply_rope(q, k.half(), cos, sin)
    with pytest.raises(RuntimeError, match="cos and sin must have the same dtype"):
        tinyops.apply_rope(q, k, cos, sin.half())
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.apply_rope(q.int(), k.int(), cos, sin)


def test_torch_ops_namespace():
    torch.manual_seed(2)
    q, k, cos, sin = _make_inputs((5, 4, 16), (5, 2, 16), (5, 16), torch.float32, "cpu")
    q_out, k_out = torch.ops.tinyops.apply_rope(q, k, cos, sin)
    ref_q, ref_k = _reference(q, k, cos, sin)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[torch.float32])
    torch.testing.assert_close(k_out, ref_k, **TOLERANCES[torch.float32])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "q_shape,k_shape,cos_shape",
    [
        ((256, 8, 64), (256, 2, 64), (256, 64)),
        ((4, 16, 8, 32), (4, 16, 8, 32), (4, 16, 32)),
        ((4, 16, 8, 256), (4, 16, 2, 256), (4, 16, 64)),
    ],
    ids=str,
)
def test_apply_rope_cuda_graph_capture_replay(dtype, q_shape, k_shape, cos_shape):
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    static_q, static_k, static_cos, static_sin = _make_inputs(
        q_shape, k_shape, cos_shape, dtype, device
    )

    # Warm up on a side stream so capture does not include lazy initialization.
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.apply_rope(static_q, static_k, static_cos, static_sin)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_q_out, static_k_out = tinyops.apply_rope(static_q, static_k, static_cos, static_sin)

    for seed in (1, 2):
        torch.manual_seed(seed)
        new_q, new_k, new_cos, new_sin = _make_inputs(q_shape, k_shape, cos_shape, dtype, device)
        static_q.copy_(new_q)
        static_k.copy_(new_k)
        static_cos.copy_(new_cos)
        static_sin.copy_(new_sin)
        graph.replay()
        ref_q, ref_k = _reference(static_q, static_k, static_cos, static_sin)
        torch.testing.assert_close(static_q_out, ref_q, **TOLERANCES[dtype])
        torch.testing.assert_close(static_k_out, ref_k, **TOLERANCES[dtype])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_apply_rope_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(4)
    q_shape, k_shape, cos_shape = (2048, 8, 64), (2048, 2, 64), (2048, 64)
    # fp32 cos/sin with half-precision q/k matches the pi0.5 cache dtype.
    cos_dtype = torch.float32 if dtype != torch.float32 else dtype
    q, k, cos, sin = _make_inputs(q_shape, k_shape, cos_shape, dtype, device, cos_dtype=cos_dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        q_out, k_out = tinyops.apply_rope(q, k, cos, sin)
    stream.synchronize()

    ref_q, ref_k = _reference(q, k, cos, sin)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(k_out, ref_k, **TOLERANCES[dtype])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_apply_rope_partial_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(7)
    q_shape, k_shape, cos_shape = (512, 8, 256), (512, 2, 256), (512, 64)
    cos_dtype = torch.float32 if dtype != torch.float32 else dtype
    q, k, cos, sin = _make_inputs(q_shape, k_shape, cos_shape, dtype, device, cos_dtype=cos_dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        q_out, k_out = tinyops.apply_rope(q, k, cos, sin)
    stream.synchronize()

    ref_q, ref_k = _reference(q, k, cos, sin)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(k_out, ref_k, **TOLERANCES[dtype])
