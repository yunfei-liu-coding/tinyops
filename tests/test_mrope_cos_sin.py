"""Tests for tinyops.mrope_cos_sin."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
INDEX_DTYPES = [torch.int64, torch.int32]
TOL = dict(rtol=1e-5, atol=1e-5)


def _inv_freq(rotary_dim, device="cpu"):
    return 1.0 / (10000 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim))


def _ref(position_ids, inv_freq, section, scaling=1.0):
    pos = position_ids
    if pos.dim() == 2:
        pos = pos[None].expand(3, *pos.shape)
    inv = inv_freq.float()
    freqs = pos.float().unsqueeze(-1) * inv
    ft = freqs[0].clone()
    for dim, offset in ((1, 1), (2, 2)):
        length = section[dim] * 3
        idx = slice(offset, length, 3)
        ft[..., idx] = freqs[dim, ..., idx]
    emb = torch.cat([ft, ft], dim=-1)
    return emb.cos() * scaling, emb.sin() * scaling


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES, ids=str)
@pytest.mark.parametrize(
    "section",
    [(24, 20, 20), (8, 4, 4), (16, 0, 0), (0, 0, 4), (1, 1, 1)],
    ids=str,
)
@pytest.mark.parametrize("shape", [(3, 2, 6), (2, 6)], ids=str)
def test_mrope_cos_sin(device, index_dtype, section, shape):
    torch.manual_seed(0)
    half = sum(section)
    inv = _inv_freq(2 * half, device)
    if len(shape) == 3:
        pos = torch.randint(0, 50, shape, dtype=index_dtype, device=device)
    else:
        pos = torch.randint(0, 50, shape, dtype=index_dtype, device=device)

    cos, sin = tinyops.mrope_cos_sin(pos, inv, section, 1.0)
    ref_cos, ref_sin = _ref(pos, inv, section)
    assert cos.shape == (*shape[-2:], 2 * half)
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32
    assert cos.device == pos.device and sin.device == pos.device
    torch.testing.assert_close(cos, ref_cos, **TOL)
    torch.testing.assert_close(sin, ref_sin, **TOL)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scaling", [0.5, 2.0])
@pytest.mark.parametrize("inv_dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str)
def test_mrope_cos_sin_scaling_and_inv_dtype(device, scaling, inv_dtype):
    torch.manual_seed(1)
    section = (4, 2, 2)
    inv = _inv_freq(2 * sum(section), device)
    inv_in = inv.to(inv_dtype)
    pos = torch.randint(0, 30, (3, 2, 5), device=device)
    cos, sin = tinyops.mrope_cos_sin(pos, inv_in, section, scaling)
    ref_cos, ref_sin = _ref(pos, inv_in, section, scaling)
    torch.testing.assert_close(cos, ref_cos, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(sin, ref_sin, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_mrope_cos_sin_empty(device):
    inv = _inv_freq(8, device)
    section = (2, 1, 1)
    for shape in [(3, 0, 4), (3, 2, 0), (0, 4)]:
        pos = torch.zeros(shape, dtype=torch.int64, device=device)
        cos, sin = tinyops.mrope_cos_sin(pos, inv, section)
        assert cos.shape == (*shape[-2:], 8)
        assert sin.shape == (*shape[-2:], 8)


def test_mrope_cos_sin_rejects_bad_inputs():
    inv = _inv_freq(16)
    pos = torch.zeros(3, 2, 4, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="int32 or int64"):
        tinyops.mrope_cos_sin(pos.float(), inv, (4, 2, 2))
    with pytest.raises(RuntimeError, match=r"\(B, S\) or \(3, B, S\)"):
        tinyops.mrope_cos_sin(torch.zeros(2, 2, 4, dtype=torch.int64), inv, (4, 2, 2))
    with pytest.raises(RuntimeError, match="3 entries"):
        tinyops.mrope_cos_sin(pos, inv, (4, 2))
    with pytest.raises(RuntimeError, match="non-negative"):
        tinyops.mrope_cos_sin(pos, inv, (5, -1, 4))
    with pytest.raises(RuntimeError, match="sum\\(mrope_section\\)"):
        tinyops.mrope_cos_sin(pos, inv, (4, 2, 3))
    with pytest.raises(RuntimeError, match="inv_freq must be a non-empty 1-D"):
        tinyops.mrope_cos_sin(pos, inv.view(4, 2), (4, 2, 2))
    with pytest.raises(RuntimeError, match="inv_freq must be floating point"):
        tinyops.mrope_cos_sin(pos, torch.arange(8), (4, 2, 2))
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.mrope_cos_sin(pos, inv[::2], (2, 1, 1))
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.mrope_cos_sin(pos.transpose(1, 2), inv, (4, 2, 2))
    with pytest.raises(RuntimeError, match="attention_scaling must be finite"):
        tinyops.mrope_cos_sin(pos, inv, (4, 2, 2), float("nan"))
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.mrope_cos_sin(pos, inv.to("cuda:0"), (4, 2, 2))


def test_mrope_cos_sin_torch_ops_namespace():
    inv = _inv_freq(16)
    pos = torch.randint(0, 10, (3, 2, 4))
    c1, s1 = tinyops.mrope_cos_sin(pos, inv, (4, 2, 2))
    c2, s2 = torch.ops.tinyops.mrope_cos_sin(pos, inv, [4, 2, 2], 1.0)
    torch.testing.assert_close(c1, c2, rtol=0, atol=0)
    torch.testing.assert_close(s1, s2, rtol=0, atol=0)


requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


@requires_cuda
def test_mrope_cos_sin_cuda_graph():
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    section = (8, 4, 4)
    inv = _inv_freq(2 * sum(section), device)
    pos = torch.randint(0, 20, (3, 2, 8), dtype=torch.int64, device=device)
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.mrope_cos_sin(pos, inv, section)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cos, sin = tinyops.mrope_cos_sin(pos, inv, section)
    new_pos = torch.randint(0, 40, (3, 2, 8), dtype=torch.int64, device=device)
    pos.copy_(new_pos)
    graph.replay()
    torch.cuda.synchronize()
    ref_cos, ref_sin = _ref(pos, inv, section)
    torch.testing.assert_close(cos, ref_cos, **TOL)
    torch.testing.assert_close(sin, ref_sin, **TOL)


@requires_cuda
def test_mrope_cos_sin_non_default_stream():
    device = torch.device("cuda:0")
    torch.manual_seed(4)
    section = (8, 4, 4)
    inv = _inv_freq(2 * sum(section), device)
    pos = torch.randint(0, 20, (3, 2, 8), dtype=torch.int64, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        cos, sin = tinyops.mrope_cos_sin(pos, inv, section)
    stream.synchronize()
    ref_cos, ref_sin = _ref(pos, inv, section)
    torch.testing.assert_close(cos, ref_cos, **TOL)
    torch.testing.assert_close(sin, ref_sin, **TOL)
