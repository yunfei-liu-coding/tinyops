"""Tests for tinyops.vision_rope_cos_sin."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
INDEX_DTYPES = [torch.int64, torch.int32]
TOL = dict(rtol=1e-5, atol=1e-5)


def _inv_freq(head_dim, device="cpu", theta=10000.0):
    """inv_freq over dim = head_dim // 2, length head_dim // 4 (phyai vision RoPE)."""
    dim = head_dim // 2
    return 1.0 / (
        theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    )


def _ref(position_ids, inv_freq, scaling=1.0):
    freqs = position_ids.float().unsqueeze(-1) * inv_freq.float()  # (N, 2, half_axis)
    freqs = freqs.flatten(1)  # (N, head_dim / 2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (N, head_dim)
    return emb.cos() * scaling, emb.sin() * scaling


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES, ids=str)
@pytest.mark.parametrize("head_dim", [32, 72, 128])
@pytest.mark.parametrize("num_patches", [1, 37])
def test_vision_rope_cos_sin(device, index_dtype, head_dim, num_patches):
    torch.manual_seed(0)
    inv = _inv_freq(head_dim, device)
    pos = torch.stack(
        [
            torch.randint(0, 24, (num_patches,), dtype=index_dtype, device=device),
            torch.randint(0, 24, (num_patches,), dtype=index_dtype, device=device),
        ],
        dim=-1,
    )
    cos, sin = tinyops.vision_rope_cos_sin(pos, inv)
    ref_cos, ref_sin = _ref(pos, inv)
    assert cos.shape == (num_patches, head_dim)
    assert sin.shape == (num_patches, head_dim)
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32
    assert cos.device == pos.device and sin.device == pos.device
    torch.testing.assert_close(cos, ref_cos, **TOL)
    torch.testing.assert_close(sin, ref_sin, **TOL)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scaling", [0.5, 2.0])
@pytest.mark.parametrize("inv_dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str)
def test_vision_rope_cos_sin_scaling_and_inv_dtype(device, scaling, inv_dtype):
    torch.manual_seed(1)
    inv = _inv_freq(72, device).to(inv_dtype)
    pos = torch.randint(0, 16, (9, 2), device=device)
    cos, sin = tinyops.vision_rope_cos_sin(pos, inv, scaling)
    ref_cos, ref_sin = _ref(pos, inv, scaling)
    torch.testing.assert_close(cos, ref_cos, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(sin, ref_sin, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str)
def test_vision_rope_cos_sin_feeds_apply_rope(device, dtype):
    """Axial 2-D vision RoPE cos/sin must drive tinyops.apply_rope (rotate-half)."""
    torch.manual_seed(2)
    head_dim = 72
    num_patches = 12
    inv = _inv_freq(head_dim, device)
    pos = torch.randint(0, 12, (num_patches, 2), device=device)
    cos, sin = tinyops.vision_rope_cos_sin(pos, inv)
    q = torch.randn(num_patches, 16, head_dim, device=device, dtype=torch.float32).to(dtype)
    k = torch.randn(num_patches, 16, head_dim, device=device, dtype=torch.float32).to(dtype)
    q_out, k_out = tinyops.apply_rope(q, k, cos, sin)

    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    c = cos.unsqueeze(1).float()
    s = sin.unsqueeze(1).float()
    ref_q = (q.float() * c + rotate_half(q.float()) * s).to(dtype)
    ref_k = (k.float() * c + rotate_half(k.float()) * s).to(dtype)
    torch.testing.assert_close(q_out, ref_q, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k_out, ref_k, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_vision_rope_cos_sin_empty(device):
    inv = _inv_freq(72, device)
    pos = torch.zeros(0, 2, dtype=torch.int64, device=device)
    cos, sin = tinyops.vision_rope_cos_sin(pos, inv)
    assert cos.shape == (0, 72)
    assert sin.shape == (0, 72)


def test_vision_rope_cos_sin_rejects_bad_inputs():
    inv = _inv_freq(72)
    pos = torch.zeros(4, 2, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="int32 or int64"):
        tinyops.vision_rope_cos_sin(pos.float(), inv)
    with pytest.raises(RuntimeError, match=r"\(N, 2\)"):
        tinyops.vision_rope_cos_sin(torch.zeros(4, dtype=torch.int64), inv)
    with pytest.raises(RuntimeError, match=r"\(N, 2\)"):
        tinyops.vision_rope_cos_sin(torch.zeros(4, 3, dtype=torch.int64), inv)
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.vision_rope_cos_sin(torch.zeros(4, 3, dtype=torch.int64)[:, :2], inv)
    with pytest.raises(RuntimeError, match="inv_freq must be a non-empty 1-D"):
        tinyops.vision_rope_cos_sin(pos, inv.view(9, 2))
    with pytest.raises(RuntimeError, match="inv_freq must be floating point"):
        tinyops.vision_rope_cos_sin(pos, torch.arange(18))
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.vision_rope_cos_sin(pos, inv[::2])
    with pytest.raises(RuntimeError, match="attention_scaling must be finite"):
        tinyops.vision_rope_cos_sin(pos, inv, float("nan"))
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.vision_rope_cos_sin(pos, inv.to("cuda:0"))


def test_vision_rope_cos_sin_torch_ops_namespace():
    inv = _inv_freq(72)
    pos = torch.randint(0, 12, (5, 2))
    c1, s1 = tinyops.vision_rope_cos_sin(pos, inv)
    c2, s2 = torch.ops.tinyops.vision_rope_cos_sin(pos, inv, 1.0)
    torch.testing.assert_close(c1, c2, rtol=0, atol=0)
    torch.testing.assert_close(s1, s2, rtol=0, atol=0)


requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


@requires_cuda
def test_vision_rope_cos_sin_cuda_graph():
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    inv = _inv_freq(72, device)
    pos = torch.randint(0, 16, (16, 2), dtype=torch.int64, device=device)
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.vision_rope_cos_sin(pos, inv)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cos, sin = tinyops.vision_rope_cos_sin(pos, inv)
    pos.copy_(torch.randint(0, 32, (16, 2), dtype=torch.int64, device=device))
    graph.replay()
    torch.cuda.synchronize()
    ref_cos, ref_sin = _ref(pos, inv)
    torch.testing.assert_close(cos, ref_cos, **TOL)
    torch.testing.assert_close(sin, ref_sin, **TOL)


@requires_cuda
def test_vision_rope_cos_sin_non_default_stream():
    device = torch.device("cuda:0")
    torch.manual_seed(4)
    inv = _inv_freq(72, device)
    pos = torch.randint(0, 16, (10, 2), dtype=torch.int64, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        cos, sin = tinyops.vision_rope_cos_sin(pos, inv)
    stream.synchronize()
    ref_cos, ref_sin = _ref(pos, inv)
    torch.testing.assert_close(cos, ref_cos, **TOL)
    torch.testing.assert_close(sin, ref_sin, **TOL)
