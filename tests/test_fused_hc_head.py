"""Tests for tinyops.fused_hc_head (mHC head: RMSNorm + Linear + sigmoid gate + sum)."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: dict(rtol=1e-4, atol=1e-3),
    torch.float16: dict(rtol=2e-3, atol=2e-2),
    torch.bfloat16: dict(rtol=2e-2, atol=5e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")

# (leading shape, hc, hidden hs)
SHAPES = [
    ((1,), 4, 8),  # decode, tiny
    ((3,), 4, 16),
    ((7,), 4, 24),  # hs not a multiple of 8
    ((17,), 4, 32),
    ((33,), 4, 40),
    ((64,), 4, 64),
    ((65,), 3, 12),  # hc=3, hs not a multiple of 8
    ((5,), 1, 16),  # hc=1
    ((4,), 8, 8),  # hc=8
    ((8,), 5, 16),  # hc=5 (MTP stream count +1)
    ((2, 3), 4, 16),  # 4-D input
    ((128,), 4, 128),
    ((2, 256), 4, 64),  # multiple row blocks
]


def _ref(x, hc_fn, hc_scale, hc_base, norm_eps=1e-6, hc_eps=0.0, eps_outside_sqrt=False):
    shape, dtype = x.shape, x.dtype
    xf = x.flatten(-2).float()
    mean_sq = xf.pow(2).mean(-1, keepdim=True)
    if eps_outside_sqrt:
        rsqrt = 1.0 / (mean_sq.sqrt() + norm_eps)
    else:
        rsqrt = torch.rsqrt(mean_sq + norm_eps)
    mixes = (xf @ hc_fn.t()) * rsqrt
    pre = torch.sigmoid(mixes * hc_scale.reshape(1) + hc_base) + hc_eps
    y = (pre.unsqueeze(-1) * xf.view(shape)).sum(dim=-2)
    return y.to(dtype)


def _make_inputs(leading, hc, hs, dtype, device, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(*leading, hc, hs, dtype=torch.float32, device=device)
    K = hc * hs
    hc_fn = torch.randn(hc, K, dtype=torch.float32, device=device) * (1.0 / K**0.5)
    hc_scale = torch.tensor([0.5], dtype=torch.float32, device=device)
    hc_base = torch.randn(hc, dtype=torch.float32, device=device) * 0.1
    return x.to(dtype), hc_fn, hc_scale, hc_base


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("leading,hc,hs", SHAPES, ids=str)
def test_fused_hc_head(device, dtype, leading, hc, hs):
    x, hc_fn, hc_scale, hc_base = _make_inputs(leading, hc, hs, dtype, device)
    before = [t.clone() for t in (x, hc_fn, hc_scale, hc_base)]

    y = tinyops.fused_hc_head(x, hc_fn, hc_scale, hc_base, 1e-6, 0.0)

    ref = _ref(x, hc_fn, hc_scale, hc_base, 1e-6, 0.0)
    assert y.shape == (*leading, hs)
    assert y.dtype == x.dtype
    assert y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, ref, **TOLERANCES[dtype])
    for t, b in zip((x, hc_fn, hc_scale, hc_base), before):
        torch.testing.assert_close(t, b, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("eps_outside_sqrt", [False, True], ids=["inside", "outside"])
@pytest.mark.parametrize("norm_eps,hc_eps", [(1e-6, 0.0), (1e-2, 1e-6)])
def test_fused_hc_head_eps_variants(device, dtype, eps_outside_sqrt, norm_eps, hc_eps):
    x, hc_fn, hc_scale, hc_base = _make_inputs((32,), 4, 64, dtype, device, seed=3)
    y = tinyops.fused_hc_head(
        x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps, eps_outside_sqrt=eps_outside_sqrt
    )
    ref = _ref(x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps, eps_outside_sqrt)
    torch.testing.assert_close(y, ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
def test_fused_hc_head_dsv4_shape(device):
    """DeepSeek V4 / Ernie 5.5 style: (T, hc=4, hidden=2560) bf16 with fp32 hc_fn."""
    torch.manual_seed(7)
    T, hc, hs = 8, 4, 2560
    K = hc * hs
    x = torch.randn(T, hc, hs, device=device).to(torch.bfloat16)
    hc_fn = torch.randn(hc, K, device=device, dtype=torch.float32) * (1.0 / K**0.5)
    hc_scale = torch.tensor([0.5], device=device, dtype=torch.float32)
    hc_base = torch.randn(hc, device=device, dtype=torch.float32) * 0.1

    y = tinyops.fused_hc_head(x, hc_fn, hc_scale, hc_base, 1e-6, 0.0)
    assert y.shape == (T, hs) and y.dtype == torch.bfloat16
    torch.testing.assert_close(
        y, _ref(x, hc_fn, hc_scale, hc_base), **TOLERANCES[torch.bfloat16]
    )


@pytest.mark.parametrize("device", DEVICES)
def test_fused_hc_head_zero_rows(device):
    hc, hs = 4, 16
    K = hc * hs
    x = torch.empty(0, hc, hs, dtype=torch.bfloat16, device=device)
    hc_fn = torch.zeros(hc, K, dtype=torch.float32, device=device)
    hc_scale = torch.ones(1, dtype=torch.float32, device=device)
    hc_base = torch.zeros(hc, dtype=torch.float32, device=device)
    y = tinyops.fused_hc_head(x, hc_fn, hc_scale, hc_base)
    assert y.shape == (0, hs) and y.dtype == torch.bfloat16 and y.device == x.device


def test_fused_hc_head_validation():
    x, hc_fn, hc_scale, hc_base = _make_inputs((8,), 4, 16, torch.float32, "cpu", seed=1)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.fused_hc_head(
            torch.zeros(8, 4, 16, dtype=torch.int32), hc_fn, hc_scale, hc_base
        )
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.fused_hc_head(x.transpose(1, 2).contiguous().transpose(1, 2), hc_fn, hc_scale, hc_base)
    with pytest.raises(RuntimeError, match="at least 2 dimensions"):
        tinyops.fused_hc_head(x.reshape(-1), hc_fn, hc_scale, hc_base)
    with pytest.raises(RuntimeError, match="hc_fn must be float32"):
        tinyops.fused_hc_head(x, hc_fn.half(), hc_scale, hc_base)
    with pytest.raises(RuntimeError, match="hc_fn must be 2-D"):
        tinyops.fused_hc_head(x, hc_fn.reshape(-1), hc_scale, hc_base)
    with pytest.raises(RuntimeError, match="hc_fn shape"):
        tinyops.fused_hc_head(x, torch.zeros(4, 32), hc_scale, hc_base)
    with pytest.raises(RuntimeError, match="hc_scale must hold exactly 1 value"):
        tinyops.fused_hc_head(x, hc_fn, torch.ones(2), hc_base)
    with pytest.raises(RuntimeError, match="hc_scale must be float32"):
        tinyops.fused_hc_head(x, hc_fn, hc_scale.half(), hc_base)
    with pytest.raises(RuntimeError, match="hc_base must be 1-D"):
        tinyops.fused_hc_head(x, hc_fn, hc_scale, hc_base.reshape(2, 2))
    with pytest.raises(RuntimeError, match="hc_base size"):
        tinyops.fused_hc_head(x, hc_fn, hc_scale, torch.zeros(3))
    with pytest.raises(RuntimeError, match="norm_eps must be non-negative"):
        tinyops.fused_hc_head(x, hc_fn, hc_scale, hc_base, -1e-3, 0.0)
    with pytest.raises(RuntimeError, match="hc_fn must be contiguous"):
        tinyops.fused_hc_head(x, hc_fn.t().contiguous().t(), hc_scale, hc_base)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device as x"):
            tinyops.fused_hc_head(x, hc_fn.cuda(), hc_scale, hc_base)
        with pytest.raises(RuntimeError, match="same device as x"):
            tinyops.fused_hc_head(x, hc_fn, hc_scale.cuda(), hc_base)
        with pytest.raises(RuntimeError, match="same device as x"):
            tinyops.fused_hc_head(x, hc_fn, hc_scale, hc_base.cuda())


def test_fused_hc_head_torch_ops_namespace():
    x, hc_fn, hc_scale, hc_base = _make_inputs((8,), 4, 16, torch.float32, "cpu", seed=2)
    y = torch.ops.tinyops.fused_hc_head(x, hc_fn, hc_scale, hc_base, 1e-6, 0.0, False)
    torch.testing.assert_close(
        y, _ref(x, hc_fn, hc_scale, hc_base), **TOLERANCES[torch.float32]
    )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("leading,hc,hs", [((64,), 4, 64), ((4,), 4, 16)], ids=str)
def test_fused_hc_head_cuda_graph_capture_replay(dtype, leading, hc, hs):
    device = torch.device("cuda:0")
    static_x, static_fn, static_scale, static_base = _make_inputs(
        leading, hc, hs, dtype, device, seed=3
    )

    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.fused_hc_head(static_x, static_fn, static_scale, static_base, 1e-6, 0.0)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.fused_hc_head(static_x, static_fn, static_scale, static_base, 1e-6, 0.0)

    for seed in (4, 5):
        new_x, new_fn, new_scale, new_base = _make_inputs(
            leading, hc, hs, dtype, device, seed=seed
        )
        for dst, src in zip((static_x, static_fn, static_scale, static_base), (new_x, new_fn, new_scale, new_base)):
            dst.copy_(src)
        graph.replay()
        torch.testing.assert_close(
            static_y, _ref(static_x, static_fn, static_scale, static_base), **TOLERANCES[dtype]
        )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_fused_hc_head_non_default_stream(dtype):
    device = torch.device("cuda:0")
    x, hc_fn, hc_scale, hc_base = _make_inputs((128,), 4, 128, dtype, device, seed=6)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.fused_hc_head(x, hc_fn, hc_scale, hc_base, 1e-6, 0.0)
    stream.synchronize()

    torch.testing.assert_close(y, _ref(x, hc_fn, hc_scale, hc_base), **TOLERANCES[dtype])
