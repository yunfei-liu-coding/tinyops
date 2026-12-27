"""Tests for tinyops.router_gemv (small-M router logits GEMV)."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: dict(rtol=1e-4, atol=1e-4),
    torch.float16: dict(rtol=2e-3, atol=2e-2),
    torch.bfloat16: dict(rtol=2e-2, atol=5e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")

# (M, N, K): vectorized (K % 4/8 == 0) and scalar (odd K / non-multiple) paths,
# M covering single tile (<= 8), partial and multiple tiles.
SHAPES = [
    (1, 16, 32),
    (4, 32, 64),
    (7, 24, 96),
    (8, 48, 128),
    (9, 64, 128),
    (17, 40, 64),
    (3, 8, 27),
    (5, 24, 33),
    (1, 128, 256),
]


def _ref_router_gemv(x, weight):
    K = x.shape[-1]
    N = weight.shape[0]
    xf = x.float().reshape(-1, K)
    out = xf @ weight.float().T
    return out.reshape(*x.shape[:-1], N)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_router_gemv(device, dtype, shape):
    torch.manual_seed(0)
    M, N, K = shape
    x = (torch.randn(M, K, device=device) * 0.5).to(dtype)
    weight = (torch.randn(N, K, device=device) * 0.5).to(dtype)
    y = tinyops.router_gemv(x, weight)
    ref = _ref_router_gemv(x, weight)
    assert y.shape == (M, N) and y.dtype == torch.float32 and y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_router_gemv_leading_dims(device, dtype):
    torch.manual_seed(1)
    K, N = 48, 32
    weight = (torch.randn(N, K, device=device) * 0.5).to(dtype)
    x_1d = (torch.randn(K, device=device) * 0.5).to(dtype)
    y_1d = tinyops.router_gemv(x_1d, weight)
    assert y_1d.shape == (N,) and y_1d.dtype == torch.float32
    torch.testing.assert_close(y_1d, _ref_router_gemv(x_1d, weight), **TOLERANCES[dtype])

    x_3d = (torch.randn(2, 3, K, device=device) * 0.5).to(dtype)
    y_3d = tinyops.router_gemv(x_3d, weight)
    assert y_3d.shape == (2, 3, N)
    torch.testing.assert_close(y_3d, _ref_router_gemv(x_3d, weight), **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
def test_router_gemv_empty_dims(device):
    weight = torch.randn(16, 32, device=device)
    x0 = torch.empty(0, 32, device=device)
    y0 = tinyops.router_gemv(x0, weight)
    assert y0.shape == (0, 16) and y0.dtype == torch.float32

    w0 = torch.empty(0, 32, device=device)
    x = torch.randn(4, 32, device=device)
    y1 = tinyops.router_gemv(x, w0)
    assert y1.shape == (4, 0)

    w_k0 = torch.empty(8, 0, device=device)
    x_k0 = torch.empty(2, 0, device=device)
    y2 = tinyops.router_gemv(x_k0, w_k0)
    assert y2.shape == (2, 8)
    assert torch.all(y2 == 0)


@pytest.mark.parametrize("device", DEVICES)
def test_router_gemv_validation(device):
    x = torch.randn(4, 32, device=device)
    w = torch.randn(16, 32, device=device)
    with pytest.raises(RuntimeError, match="weight must be 2-D"):
        tinyops.router_gemv(x, w.reshape(-1))
    with pytest.raises(RuntimeError, match="x must have at least 1 dim"):
        tinyops.router_gemv(torch.tensor(1.0, device=device), w)
    with pytest.raises(RuntimeError, match="x must be float32, float16 or bfloat16"):
        tinyops.router_gemv(torch.zeros(4, 32, dtype=torch.int32, device=device), w)
    with pytest.raises(RuntimeError, match="weight dtype must match x dtype"):
        tinyops.router_gemv(x, w.half())
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.router_gemv(x.t().contiguous().t(), w)
    with pytest.raises(RuntimeError, match="weight must be contiguous"):
        tinyops.router_gemv(x, w.t().contiguous().t())
    with pytest.raises(RuntimeError, match="must match x.size"):
        tinyops.router_gemv(x, torch.randn(16, 64, device=device))
    if CUDA_AVAILABLE and device == "cpu":
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.router_gemv(x, w.cuda())


def test_router_gemv_torch_ops_namespace():
    torch.manual_seed(2)
    x = torch.randn(5, 64)
    w = torch.randn(32, 64)
    y = torch.ops.tinyops.router_gemv(x, w)
    torch.testing.assert_close(y, _ref_router_gemv(x, w), rtol=1e-4, atol=1e-4)


@requires_cuda
def test_router_gemv_cuda_graph_capture_replay():
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    static_x = torch.randn(4, 128, device=device, dtype=torch.bfloat16) * 0.5
    static_w = torch.randn(64, 128, device=device, dtype=torch.bfloat16) * 0.5

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.router_gemv(static_x, static_w)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.router_gemv(static_x, static_w)

    for seed in (4, 5):
        torch.manual_seed(seed)
        static_x.copy_(torch.randn_like(static_x) * 0.5)
        static_w.copy_(torch.randn_like(static_w) * 0.5)
        graph.replay()
        ref = _ref_router_gemv(static_x, static_w)
        torch.testing.assert_close(static_y, ref, **TOLERANCES[torch.bfloat16])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_router_gemv_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(6)
    x = (torch.randn(6, 96, device=device) * 0.5).to(dtype)
    w = (torch.randn(48, 96, device=device) * 0.5).to(dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        y = tinyops.router_gemv(x, w, stream=stream)
    stream.synchronize()
    torch.testing.assert_close(y, _ref_router_gemv(x, w), **TOLERANCES[dtype])
