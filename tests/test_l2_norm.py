"""Tests for tinyops.l2_norm against PyTorch's reference implementation."""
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
SHAPES = [
    (1, 1),
    (3, 7),
    (4, 64),
    (5, 127),
    (3, 1023),
    (2, 3, 1024),
    (7, 4096),
    (2, 3, 4, 128),
]
EPS = 1e-6
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _make_inputs(shape, dtype, device):
    return (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)


def _reference(x, eps=EPS):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_l2_norm(device, dtype, shape):
    torch.manual_seed(0)
    x = _make_inputs(shape, dtype, device)
    x_before = x.clone()

    y = tinyops.l2_norm(x, EPS)

    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, _reference(x), **TOLERANCES[dtype])
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)


def test_l2_norm_default_eps():
    torch.manual_seed(1)
    x = _make_inputs((4, 128), torch.float32, "cpu")
    y = tinyops.l2_norm(x)
    torch.testing.assert_close(y, _reference(x, 1e-6), **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("eps", [1e-6, 1e-5, 1e-3], ids=str)
def test_l2_norm_eps_values(device, eps):
    torch.manual_seed(1)
    x = _make_inputs((4, 128), torch.float32, device)
    y = tinyops.l2_norm(x, eps)
    torch.testing.assert_close(y, _reference(x, eps), **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_l2_norm_zero_rows(device):
    x = torch.empty((0, 512), dtype=torch.float32, device=device)
    y = tinyops.l2_norm(x, EPS)
    assert y.shape == (0, 512)
    assert y.dtype == x.dtype
    assert y.device == x.device


@pytest.mark.parametrize("device", DEVICES)
def test_l2_norm_rejects_non_contiguous(device):
    x = torch.randn(8, 16, dtype=torch.float32, device=device).t()
    assert not x.is_contiguous()
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.l2_norm(x, EPS)


def test_l2_norm_rejects_bad_inputs():
    with pytest.raises(RuntimeError, match="at least 1 dimension"):
        tinyops.l2_norm(torch.tensor(1.0), EPS)
    with pytest.raises(RuntimeError, match="normalized dimension must be > 0"):
        tinyops.l2_norm(torch.empty(2, 0), EPS)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.l2_norm(torch.arange(8, dtype=torch.int32).reshape(2, 4), EPS)
    with pytest.raises(RuntimeError, match="eps must be non-negative"):
        tinyops.l2_norm(torch.randn(2, 4), -1.0)


def test_torch_ops_namespace():
    torch.manual_seed(2)
    x = _make_inputs((4, 16), torch.float32, "cpu")
    torch.testing.assert_close(
        torch.ops.tinyops.l2_norm(x, EPS), _reference(x), **TOLERANCES[torch.float32]
    )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(256, 128), (5, 1023)], ids=str)
def test_l2_norm_cuda_graph_capture_replay(dtype, shape):
    device = torch.device("cuda:0")
    torch.manual_seed(2)
    static_x = _make_inputs(shape, dtype, device)

    # Warm up on a side stream so capture does not include lazy initialization.
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.l2_norm(static_x, EPS)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.l2_norm(static_x, EPS)

    for seed in (1, 2):
        torch.manual_seed(seed)
        new_x = _make_inputs(shape, dtype, device)
        static_x.copy_(new_x)
        graph.replay()
        torch.testing.assert_close(static_y, _reference(static_x), **TOLERANCES[dtype])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_l2_norm_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    x = _make_inputs((512, 4096), dtype, device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.l2_norm(x, EPS)
    stream.synchronize()

    torch.testing.assert_close(y, _reference(x), **TOLERANCES[dtype])
