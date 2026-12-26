"""Tests for tinyops.gemma_rmsnorm against PyTorch's reference implementation."""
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
    (1024, 4096),
]
EPS = 1e-6
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _make_inputs(shape, dtype, device):
    hidden = shape[-1]
    x = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    weight = (torch.randn(hidden, dtype=torch.float32, device=device) * 0.1).to(dtype)
    return x, weight


def _reference(x, weight, eps=EPS):
    x_f = x.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f * inv_rms * (1.0 + weight.float())).to(x.dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_gemma_rmsnorm(device, dtype, shape):
    torch.manual_seed(0)
    x, weight = _make_inputs(shape, dtype, device)
    x_before = x.clone()
    w_before = weight.clone()

    y = tinyops.gemma_rmsnorm(x, weight, EPS)

    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, _reference(x, weight), **TOLERANCES[dtype])
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)
    torch.testing.assert_close(weight, w_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("eps", [1e-6, 1e-5, 1e-3], ids=str)
def test_gemma_rmsnorm_eps_values(device, eps):
    torch.manual_seed(1)
    x, weight = _make_inputs((4, 128), torch.float32, device)
    y = tinyops.gemma_rmsnorm(x, weight, eps)
    torch.testing.assert_close(y, _reference(x, weight, eps), **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_gemma_rmsnorm_default_eps(device):
    torch.manual_seed(2)
    x, weight = _make_inputs((4, 128), torch.float32, device)
    torch.testing.assert_close(
        tinyops.gemma_rmsnorm(x, weight), _reference(x, weight, 1e-6), **TOLERANCES[torch.float32]
    )


@pytest.mark.parametrize("device", DEVICES)
def test_gemma_rmsnorm_zero_rows(device):
    x = torch.empty((0, 512), dtype=torch.float32, device=device)
    weight = torch.zeros(512, dtype=torch.float32, device=device)
    y = tinyops.gemma_rmsnorm(x, weight, EPS)
    assert y.shape == (0, 512)
    assert y.dtype == x.dtype
    assert y.device == x.device


@pytest.mark.parametrize("device", DEVICES)
def test_gemma_rmsnorm_rejects_non_contiguous_x(device):
    x = torch.randn(8, 16, dtype=torch.float32, device=device).t()
    weight = torch.zeros(8, dtype=torch.float32, device=device)
    assert not x.is_contiguous()
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.gemma_rmsnorm(x, weight, EPS)


@pytest.mark.parametrize("device", DEVICES)
def test_gemma_rmsnorm_rejects_non_contiguous_weight(device):
    x = torch.randn(4, 8, dtype=torch.float32, device=device)
    weight = torch.randn(16, dtype=torch.float32, device=device)[::2]
    assert not weight.is_contiguous()
    with pytest.raises(RuntimeError, match="weight must be contiguous"):
        tinyops.gemma_rmsnorm(x, weight, EPS)


def test_gemma_rmsnorm_rejects_bad_weight_shape():
    x = torch.randn(4, 8, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="does not match hidden size"):
        tinyops.gemma_rmsnorm(x, torch.zeros(7), EPS)
    with pytest.raises(RuntimeError, match="weight must be 1-D"):
        tinyops.gemma_rmsnorm(x, torch.zeros(2, 4), EPS)


def test_gemma_rmsnorm_rejects_dtype_and_device_mismatch():
    x = torch.randn(4, 8, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.gemma_rmsnorm(x, torch.zeros(8, dtype=torch.float16), EPS)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.gemma_rmsnorm(x, torch.zeros(8, device="cuda:0"), EPS)


def test_gemma_rmsnorm_rejects_bad_inputs():
    with pytest.raises(RuntimeError, match="at least 1 dimension"):
        tinyops.gemma_rmsnorm(torch.tensor(1.0), torch.zeros(1), EPS)
    with pytest.raises(RuntimeError, match="normalized dimension must be > 0"):
        tinyops.gemma_rmsnorm(torch.empty(2, 0), torch.empty(0), EPS)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.gemma_rmsnorm(torch.arange(8, dtype=torch.int32).reshape(2, 4), torch.zeros(4), EPS)
    with pytest.raises(RuntimeError, match="eps must be non-negative"):
        tinyops.gemma_rmsnorm(torch.randn(2, 4), torch.zeros(4), -1.0)


def test_torch_ops_namespace():
    x = torch.randn(4, 16, dtype=torch.float32)
    w = torch.randn(16, dtype=torch.float32)
    torch.testing.assert_close(
        torch.ops.tinyops.gemma_rmsnorm(x, w, EPS), _reference(x, w), **TOLERANCES[torch.float32]
    )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(256, 4096), (5, 1023)], ids=str)
def test_gemma_rmsnorm_cuda_graph_capture_replay(dtype, shape):
    device = torch.device("cuda:0")
    torch.manual_seed(2)
    static_x, static_w = _make_inputs(shape, dtype, device)

    # Warm up on a side stream so capture does not include lazy initialization.
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.gemma_rmsnorm(static_x, static_w, EPS)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.gemma_rmsnorm(static_x, static_w, EPS)

    for seed in (1, 2):
        torch.manual_seed(seed)
        new_x, new_w = _make_inputs(shape, dtype, device)
        static_x.copy_(new_x)
        static_w.copy_(new_w)
        graph.replay()
        torch.testing.assert_close(
            static_y, _reference(static_x, static_w), **TOLERANCES[dtype]
        )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_gemma_rmsnorm_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    x, weight = _make_inputs((512, 4096), dtype, device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.gemma_rmsnorm(x, weight, EPS)
    stream.synchronize()

    torch.testing.assert_close(y, _reference(x, weight), **TOLERANCES[dtype])
