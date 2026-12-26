"""Tests for tinyops.layernorm against PyTorch's reference implementation."""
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
EPS = 1e-5
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _make_inputs(shape, dtype, device):
    hidden = shape[-1]
    x = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    weight = (torch.randn(hidden, dtype=torch.float32, device=device) * 0.1 + 1.0).to(dtype)
    bias = (torch.randn(hidden, dtype=torch.float32, device=device) * 0.1).to(dtype)
    return x, weight, bias


def _reference(x, weight, bias, eps=EPS):
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_layernorm(device, dtype, shape):
    torch.manual_seed(0)
    x, weight, bias = _make_inputs(shape, dtype, device)
    x_before, w_before, b_before = x.clone(), weight.clone(), bias.clone()

    y = tinyops.layernorm(x, weight, bias, EPS)

    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, _reference(x, weight, bias), **TOLERANCES[dtype])
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)
    torch.testing.assert_close(weight, w_before, rtol=0, atol=0)
    torch.testing.assert_close(bias, b_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("eps", [1e-6, 1e-5, 1e-3], ids=str)
def test_layernorm_eps_values(device, eps):
    torch.manual_seed(1)
    x, weight, bias = _make_inputs((4, 128), torch.float32, device)
    y = tinyops.layernorm(x, weight, bias, eps)
    torch.testing.assert_close(y, _reference(x, weight, bias, eps), **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_layernorm_zero_rows(device):
    x = torch.empty((0, 512), dtype=torch.float32, device=device)
    weight = torch.ones(512, dtype=torch.float32, device=device)
    bias = torch.zeros(512, dtype=torch.float32, device=device)
    y = tinyops.layernorm(x, weight, bias, EPS)
    assert y.shape == (0, 512)
    assert y.dtype == x.dtype
    assert y.device == x.device


@pytest.mark.parametrize("device", DEVICES)
def test_layernorm_rejects_non_contiguous_inputs(device):
    x = torch.randn(8, 16, dtype=torch.float32, device=device).t()
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.layernorm(x, torch.ones(8, device=device), torch.zeros(8, device=device), EPS)

    x = torch.randn(4, 8, dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError, match="weight must be contiguous"):
        tinyops.layernorm(x, torch.randn(16, device=device)[::2], torch.zeros(8, device=device), EPS)
    with pytest.raises(RuntimeError, match="bias must be contiguous"):
        tinyops.layernorm(x, torch.ones(8, device=device), torch.randn(16, device=device)[::2], EPS)


def test_layernorm_rejects_bad_affine_shapes():
    x = torch.randn(4, 8, dtype=torch.float32)
    w = torch.ones(8)
    b = torch.zeros(8)
    with pytest.raises(RuntimeError, match="does not match hidden size"):
        tinyops.layernorm(x, torch.ones(7), b, EPS)
    with pytest.raises(RuntimeError, match="does not match hidden size"):
        tinyops.layernorm(x, w, torch.zeros(7), EPS)
    with pytest.raises(RuntimeError, match="weight must be 1-D"):
        tinyops.layernorm(x, torch.ones(2, 4), b, EPS)
    with pytest.raises(RuntimeError, match="bias must be 1-D"):
        tinyops.layernorm(x, w, torch.zeros(2, 4), EPS)


def test_layernorm_rejects_dtype_and_device_mismatch():
    x = torch.randn(4, 8, dtype=torch.float32)
    w = torch.ones(8)
    b = torch.zeros(8)
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.layernorm(x, torch.ones(8, dtype=torch.float16), b, EPS)
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.layernorm(x, w, torch.zeros(8, dtype=torch.float16), EPS)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.layernorm(x, torch.ones(8, device="cuda:0"), b, EPS)
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.layernorm(x, w, torch.zeros(8, device="cuda:0"), EPS)


def test_layernorm_rejects_bad_inputs():
    with pytest.raises(RuntimeError, match="at least 1 dimension"):
        tinyops.layernorm(torch.tensor(1.0), torch.ones(1), torch.zeros(1), EPS)
    with pytest.raises(RuntimeError, match="normalized dimension must be > 0"):
        tinyops.layernorm(torch.empty(2, 0), torch.empty(0), torch.empty(0), EPS)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.layernorm(
            torch.arange(8, dtype=torch.int32).reshape(2, 4),
            torch.ones(4),
            torch.zeros(4),
            EPS,
        )
    with pytest.raises(RuntimeError, match="eps must be non-negative"):
        tinyops.layernorm(torch.randn(2, 4), torch.ones(4), torch.zeros(4), -1.0)


def test_torch_ops_namespace():
    x = torch.randn(4, 16, dtype=torch.float32)
    w = torch.randn(16, dtype=torch.float32)
    b = torch.randn(16, dtype=torch.float32)
    torch.testing.assert_close(
        torch.ops.tinyops.layernorm(x, w, b, EPS),
        _reference(x, w, b),
        **TOLERANCES[torch.float32],
    )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(256, 4096), (5, 1023)], ids=str)
def test_layernorm_cuda_graph_capture_replay(dtype, shape):
    device = torch.device("cuda:0")
    torch.manual_seed(2)
    static_x, static_w, static_b = _make_inputs(shape, dtype, device)

    # Warm up on a side stream so capture does not include lazy initialization.
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.layernorm(static_x, static_w, static_b, EPS)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.layernorm(static_x, static_w, static_b, EPS)

    for seed in (1, 2):
        torch.manual_seed(seed)
        new_x, new_w, new_b = _make_inputs(shape, dtype, device)
        static_x.copy_(new_x)
        static_w.copy_(new_w)
        static_b.copy_(new_b)
        graph.replay()
        torch.testing.assert_close(
            static_y, _reference(static_x, static_w, static_b), **TOLERANCES[dtype]
        )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_layernorm_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    x, weight, bias = _make_inputs((512, 4096), dtype, device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.layernorm(x, weight, bias, EPS)
    stream.synchronize()

    torch.testing.assert_close(y, _reference(x, weight, bias), **TOLERANCES[dtype])
