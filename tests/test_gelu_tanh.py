"""Tests for tinyops.gelu_tanh against PyTorch's tanh-approximate GELU."""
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
    torch.float16: dict(rtol=2e-3, atol=1e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}
SHAPES = [
    (),
    (1,),
    (7,),
    (9,),
    (1023,),
    (4, 8),
    (1024, 33),
    (1 << 20,),
    ((1 << 20) + 3,),
]


def reference_gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_gelu_tanh(device, dtype, shape):
    torch.manual_seed(0)
    x = (torch.randn(shape, dtype=torch.float32, device=device) * 4.0).to(dtype)
    x_before = x.clone()

    y = tinyops.gelu_tanh(x)

    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, reference_gelu_tanh(x), **TOLERANCES[dtype])
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_gelu_tanh_extreme_values(device, dtype):
    values = [-100.0, -20.0, -1.0, 0.0, 1.0, 20.0, 100.0]
    x = torch.tensor(values, dtype=dtype, device=device)

    y = tinyops.gelu_tanh(x)

    torch.testing.assert_close(y, reference_gelu_tanh(x), **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0,), (2, 0, 3)], ids=str)
def test_gelu_tanh_empty_tensor(device, shape):
    x = torch.empty(shape, dtype=torch.float32, device=device)

    y = tinyops.gelu_tanh(x)

    assert y.shape == shape
    assert y.dtype == x.dtype
    assert y.device == x.device


@pytest.mark.parametrize("device", DEVICES)
def test_gelu_tanh_rejects_non_contiguous(device):
    x = torch.arange(16, dtype=torch.float32, device=device).reshape(4, 4).t()
    assert not x.is_contiguous()

    with pytest.raises(RuntimeError, match="contiguous"):
        tinyops.gelu_tanh(x)


@pytest.mark.parametrize("dtype", [torch.int32, torch.float64], ids=str)
def test_gelu_tanh_rejects_unsupported_dtype(dtype):
    x = torch.arange(8, device="cpu").to(dtype)

    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.gelu_tanh(x)


def test_torch_ops_namespace():
    x = torch.randn(8, dtype=torch.float32)
    torch.testing.assert_close(
        torch.ops.tinyops.gelu_tanh(x), reference_gelu_tanh(x), rtol=1e-5, atol=1e-5
    )


requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(1024, 1024), ((1 << 20) + 3,)], ids=str)
def test_gelu_tanh_cuda_graph_capture_replay(dtype, shape):
    device = torch.device("cuda:0")
    static_x = (torch.randn(shape, dtype=torch.float32, device=device) * 4.0).to(dtype)

    # Warm up on a side stream so capture does not include lazy initialization.
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.gelu_tanh(static_x)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.gelu_tanh(static_x)

    for seed in (1, 2):
        torch.manual_seed(seed)
        new_x = (torch.randn(shape, dtype=torch.float32, device=device) * 4.0).to(dtype)
        static_x.copy_(new_x)
        graph.replay()
        torch.testing.assert_close(static_y, reference_gelu_tanh(static_x), **TOLERANCES[dtype])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_gelu_tanh_non_default_stream(dtype):
    device = torch.device("cuda:0")
    x = (torch.randn((1 << 20) + 3, dtype=torch.float32, device=device) * 4.0).to(dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.gelu_tanh(x)
    stream.synchronize()

    torch.testing.assert_close(y, reference_gelu_tanh(x), **TOLERANCES[dtype])
