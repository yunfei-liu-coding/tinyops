"""Tests for tinyops.gated_activation against PyTorch's reference implementation."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
ACTIVATIONS = ["silu", "gelu", "gelu_tanh"]
TOLERANCES = {
    torch.float32: dict(rtol=1e-5, atol=1e-5),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}
SHAPES = [
    (2, 2),
    (7, 6),
    (3, 16),
    (5, 130),
    (2, 3, 1024),
    (1024, 8192),
]


def _reference(x, activation):
    gate, up = x.chunk(2, dim=-1)
    if activation == "silu":
        activated = F.silu(gate)
    elif activation == "gelu":
        activated = F.gelu(gate)
    else:
        activated = F.gelu(gate, approximate="tanh")
    return activated * up


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_gated_activation(device, dtype, activation, shape):
    torch.manual_seed(0)
    x = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    x_before = x.clone()

    y = tinyops.gated_activation(x, activation)

    assert y.shape == (*shape[:-1], shape[-1] // 2)
    assert y.dtype == x.dtype
    assert y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, _reference(x, activation), **TOLERANCES[dtype])
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)


def test_gated_activation_default_is_silu():
    x = torch.randn(4, 32, dtype=torch.float32)
    torch.testing.assert_close(
        tinyops.gated_activation(x), _reference(x, "silu"), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(2, 0), (0, 8), (3, 0, 8)], ids=str)
def test_gated_activation_empty_tensor(device, shape):
    x = torch.empty(shape, dtype=torch.float32, device=device)

    y = tinyops.gated_activation(x, "gelu")

    assert y.shape == (*shape[:-1], shape[-1] // 2)
    assert y.dtype == x.dtype
    assert y.device == x.device


@pytest.mark.parametrize("device", DEVICES)
def test_gated_activation_rejects_non_contiguous(device):
    x = torch.randn(4, 16, dtype=torch.float32, device=device).t()
    assert not x.is_contiguous()

    with pytest.raises(RuntimeError, match="contiguous"):
        tinyops.gated_activation(x, "gelu")


@pytest.mark.parametrize("dtype", [torch.int32, torch.float64], ids=str)
def test_gated_activation_rejects_unsupported_dtype(dtype):
    x = torch.arange(16, device="cpu").to(dtype).reshape(2, 8)

    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.gated_activation(x, "gelu")


def test_gated_activation_rejects_bad_inputs():
    with pytest.raises(RuntimeError, match="at least 1 dimension"):
        tinyops.gated_activation(torch.tensor(1.0), "gelu")
    with pytest.raises(RuntimeError, match="last dimension must be even"):
        tinyops.gated_activation(torch.randn(4, 7), "gelu")
    with pytest.raises(RuntimeError, match="unsupported activation"):
        tinyops.gated_activation(torch.randn(4, 8), "relu")


def test_torch_ops_namespace():
    x = torch.randn(4, 16, dtype=torch.float32)
    torch.testing.assert_close(
        torch.ops.tinyops.gated_activation(x, "gelu"),
        _reference(x, "gelu"),
        rtol=1e-5,
        atol=1e-5,
    )


requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(2, 2), (7, 6), (5, 130), (2, 3, 1024)], ids=str)
def test_gelu_and_mul(device, dtype, shape):
    torch.manual_seed(6)
    x = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    x_before = x.clone()
    y = tinyops.gelu_and_mul(x)
    ref = _reference(x, "gelu")
    assert y.shape == ref.shape and y.dtype == dtype and y.device == x.device
    torch.testing.assert_close(y, ref, **TOLERANCES[dtype])
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(2, 2), (7, 6), (5, 130), (2, 3, 1024)], ids=str)
def test_gelu_tanh_and_mul(device, dtype, shape):
    torch.manual_seed(7)
    x = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    x_before = x.clone()
    y = tinyops.gelu_tanh_and_mul(x)
    ref = _reference(x, "gelu_tanh")
    assert y.shape == ref.shape and y.dtype == dtype and y.device == x.device
    torch.testing.assert_close(y, ref, **TOLERANCES[dtype])
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)


def test_gelu_and_mul_validation():
    with pytest.raises(RuntimeError, match="tinyops.gelu_and_mul"):
        tinyops.gelu_and_mul(torch.randn(4, 7))
    with pytest.raises(RuntimeError, match="tinyops.gelu_and_mul"):
        tinyops.gelu_and_mul(torch.randn(4, 16).int())
    with pytest.raises(RuntimeError, match="tinyops.gelu_tanh_and_mul"):
        tinyops.gelu_tanh_and_mul(torch.randn(4, 16).t())
    y = tinyops.gelu_and_mul(torch.empty(0, 8))
    assert y.shape == (0, 4)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_gelu_and_mul_cuda_graph_and_stream(dtype):
    device = "cuda:0"
    torch.manual_seed(8)
    x = (torch.randn(8, 64, device=device) * 2.0).to(dtype)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = tinyops.gelu_and_mul(x)
        yt = tinyops.gelu_tanh_and_mul(x)
    x.copy_((torch.randn_like(x.float()) * 2.0).to(dtype))
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y, tinyops.gelu_and_mul(x), rtol=0, atol=0)
    torch.testing.assert_close(yt, tinyops.gelu_tanh_and_mul(x), rtol=0, atol=0)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        ys = tinyops.gelu_and_mul(x, stream=s)
        yts = tinyops.gelu_tanh_and_mul(x, stream=s)
    torch.cuda.synchronize()
    torch.testing.assert_close(ys, y, rtol=0, atol=0)
    torch.testing.assert_close(yts, yt, rtol=0, atol=0)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_gated_activation_cuda_graph_capture_replay(dtype, activation):
    device = torch.device("cuda:0")
    shape = (256, 8192)
    torch.manual_seed(1)
    static_x = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)

    # Warm up on a side stream so capture does not include lazy initialization.
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.gated_activation(static_x, activation)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.gated_activation(static_x, activation)

    for seed in (1, 2):
        torch.manual_seed(seed)
        new_x = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
        static_x.copy_(new_x)
        graph.replay()
        torch.testing.assert_close(
            static_y, _reference(static_x, activation), **TOLERANCES[dtype]
        )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_gated_activation_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(2)
    x = (torch.randn(512, 4096, dtype=torch.float32, device=device) * 2.0).to(dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.gated_activation(x, "gelu")
    stream.synchronize()

    torch.testing.assert_close(y, _reference(x, "gelu"), **TOLERANCES[dtype])
