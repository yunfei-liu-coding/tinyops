"""Tests for tinyops.silu_and_mul against PyTorch's reference implementation."""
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


def _reference(gate, up):
    return F.silu(gate) * up


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_silu_and_mul(device, dtype, shape):
    torch.manual_seed(0)
    gate = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    up = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    gate_before = gate.clone()
    up_before = up.clone()

    y = tinyops.silu_and_mul(gate, up)

    assert y.shape == gate.shape
    assert y.dtype == gate.dtype
    assert y.device == gate.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, _reference(gate, up), **TOLERANCES[dtype])
    torch.testing.assert_close(gate, gate_before, rtol=0, atol=0)
    torch.testing.assert_close(up, up_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_silu_and_mul_extreme_values(device, dtype):
    values = [-100.0, -20.0, -1.0, 0.0, 1.0, 20.0, 100.0]
    gate = torch.tensor(values, dtype=dtype, device=device)
    up = torch.ones_like(gate)

    y = tinyops.silu_and_mul(gate, up)

    torch.testing.assert_close(y, _reference(gate, up), **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0,), (2, 0, 3)], ids=str)
def test_silu_and_mul_empty_tensor(device, shape):
    gate = torch.empty(shape, dtype=torch.float32, device=device)
    up = torch.empty(shape, dtype=torch.float32, device=device)

    y = tinyops.silu_and_mul(gate, up)

    assert y.shape == shape
    assert y.dtype == gate.dtype
    assert y.device == gate.device


@pytest.mark.parametrize("device", DEVICES)
def test_silu_and_mul_rejects_non_contiguous(device):
    gate = torch.arange(16, dtype=torch.float32, device=device).reshape(4, 4).t()
    up = torch.ones(4, 4, dtype=torch.float32, device=device)
    assert not gate.is_contiguous()

    with pytest.raises(RuntimeError, match="gate must be contiguous"):
        tinyops.silu_and_mul(gate, up)

    with pytest.raises(RuntimeError, match="up must be contiguous"):
        tinyops.silu_and_mul(up, gate)


@pytest.mark.parametrize("dtype", [torch.int32, torch.float64], ids=str)
def test_silu_and_mul_rejects_unsupported_dtype(dtype):
    gate = torch.arange(8, device="cpu").to(dtype)
    up = torch.ones_like(gate)

    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.silu_and_mul(gate, up)


def test_silu_and_mul_rejects_bad_inputs():
    gate = torch.randn(4, 8, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="same shape"):
        tinyops.silu_and_mul(gate, torch.randn(4, 4, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.silu_and_mul(gate, torch.randn(4, 8, dtype=torch.float16))
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.silu_and_mul(gate, torch.randn(4, 8, dtype=torch.float32, device="cuda:0"))


def test_torch_ops_namespace():
    gate = torch.randn(4, 8, dtype=torch.float32)
    up = torch.randn(4, 8, dtype=torch.float32)
    torch.testing.assert_close(
        torch.ops.tinyops.silu_and_mul(gate, up), _reference(gate, up), rtol=1e-5, atol=1e-5
    )


requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(1024, 1024), ((1 << 20) + 3,)], ids=str)
def test_silu_and_mul_cuda_graph_capture_replay(dtype, shape):
    device = torch.device("cuda:0")
    torch.manual_seed(1)
    static_gate = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    static_up = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)

    # Warm up on a side stream so capture does not include lazy initialization.
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.silu_and_mul(static_gate, static_up)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.silu_and_mul(static_gate, static_up)

    for seed in (1, 2):
        torch.manual_seed(seed)
        new_gate = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
        new_up = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
        static_gate.copy_(new_gate)
        static_up.copy_(new_up)
        graph.replay()
        torch.testing.assert_close(static_y, _reference(static_gate, static_up), **TOLERANCES[dtype])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_silu_and_mul_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(2)
    gate = (torch.randn((1 << 20) + 3, dtype=torch.float32, device=device) * 2.0).to(dtype)
    up = (torch.randn((1 << 20) + 3, dtype=torch.float32, device=device) * 2.0).to(dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.silu_and_mul(gate, up)
    stream.synchronize()

    torch.testing.assert_close(y, _reference(gate, up), **TOLERANCES[dtype])
