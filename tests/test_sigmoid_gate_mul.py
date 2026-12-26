"""Tests for tinyops.sigmoid_gate_mul against PyTorch's reference implementation."""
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


def _reference(x, gate):
    return (x.float() * torch.sigmoid(gate.float())).to(x.dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_sigmoid_gate_mul(device, dtype, shape):
    torch.manual_seed(0)
    x = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    gate = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    x_before, gate_before = x.clone(), gate.clone()

    y = tinyops.sigmoid_gate_mul(x, gate)

    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, _reference(x, gate), **TOLERANCES[dtype])
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)
    torch.testing.assert_close(gate, gate_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_sigmoid_gate_mul_extreme_values(device, dtype):
    values = [-100.0, -20.0, -1.0, 0.0, 1.0, 20.0, 100.0]
    x = torch.tensor(values, dtype=dtype, device=device)
    gate = torch.tensor(list(reversed(values)), dtype=dtype, device=device)

    y = tinyops.sigmoid_gate_mul(x, gate)

    torch.testing.assert_close(y, _reference(x, gate), **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0,), (2, 0, 3)], ids=str)
def test_sigmoid_gate_mul_empty_tensor(device, shape):
    x = torch.empty(shape, dtype=torch.float32, device=device)
    gate = torch.empty(shape, dtype=torch.float32, device=device)

    y = tinyops.sigmoid_gate_mul(x, gate)

    assert y.shape == shape
    assert y.dtype == x.dtype
    assert y.device == x.device


@pytest.mark.parametrize("device", DEVICES)
def test_sigmoid_gate_mul_rejects_non_contiguous(device):
    x = torch.arange(16, dtype=torch.float32, device=device).reshape(4, 4).t()
    gate = torch.ones(4, 4, dtype=torch.float32, device=device)
    assert not x.is_contiguous()

    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.sigmoid_gate_mul(x, gate)

    with pytest.raises(RuntimeError, match="gate must be contiguous"):
        tinyops.sigmoid_gate_mul(gate, x)


@pytest.mark.parametrize("dtype", [torch.int32, torch.float64], ids=str)
def test_sigmoid_gate_mul_rejects_unsupported_dtype(dtype):
    x = torch.arange(8, device="cpu").to(dtype)
    gate = torch.ones_like(x)

    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.sigmoid_gate_mul(x, gate)


def test_sigmoid_gate_mul_rejects_bad_inputs():
    x = torch.randn(4, 8, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="same shape"):
        tinyops.sigmoid_gate_mul(x, torch.randn(4, 4, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.sigmoid_gate_mul(x, torch.randn(4, 8, dtype=torch.float16))
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.sigmoid_gate_mul(x, torch.randn(4, 8, dtype=torch.float32, device="cuda:0"))


def test_torch_ops_namespace():
    x = torch.randn(4, 8, dtype=torch.float32)
    gate = torch.randn(4, 8, dtype=torch.float32)
    torch.testing.assert_close(
        torch.ops.tinyops.sigmoid_gate_mul(x, gate), _reference(x, gate), rtol=1e-5, atol=1e-5
    )


requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(1024, 1024), ((1 << 20) + 3,)], ids=str)
def test_sigmoid_gate_mul_cuda_graph_capture_replay(dtype, shape):
    device = torch.device("cuda:0")
    torch.manual_seed(1)
    static_x = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    static_gate = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)

    # Warm up on a side stream so capture does not include lazy initialization.
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.sigmoid_gate_mul(static_x, static_gate)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.sigmoid_gate_mul(static_x, static_gate)

    for seed in (1, 2):
        torch.manual_seed(seed)
        new_x = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
        new_gate = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
        static_x.copy_(new_x)
        static_gate.copy_(new_gate)
        graph.replay()
        torch.testing.assert_close(static_y, _reference(static_x, static_gate), **TOLERANCES[dtype])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_sigmoid_gate_mul_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(2)
    x = (torch.randn((1 << 20) + 3, dtype=torch.float32, device=device) * 2.0).to(dtype)
    gate = (torch.randn((1 << 20) + 3, dtype=torch.float32, device=device) * 2.0).to(dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.sigmoid_gate_mul(x, gate)
    stream.synchronize()

    torch.testing.assert_close(y, _reference(x, gate), **TOLERANCES[dtype])


QUANT_SHAPES = [(7,), (1023,), (4, 8), (1024, 33), ((1 << 20) + 3,)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", QUANT_SHAPES, ids=str)
def test_sigmoid_gate_mul_quant(device, dtype, shape):
    torch.manual_seed(3)
    x = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    gate = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    x_before, gate_before = x.clone(), gate.clone()

    q, scale = tinyops.sigmoid_gate_mul_quant(x, gate)

    assert q.shape == x.shape and q.dtype == torch.int8 and q.device == x.device
    assert scale.shape == x.shape[:-1] and scale.dtype == torch.float32
    sep_q, sep_scale = tinyops.quantize_per_token(tinyops.sigmoid_gate_mul(x, gate))
    torch.testing.assert_close(q, sep_q, rtol=0, atol=0)
    torch.testing.assert_close(scale, sep_scale, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)
    torch.testing.assert_close(gate, gate_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_sigmoid_gate_mul_quant_zero_empty_and_rejects(device):
    z = torch.zeros((3, 64), dtype=torch.float32, device=device)
    q, scale = tinyops.sigmoid_gate_mul_quant(z, z)
    assert torch.all(q == 0) and torch.all(scale == 0)

    empty = torch.empty((0, 64), dtype=torch.float32, device=device)
    q0, s0 = tinyops.sigmoid_gate_mul_quant(empty, empty)
    assert q0.shape == (0, 64) and s0.shape == (0,)
    k0 = torch.empty((2, 0), dtype=torch.float32, device=device)
    q1, s1 = tinyops.sigmoid_gate_mul_quant(k0, k0)
    assert q1.shape == (2, 0) and s1.shape == (2,) and torch.all(s1 == 0)

    x = torch.randn(4, 8, dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError, match="same shape"):
        tinyops.sigmoid_gate_mul_quant(x, torch.randn(4, 4, device=device))
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.sigmoid_gate_mul_quant(x, torch.randn(4, 8, dtype=torch.float16, device=device))
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.sigmoid_gate_mul_quant(x.t(), torch.randn(8, 4, device=device))
    if CUDA_AVAILABLE and device == "cpu":
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.sigmoid_gate_mul_quant(x, torch.randn(4, 8, device="cuda:0"))


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_sigmoid_gate_mul_quant_cuda_graph(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(4)
    shape = (4, 4096)
    static_x = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    static_gate = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.sigmoid_gate_mul_quant(static_x, static_gate)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_q, static_scale = tinyops.sigmoid_gate_mul_quant(static_x, static_gate)

    for seed in (5, 6):
        torch.manual_seed(seed)
        static_x.copy_((torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype))
        static_gate.copy_((torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype))
        graph.replay()
        ref_q, ref_scale = tinyops.quantize_per_token(
            tinyops.sigmoid_gate_mul(static_x, static_gate)
        )
        torch.testing.assert_close(static_q, ref_q, rtol=0, atol=0)
        torch.testing.assert_close(static_scale, ref_scale, rtol=1e-6, atol=1e-8)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_sigmoid_gate_mul_quant_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(7)
    x = (torch.randn((1024, 1024), dtype=torch.float32, device=device) * 2.0).to(dtype)
    gate = (torch.randn((1024, 1024), dtype=torch.float32, device=device) * 2.0).to(dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        q, scale = tinyops.sigmoid_gate_mul_quant(x, gate)
    stream.synchronize()
    ref_q, ref_scale = tinyops.quantize_per_token(tinyops.sigmoid_gate_mul(x, gate))
    torch.testing.assert_close(q, ref_q, rtol=0, atol=0)
    torch.testing.assert_close(scale, ref_scale, rtol=1e-6, atol=1e-8)
