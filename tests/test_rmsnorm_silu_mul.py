"""Tests for tinyops.rmsnorm_silu_mul against PyTorch's reference implementation."""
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
EPS = 1e-6
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _make_inputs(shape, dtype, device):
    hidden = shape[-1]
    x = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    gate = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    weight = (torch.randn(hidden, dtype=torch.float32, device=device) * 0.1 + 1.0).to(dtype)
    return x, gate, weight


def _reference(x, gate, weight, eps=EPS):
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * weight.float() * F.silu(gate.float())).to(x.dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_rmsnorm_silu_mul(device, dtype, shape):
    torch.manual_seed(0)
    x, gate, weight = _make_inputs(shape, dtype, device)
    x_before, gate_before, w_before = x.clone(), gate.clone(), weight.clone()

    y = tinyops.rmsnorm_silu_mul(x, gate, weight, EPS)

    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, _reference(x, gate, weight), **TOLERANCES[dtype])
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)
    torch.testing.assert_close(gate, gate_before, rtol=0, atol=0)
    torch.testing.assert_close(weight, w_before, rtol=0, atol=0)


def test_rmsnorm_silu_mul_default_eps():
    torch.manual_seed(1)
    x, gate, weight = _make_inputs((4, 128), torch.float32, "cpu")
    y = tinyops.rmsnorm_silu_mul(x, gate, weight)
    torch.testing.assert_close(y, _reference(x, gate, weight, 1e-6), **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("eps", [1e-6, 1e-5, 1e-3], ids=str)
def test_rmsnorm_silu_mul_eps_values(device, eps):
    torch.manual_seed(1)
    x, gate, weight = _make_inputs((4, 128), torch.float32, device)
    y = tinyops.rmsnorm_silu_mul(x, gate, weight, eps)
    torch.testing.assert_close(
        y, _reference(x, gate, weight, eps), **TOLERANCES[torch.float32]
    )


@pytest.mark.parametrize("device", DEVICES)
def test_rmsnorm_silu_mul_zero_rows(device):
    x = torch.empty((0, 512), dtype=torch.float32, device=device)
    gate = torch.empty((0, 512), dtype=torch.float32, device=device)
    weight = torch.ones(512, dtype=torch.float32, device=device)
    y = tinyops.rmsnorm_silu_mul(x, gate, weight, EPS)
    assert y.shape == (0, 512)
    assert y.dtype == x.dtype
    assert y.device == x.device


@pytest.mark.parametrize("device", DEVICES)
def test_rmsnorm_silu_mul_rejects_non_contiguous_x(device):
    x = torch.randn(8, 16, dtype=torch.float32, device=device).t()
    gate = torch.randn(16, 8, dtype=torch.float32, device=device)
    weight = torch.ones(8, dtype=torch.float32, device=device)
    assert not x.is_contiguous()
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.rmsnorm_silu_mul(x, gate, weight, EPS)


@pytest.mark.parametrize("device", DEVICES)
def test_rmsnorm_silu_mul_rejects_non_contiguous_gate(device):
    x = torch.randn(4, 8, dtype=torch.float32, device=device)
    gate = torch.randn(8, 4, dtype=torch.float32, device=device).t()
    weight = torch.ones(8, dtype=torch.float32, device=device)
    assert not gate.is_contiguous()
    with pytest.raises(RuntimeError, match="gate must be contiguous"):
        tinyops.rmsnorm_silu_mul(x, gate, weight, EPS)


@pytest.mark.parametrize("device", DEVICES)
def test_rmsnorm_silu_mul_rejects_non_contiguous_weight(device):
    x = torch.randn(4, 8, dtype=torch.float32, device=device)
    gate = torch.randn(4, 8, dtype=torch.float32, device=device)
    weight = torch.randn(16, dtype=torch.float32, device=device)[::2]
    assert not weight.is_contiguous()
    with pytest.raises(RuntimeError, match="weight must be contiguous"):
        tinyops.rmsnorm_silu_mul(x, gate, weight, EPS)


def test_rmsnorm_silu_mul_rejects_bad_shapes():
    x = torch.randn(4, 8, dtype=torch.float32)
    gate = torch.randn(4, 8, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="does not match hidden size"):
        tinyops.rmsnorm_silu_mul(x, gate, torch.ones(7), EPS)
    with pytest.raises(RuntimeError, match="weight must be 1-D"):
        tinyops.rmsnorm_silu_mul(x, gate, torch.ones(2, 4), EPS)
    with pytest.raises(RuntimeError, match="gate must have the same shape"):
        tinyops.rmsnorm_silu_mul(x, torch.randn(4, 4), torch.ones(8), EPS)


def test_rmsnorm_silu_mul_rejects_dtype_and_device_mismatch():
    x = torch.randn(4, 8, dtype=torch.float32)
    gate = torch.randn(4, 8, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="gate must have the same dtype"):
        tinyops.rmsnorm_silu_mul(x, gate.half(), torch.ones(8), EPS)
    with pytest.raises(RuntimeError, match="weight must have the same dtype"):
        tinyops.rmsnorm_silu_mul(x, gate, torch.ones(8, dtype=torch.float16), EPS)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="gate must be on the same device"):
            tinyops.rmsnorm_silu_mul(x, gate.to("cuda:0"), torch.ones(8), EPS)
        with pytest.raises(RuntimeError, match="weight must be on the same device"):
            tinyops.rmsnorm_silu_mul(x, gate, torch.ones(8, device="cuda:0"), EPS)


def test_rmsnorm_silu_mul_rejects_bad_inputs():
    with pytest.raises(RuntimeError, match="at least 1 dimension"):
        tinyops.rmsnorm_silu_mul(torch.tensor(1.0), torch.tensor(1.0), torch.ones(1), EPS)
    with pytest.raises(RuntimeError, match="normalized dimension must be > 0"):
        tinyops.rmsnorm_silu_mul(torch.empty(2, 0), torch.empty(2, 0), torch.empty(0), EPS)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.rmsnorm_silu_mul(
            torch.arange(8, dtype=torch.int32).reshape(2, 4),
            torch.arange(8, dtype=torch.int32).reshape(2, 4),
            torch.ones(4, dtype=torch.int32),
            EPS,
        )
    with pytest.raises(RuntimeError, match="eps must be non-negative"):
        tinyops.rmsnorm_silu_mul(torch.randn(2, 4), torch.randn(2, 4), torch.ones(4), -1.0)


def test_torch_ops_namespace():
    torch.manual_seed(2)
    x, gate, weight = _make_inputs((4, 16), torch.float32, "cpu")
    torch.testing.assert_close(
        torch.ops.tinyops.rmsnorm_silu_mul(x, gate, weight, EPS),
        _reference(x, gate, weight),
        **TOLERANCES[torch.float32],
    )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(256, 4096), (5, 1023)], ids=str)
def test_rmsnorm_silu_mul_cuda_graph_capture_replay(dtype, shape):
    device = torch.device("cuda:0")
    torch.manual_seed(2)
    static_x, static_gate, static_w = _make_inputs(shape, dtype, device)

    # Warm up on a side stream so capture does not include lazy initialization.
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.rmsnorm_silu_mul(static_x, static_gate, static_w, EPS)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.rmsnorm_silu_mul(static_x, static_gate, static_w, EPS)

    for seed in (1, 2):
        torch.manual_seed(seed)
        new_x, new_gate, new_w = _make_inputs(shape, dtype, device)
        static_x.copy_(new_x)
        static_gate.copy_(new_gate)
        static_w.copy_(new_w)
        graph.replay()
        torch.testing.assert_close(
            static_y, _reference(static_x, static_gate, static_w), **TOLERANCES[dtype]
        )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_rmsnorm_silu_mul_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    x, gate, weight = _make_inputs((512, 4096), dtype, device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.rmsnorm_silu_mul(x, gate, weight, EPS)
    stream.synchronize()

    torch.testing.assert_close(y, _reference(x, gate, weight), **TOLERANCES[dtype])
