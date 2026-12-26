"""Tests for tinyops.flow_update (pi0.5 flow-matching Euler step y = x + dt * v)."""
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
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _reference(x, v, dt):
    return (x.float() + dt * v.float()).to(x.dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "shape",
    [(), (0,), (1,), (2, 3), (4, 257), (2, 3, 4, 33)],
    ids=str,
)
@pytest.mark.parametrize("dt", [0.0, 1.0, -0.5, 0.1, 1.0 / 3.0], ids=str)
def test_flow_update(device, dtype, shape, dt):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32, device=device).to(dtype)
    v = torch.randn(shape, dtype=torch.float32, device=device).to(dtype)
    x0, v0 = x.clone(), v.clone()

    out = tinyops.flow_update(x, v, dt)

    ref = _reference(x, v, dt)
    assert out.shape == x.shape
    assert out.dtype == x.dtype and out.device == x.device
    assert out.is_contiguous()
    torch.testing.assert_close(out, ref, **TOLERANCES[dtype])
    torch.testing.assert_close(x, x0, rtol=0, atol=0)
    torch.testing.assert_close(v, v0, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_flow_update_dt_zero_and_one(device, dtype):
    torch.manual_seed(1)
    x = torch.randn(3, 17, dtype=torch.float32, device=device).to(dtype)
    v = torch.randn(3, 17, dtype=torch.float32, device=device).to(dtype)
    torch.testing.assert_close(tinyops.flow_update(x, v, 0.0), x, rtol=0, atol=0)
    torch.testing.assert_close(
        tinyops.flow_update(x, v, 1.0), _reference(x, v, 1.0), **TOLERANCES[dtype]
    )


def test_flow_update_euler_loop_matches_closed_form():
    torch.manual_seed(2)
    x0 = torch.randn(2, 4, 8, dtype=torch.float32)
    vs = [torch.randn(2, 4, 8, dtype=torch.float32) for _ in range(10)]
    x = x0.clone()
    dt = 0.1
    for v in vs:
        x = tinyops.flow_update(x, v, dt)
    expected = x0 + sum(dt * v for v in vs)
    torch.testing.assert_close(x, expected, rtol=1e-5, atol=1e-5)


def test_flow_update_torch_ops_namespace():
    x = torch.randn(2, 3, dtype=torch.float32)
    v = torch.randn(2, 3, dtype=torch.float32)
    out = torch.ops.tinyops.flow_update(x, v, 0.25)
    ref = _reference(x, v, 0.25)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_flow_update_validation():
    x = torch.randn(2, 4, dtype=torch.float32)
    v = torch.randn(2, 4, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.flow_update(x.t(), v.t(), 0.5)
    with pytest.raises(RuntimeError, match="v must be contiguous"):
        tinyops.flow_update(x, torch.randn(4, 2, dtype=torch.float32).t(), 0.5)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.flow_update(x.int(), v.int(), 0.5)
    with pytest.raises(RuntimeError, match="v must have the same dtype"):
        tinyops.flow_update(x, v.half(), 0.5)
    with pytest.raises(RuntimeError, match="v shape must match x shape"):
        tinyops.flow_update(x, torch.randn(2, 5, dtype=torch.float32), 0.5)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="v must be on the same device"):
            tinyops.flow_update(x, v.to("cuda:0"), 0.5)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_flow_update_cuda_graph_and_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    static_x = torch.randn(4, 64, dtype=torch.float32, device=device).to(dtype)
    static_v = torch.randn(4, 64, dtype=torch.float32, device=device).to(dtype)

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.flow_update(static_x, static_v, 0.1)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = tinyops.flow_update(static_x, static_v, 0.1)

    static_x.copy_(torch.randn_like(static_x))
    static_v.copy_(torch.randn_like(static_v))
    graph.replay()
    ref = _reference(static_x, static_v, 0.1)
    torch.testing.assert_close(static_out, ref, **TOLERANCES[dtype])

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        out = tinyops.flow_update(static_x, static_v, 0.1)
    stream.synchronize()
    torch.testing.assert_close(out, ref, **TOLERANCES[dtype])

    side2 = torch.cuda.Stream(device=device)
    side2.wait_stream(torch.cuda.current_stream(device))
    out2 = tinyops.flow_update(static_x, static_v, 0.1, stream=side2)
    side2.synchronize()
    torch.testing.assert_close(out2, ref, **TOLERANCES[dtype])
