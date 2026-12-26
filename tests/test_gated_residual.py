"""Tests for tinyops.gated_residual against torch.addcmul."""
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
    (4, 8),
    (1024, 33),
    (1 << 20,),
    ((1 << 20) + 3,),
]
# (residual_shape, out_shape, gate_shape)
BROADCAST_CONFIGS = [
    ((2, 3, 8), (2, 3, 8), (2, 1, 8)),  # gate broadcast over seq (AdaRMS gate layout)
    ((2, 3, 8), (2, 3, 8), (1, 3, 8)),
    ((2, 3, 8), (2, 3, 8), (8,)),  # 1-D gate
    ((2, 3, 8), (1, 3, 8), (2, 1, 1)),  # all three broadcast differently
    ((4, 8), (4, 1), (1, 8)),
    ((5,), (1,), (5,)),
    ((2, 1, 4, 8), (2, 3, 4, 8), (3, 1, 1)),
    ((2, 3, 4), (2, 3, 4), ()),  # 0-d scalar gate
]
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _make_tensor(shape, dtype, device):
    return (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)


def _reference(residual, out, gate):
    return (residual.float() + out.float() * gate.float()).to(residual.dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_gated_residual(device, dtype, shape):
    torch.manual_seed(0)
    residual = _make_tensor(shape, dtype, device)
    out = _make_tensor(shape, dtype, device)
    gate = _make_tensor(shape, dtype, device)
    r_before, o_before, g_before = residual.clone(), out.clone(), gate.clone()

    y = tinyops.gated_residual(residual, out, gate)

    assert y.shape == residual.shape
    assert y.dtype == residual.dtype
    assert y.device == residual.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, _reference(residual, out, gate), **TOLERANCES[dtype])
    torch.testing.assert_close(residual, r_before, rtol=0, atol=0)
    torch.testing.assert_close(out, o_before, rtol=0, atol=0)
    torch.testing.assert_close(gate, g_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("r_shape,o_shape,g_shape", BROADCAST_CONFIGS, ids=str)
def test_gated_residual_broadcast(device, dtype, r_shape, o_shape, g_shape):
    torch.manual_seed(1)
    residual = _make_tensor(r_shape, dtype, device)
    out = _make_tensor(o_shape, dtype, device)
    gate = _make_tensor(g_shape, dtype, device)

    y = tinyops.gated_residual(residual, out, gate)

    expected = _reference(residual, out, gate)
    assert y.shape == expected.shape
    assert y.dtype == residual.dtype
    assert y.device == residual.device
    torch.testing.assert_close(y, expected, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_gated_residual_extreme_values(device, dtype):
    values = [-100.0, -20.0, -1.0, 0.0, 1.0, 20.0, 100.0]
    residual = torch.tensor(values, dtype=dtype, device=device)
    out = torch.tensor(list(reversed(values)), dtype=dtype, device=device)
    gate = torch.ones_like(residual)

    y = tinyops.gated_residual(residual, out, gate)

    torch.testing.assert_close(y, _reference(residual, out, gate), **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0,), (2, 0, 3)], ids=str)
def test_gated_residual_empty_tensor(device, shape):
    residual = torch.empty(shape, dtype=torch.float32, device=device)
    out = torch.empty(shape, dtype=torch.float32, device=device)
    gate = torch.empty(shape, dtype=torch.float32, device=device)

    y = tinyops.gated_residual(residual, out, gate)

    assert y.shape == shape
    assert y.dtype == residual.dtype
    assert y.device == residual.device


@pytest.mark.parametrize("device", DEVICES)
def test_gated_residual_rejects_non_contiguous(device):
    x = torch.randn(4, 4, dtype=torch.float32, device=device).t()
    y = torch.ones(4, 4, dtype=torch.float32, device=device)
    assert not x.is_contiguous()

    with pytest.raises(RuntimeError, match="residual must be contiguous"):
        tinyops.gated_residual(x, y, y)
    with pytest.raises(RuntimeError, match="out must be contiguous"):
        tinyops.gated_residual(y, x, y)
    with pytest.raises(RuntimeError, match="gate must be contiguous"):
        tinyops.gated_residual(y, y, x)


@pytest.mark.parametrize("dtype", [torch.int32, torch.float64], ids=str)
def test_gated_residual_rejects_unsupported_dtype(dtype):
    x = torch.arange(8, device="cpu").to(dtype)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.gated_residual(x, x, x)


def test_gated_residual_rejects_bad_inputs():
    x = torch.randn(4, 8, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="not broadcastable"):
        tinyops.gated_residual(x, x, torch.randn(4, 4, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.gated_residual(x, x.half(), x)
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.gated_residual(x, x, x.half())
    high_rank = torch.randn((1,) * 9, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="output rank must be <= 8"):
        tinyops.gated_residual(high_rank, high_rank, high_rank)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="out must be on the same device"):
            tinyops.gated_residual(x, x.to("cuda:0"), x)
        with pytest.raises(RuntimeError, match="gate must be on the same device"):
            tinyops.gated_residual(x, x, x.to("cuda:0"))


def test_torch_ops_namespace():
    torch.manual_seed(2)
    x = _make_tensor((4, 8), torch.float32, "cpu")
    o = _make_tensor((4, 8), torch.float32, "cpu")
    g = _make_tensor((4, 1), torch.float32, "cpu")
    torch.testing.assert_close(
        torch.ops.tinyops.gated_residual(x, o, g), _reference(x, o, g), **TOLERANCES[torch.float32]
    )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "r_shape,o_shape,g_shape",
    [
        ((1024, 1024), (1024, 1024), (1024, 1024)),
        ((4, 16, 256), (4, 16, 256), (4, 1, 256)),
    ],
    ids=str,
)
def test_gated_residual_cuda_graph_capture_replay(dtype, r_shape, o_shape, g_shape):
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    static_r = _make_tensor(r_shape, dtype, device)
    static_o = _make_tensor(o_shape, dtype, device)
    static_g = _make_tensor(g_shape, dtype, device)

    # Warm up on a side stream so capture does not include lazy initialization.
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.gated_residual(static_r, static_o, static_g)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.gated_residual(static_r, static_o, static_g)

    for seed in (1, 2):
        torch.manual_seed(seed)
        static_r.copy_(_make_tensor(r_shape, dtype, device))
        static_o.copy_(_make_tensor(o_shape, dtype, device))
        static_g.copy_(_make_tensor(g_shape, dtype, device))
        graph.replay()
        torch.testing.assert_close(
            static_y, _reference(static_r, static_o, static_g), **TOLERANCES[dtype]
        )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_gated_residual_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(4)
    r = _make_tensor(((1 << 20) + 3,), dtype, device)
    o = _make_tensor(((1 << 20) + 3,), dtype, device)
    g = _make_tensor(((1 << 20) + 3,), dtype, device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.gated_residual(r, o, g)
    stream.synchronize()

    torch.testing.assert_close(y, _reference(r, o, g), **TOLERANCES[dtype])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_gated_residual_broadcast_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(5)
    r = _make_tensor((4, 16, 256), dtype, device)
    o = _make_tensor((4, 16, 256), dtype, device)
    g = _make_tensor((4, 1, 256), dtype, device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.gated_residual(r, o, g)
    stream.synchronize()

    torch.testing.assert_close(y, _reference(r, o, g), **TOLERANCES[dtype])
