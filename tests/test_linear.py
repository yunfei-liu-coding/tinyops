"""Tests for tinyops.linear against an fp32 PyTorch reference."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOL = {
    torch.float32: dict(rtol=1e-4, atol=1e-4),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _reference(x, weight, bias=None):
    out = x.float() @ weight.float().T
    if bias is not None:
        out = out + bias.float()
    return out.to(x.dtype)


def _make_inputs(x_shape, out_features, in_features, dtype, device, *, with_bias, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(*x_shape, in_features, device=device, dtype=torch.float32).to(dtype)
    weight = torch.randn(out_features, in_features, device=device, dtype=torch.float32).to(dtype)
    bias = (
        torch.randn(out_features, device=device, dtype=torch.float32).to(dtype)
        if with_bias
        else None
    )
    return x, weight, bias


# --------------------------------------------------------------------------- #
# Correctness
# --------------------------------------------------------------------------- #
SHAPES = [
    # (x_shape, out_features, in_features)
    ((1,), 16, 16),           # 1-D x, aligned small-M CUTLASS path
    ((4,), 8, 8),
    ((1, 16), 16, 16),        # M = 1 decode, aligned
    ((4, 32), 32, 64),
    ((37, 48), 48, 32),       # M > 32 large CUTLASS path
    ((3, 5), 7, 7),           # odd shapes -> naive fallback
    ((16, 256), 256, 128),    # small-M split-K path
    ((32, 128), 128, 64),     # small-M split-K path (all dtypes)
    ((129, 130), 130, 128),   # large path with M tail
    ((2, 5, 16), 24, 32),     # 3-D x
    ((2, 3, 4, 8), 16, 8),    # 4-D x
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("with_bias", [False, True], ids=["nobias", "bias"])
def test_linear(device, dtype, shape, with_bias):
    x_shape, out_features, in_features = shape
    x, weight, bias = _make_inputs(
        x_shape, out_features, in_features, dtype, device, with_bias=with_bias
    )
    y = tinyops.linear(x, weight, bias)
    expected_shape = tuple(x_shape) + (out_features,)
    assert y.shape == expected_shape
    assert y.dtype == dtype and y.device == x.device and y.is_contiguous()
    torch.testing.assert_close(y.cpu(), _reference(x, weight, bias).cpu(), **TOL[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_linear_unaligned_pointer_fallback(device, dtype):
    # Contiguous tensors with a storage offset are not 16-byte aligned, so the
    # CUDA path must fall back to the naive kernel and still be correct.
    torch.manual_seed(1)
    x_base = torch.randn(4 * 16 + 1, device=device, dtype=torch.float32).to(dtype)
    w_base = torch.randn(16 * 16 + 1, device=device, dtype=torch.float32).to(dtype)
    x = x_base[1:].view(4, 16)
    weight = w_base[1:].view(16, 16)
    assert x.is_contiguous() and weight.is_contiguous()
    bias = torch.randn(16, device=device, dtype=torch.float32).to(dtype)
    y = tinyops.linear(x, weight, bias)
    torch.testing.assert_close(y.cpu(), _reference(x, weight, bias).cpu(), **TOL[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_linear_empty_dimensions(device, dtype):
    torch.manual_seed(2)
    # M = 0
    x = torch.empty(0, 8, device=device, dtype=dtype)
    weight = torch.randn(16, 8, device=device, dtype=torch.float32).to(dtype)
    bias = torch.randn(16, device=device, dtype=torch.float32).to(dtype)
    y = tinyops.linear(x, weight, bias)
    assert y.shape == (0, 16)
    # N = 0
    x = torch.randn(3, 8, device=device, dtype=torch.float32).to(dtype)
    weight = torch.empty(0, 8, device=device, dtype=dtype)
    y = tinyops.linear(x, weight, None)
    assert y.shape == (3, 0)
    # K = 0 -> zeros (+ bias broadcast)
    x = torch.empty(2, 3, 0, device=device, dtype=dtype)
    weight = torch.empty(16, 0, device=device, dtype=dtype)
    y = tinyops.linear(x, weight, None)
    torch.testing.assert_close(y, torch.zeros(2, 3, 16, device=device, dtype=dtype))
    y = tinyops.linear(x, weight, bias)
    expected = bias.view(1, 1, 16).expand(2, 3, 16)
    torch.testing.assert_close(y, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [((4, 64), 16, 64), ((3, 7), 5, 7)], ids=["aligned", "odd"])
def test_linear_bias_cancellation(device, dtype, shape):
    # Large GEMM result cancelled by a negative bias: the bias must be added in
    # fp32 before the single output rounding, otherwise the small residual is
    # lost to the coarse ulp of the large pre-bias value.
    x_shape, out_features, in_features = shape
    x = torch.full((*x_shape, in_features), 10.125, device=device, dtype=dtype)
    x[..., 0] = 1.0078125
    weight = torch.ones(out_features, in_features, device=device, dtype=dtype)
    bias = torch.full((out_features,), -640.0, device=device, dtype=dtype)
    y = tinyops.linear(x, weight, bias)
    torch.testing.assert_close(y.cpu(), _reference(x, weight, bias).cpu(), **TOL[dtype])


@pytest.mark.parametrize("device", DEVICES)
def test_linear_output_is_fresh_tensor(device):
    x, weight, bias = _make_inputs((4, 16), 8, 16, torch.float32, device, with_bias=True)
    y = tinyops.linear(x, weight, bias)
    assert y.data_ptr() not in {x.data_ptr(), weight.data_ptr(), bias.data_ptr()}


# --------------------------------------------------------------------------- #
# Validation and namespace
# --------------------------------------------------------------------------- #
def test_linear_rejects_bad_inputs():
    x = torch.randn(4, 16)
    weight = torch.randn(8, 16)
    bias = torch.randn(8)

    with pytest.raises(RuntimeError, match="x must have at least 1 dimension"):
        tinyops.linear(torch.tensor(1.0), weight, bias)
    with pytest.raises(RuntimeError, match="weight must be 2-D"):
        tinyops.linear(x, weight.view(8, 4, 4), bias)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.linear(x.int(), weight.int(), bias.int())
    with pytest.raises(RuntimeError, match="weight dtype"):
        tinyops.linear(x, weight.double(), bias)
    with pytest.raises(RuntimeError, match="weight K dim"):
        tinyops.linear(x, torch.randn(8, 8), bias)
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        x_nc = torch.randn(4, 32)[:, ::2]
        assert not x_nc.is_contiguous()
        tinyops.linear(x_nc, weight, bias)
    with pytest.raises(RuntimeError, match="weight must be contiguous"):
        w_nc = torch.randn(8, 32)[:, ::2]
        assert not w_nc.is_contiguous()
        tinyops.linear(x, w_nc, bias)
    with pytest.raises(RuntimeError, match="bias must be 1-D"):
        tinyops.linear(x, weight, bias.view(8, 1))
    with pytest.raises(RuntimeError, match="bias length"):
        tinyops.linear(x, weight, torch.randn(7))
    with pytest.raises(RuntimeError, match="bias dtype"):
        tinyops.linear(x, weight, bias.half())
    with pytest.raises(RuntimeError, match="bias must be contiguous"):
        bias_nc = torch.randn(16)[::2]
        assert not bias_nc.is_contiguous()
        tinyops.linear(x, weight, bias_nc)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.linear(x, weight.to("cuda:0"), bias)
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.linear(x.to("cuda:0"), weight.to("cuda:0"), bias)


def test_torch_ops_namespace():
    torch.manual_seed(3)
    x = torch.randn(5, 16)
    weight = torch.randn(8, 16)
    y = torch.ops.tinyops.linear(x, weight, None)
    torch.testing.assert_close(y, _reference(x, weight, None), **TOL[torch.float32])
    bias = torch.randn(8)
    y = torch.ops.tinyops.linear(x, weight, bias)
    torch.testing.assert_close(y, _reference(x, weight, bias), **TOL[torch.float32])


# --------------------------------------------------------------------------- #
# CUDA Graph and non-default stream
# --------------------------------------------------------------------------- #
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("m", [1, 64], ids=["decode", "prefill"])
def test_linear_cuda_graph_capture_replay(dtype, m):
    device = torch.device("cuda:0")
    out_features, in_features = 128, 64
    static_x = torch.randn(m, in_features, device=device, dtype=torch.float32).to(dtype)
    static_w = torch.randn(out_features, in_features, device=device, dtype=torch.float32).to(dtype)
    static_b = torch.randn(out_features, device=device, dtype=torch.float32).to(dtype)

    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            tinyops.linear(static_x, static_w, static_b)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = tinyops.linear(static_x, static_w, static_b)

    for seed in (11, 12):
        torch.manual_seed(seed)
        static_x.copy_(torch.randn(m, in_features, device=device, dtype=torch.float32).to(dtype))
        static_w.copy_(
            torch.randn(out_features, in_features, device=device, dtype=torch.float32).to(dtype)
        )
        static_b.copy_(torch.randn(out_features, device=device, dtype=torch.float32).to(dtype))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out.cpu(), _reference(static_x, static_w, static_b).cpu(), **TOL[dtype]
        )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_linear_non_default_stream(dtype):
    device = torch.device("cuda:0")
    x, weight, bias = _make_inputs((40, 64), 48, 32, dtype, device, with_bias=True)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        y = tinyops.linear(x, weight, bias)
    stream.synchronize()
    torch.testing.assert_close(y.cpu(), _reference(x, weight, bias).cpu(), **TOL[dtype])
