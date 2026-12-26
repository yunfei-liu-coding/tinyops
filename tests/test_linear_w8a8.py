"""Tests for tinyops.linear_w8a8 (W8A8 int8 GEMM + fused dequant/bias)."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
OUT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
BIAS_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: dict(rtol=1e-5, atol=1e-5),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")

# (M, N, K) shapes: CUTLASS path requires K % 16 == 0 and N % 16 == 0.
SHAPES = [
    (1, 1, 1),
    (4, 8, 8),
    (7, 17, 24),
    (33, 33, 33),
    (64, 64, 17),
    (64, 33, 128),
    (64, 64, 128),
    (17, 64, 128),
    (128, 128, 256),
    (256, 256, 256),
    (64, 128, 16),
]


def _ref_linear_w8a8(xq, xs, wq, ws, bias=None, out_dtype=torch.float32):
    M = xs.numel()
    x_flat = xq.reshape(M, xq.shape[-1])
    acc = x_flat.cpu().to(torch.int64) @ wq.cpu().to(torch.int64).t()
    acc = acc.to(torch.float32).to(xq.device)
    scale = xs.reshape(M, 1).float() * ws.reshape(1, -1).float()
    y = acc * scale
    if bias is not None:
        y = y + bias.float().reshape(1, -1)
    return y.to(out_dtype).reshape(*xq.shape[:-1], wq.shape[0])


def _make_inputs(shape, device, seed=0):
    torch.manual_seed(seed)
    M, N, K = shape
    xq = torch.randint(-127, 128, (M, K), dtype=torch.int8, device=device)
    xs = torch.rand(M, dtype=torch.float32, device=device) * 0.02 + 0.001
    wq = torch.randint(-127, 128, (N, K), dtype=torch.int8, device=device)
    ws = torch.rand(N, dtype=torch.float32, device=device) * 0.02 + 0.001
    return xq, xs, wq, ws


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_linear_w8a8_f32(device, shape):
    xq, xs, wq, ws = _make_inputs(shape, device)
    y = tinyops.linear_w8a8(xq, xs, wq, ws)
    ref = _ref_linear_w8a8(xq, xs, wq, ws)
    assert y.shape == ref.shape and y.dtype == torch.float32 and y.device == xq.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
@pytest.mark.parametrize("bias_dtype", [None, *BIAS_DTYPES], ids=str)
def test_linear_w8a8_out_and_bias_dtypes(device, out_dtype, bias_dtype):
    shape = (64, 64, 128) if device == "cuda:0" else (33, 33, 33)
    xq, xs, wq, ws = _make_inputs(shape, device, seed=1)
    bias = None
    if bias_dtype is not None:
        torch.manual_seed(2)
        bias = (torch.randn(shape[1], dtype=torch.float32, device=device) * 0.1).to(bias_dtype)
    y = tinyops.linear_w8a8(xq, xs, wq, ws, bias=bias, out_dtype=out_dtype)
    ref = _ref_linear_w8a8(xq, xs, wq, ws, bias=bias, out_dtype=out_dtype)
    assert y.dtype == out_dtype and y.shape == ref.shape
    torch.testing.assert_close(y, ref, **TOLERANCES[out_dtype])


@pytest.mark.parametrize("device", DEVICES)
def test_linear_w8a8_nd_input(device):
    torch.manual_seed(3)
    xq = torch.randint(-127, 128, (2, 3, 128), dtype=torch.int8, device=device)
    xs = torch.rand(2, 3, dtype=torch.float32, device=device) * 0.02 + 0.001
    wq = torch.randint(-127, 128, (64, 128), dtype=torch.int8, device=device)
    ws = torch.rand(64, dtype=torch.float32, device=device) * 0.02 + 0.001
    y = tinyops.linear_w8a8(xq, xs, wq, ws)
    ref = _ref_linear_w8a8(xq, xs, wq, ws)
    assert y.shape == (2, 3, 64)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])

    # 1-D x with 0-d per-token scale.
    x1 = xq[0, 0]
    s1 = xs[0, 0].reshape(())
    y1 = tinyops.linear_w8a8(x1, s1, wq, ws)
    ref1 = _ref_linear_w8a8(x1, s1, wq, ws)
    assert y1.shape == (64,)
    torch.testing.assert_close(y1, ref1, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_linear_w8a8_zero_dims(device):
    # K == 0: accumulator is 0 -> output is bias (or zero).
    xq = torch.empty(8, 0, dtype=torch.int8, device=device)
    xs = torch.empty(8, dtype=torch.float32, device=device)
    wq = torch.empty(16, 0, dtype=torch.int8, device=device)
    ws = torch.ones(16, dtype=torch.float32, device=device)
    bias = torch.arange(16, dtype=torch.float32, device=device)
    y = tinyops.linear_w8a8(xq, xs, wq, ws, bias=bias)
    assert y.shape == (8, 16)
    torch.testing.assert_close(y, bias.unsqueeze(0).expand(8, 16), rtol=0, atol=0)
    y0 = tinyops.linear_w8a8(xq, xs, wq, ws)
    torch.testing.assert_close(y0, torch.zeros(8, 16, device=device), rtol=0, atol=0)

    # M == 0 / N == 0.
    xq0 = torch.empty(0, 128, dtype=torch.int8, device=device)
    xs0 = torch.empty(0, dtype=torch.float32, device=device)
    wq1 = torch.zeros(64, 128, dtype=torch.int8, device=device)
    ws1 = torch.ones(64, dtype=torch.float32, device=device)
    y_empty = tinyops.linear_w8a8(xq0, xs0, wq1, ws1, out_dtype=torch.float16)
    assert y_empty.shape == (0, 64) and y_empty.dtype == torch.float16

    xq2 = torch.zeros(4, 128, dtype=torch.int8, device=device)
    xs2 = torch.ones(4, dtype=torch.float32, device=device)
    wq2 = torch.empty(0, 128, dtype=torch.int8, device=device)
    ws2 = torch.empty(0, dtype=torch.float32, device=device)
    y_empty2 = tinyops.linear_w8a8(xq2, xs2, wq2, ws2)
    assert y_empty2.shape == (4, 0)


def test_linear_w8a8_validation():
    xq, xs, wq, ws = _make_inputs((4, 8, 16), "cpu")
    bias = torch.zeros(8)
    with pytest.raises(RuntimeError, match="x_q must be int8"):
        tinyops.linear_w8a8(xq.float(), xs, wq, ws)
    with pytest.raises(RuntimeError, match="w_q must be int8"):
        tinyops.linear_w8a8(xq, xs, wq.float(), ws)
    with pytest.raises(RuntimeError, match="w_q must be 2-D"):
        tinyops.linear_w8a8(xq, xs, wq.reshape(-1), ws)
    with pytest.raises(RuntimeError, match="must match w_q K dim"):
        tinyops.linear_w8a8(xq, xs, torch.zeros(8, 32, dtype=torch.int8), ws)
    with pytest.raises(RuntimeError, match="x_scale must have shape"):
        tinyops.linear_w8a8(xq, torch.ones(3), wq, ws)
    with pytest.raises(RuntimeError, match="w_scale must have shape"):
        tinyops.linear_w8a8(xq, xs, wq, torch.ones(7))
    with pytest.raises(RuntimeError, match="scales must be float32"):
        tinyops.linear_w8a8(xq, xs.half(), wq, ws)
    with pytest.raises(RuntimeError, match="bias must have shape"):
        tinyops.linear_w8a8(xq, xs, wq, ws, bias=torch.zeros(7))
    with pytest.raises(RuntimeError, match="bias dtype"):
        tinyops.linear_w8a8(xq, xs, wq, ws, bias=torch.zeros(8, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="out_dtype must be"):
        tinyops.linear_w8a8(xq, xs, wq, ws, out_dtype=torch.int32)
    with pytest.raises(RuntimeError, match="x_q must be contiguous"):
        tinyops.linear_w8a8(xq.t(), xs, wq, ws)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.linear_w8a8(xq, xs, torch.zeros(8, 16, dtype=torch.int8, device="cuda:0"), ws)
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.linear_w8a8(xq, xs, wq, ws, bias=torch.zeros(8, device="cuda:0"))


def test_torch_ops_namespace():
    xq, xs, wq, ws = _make_inputs((33, 33, 33), "cpu", seed=4)
    y = torch.ops.tinyops.linear_w8a8(xq, xs, wq, ws, None, None)
    ref = _ref_linear_w8a8(xq, xs, wq, ws)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])


@requires_cuda
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
def test_linear_w8a8_cuda_graph_capture_replay(out_dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(5)
    static_xq = torch.randint(-127, 128, (128, 128), dtype=torch.int8, device=device)
    static_xs = torch.rand(128, dtype=torch.float32, device=device) * 0.02 + 0.001
    static_wq = torch.randint(-127, 128, (128, 128), dtype=torch.int8, device=device)
    static_ws = torch.rand(128, dtype=torch.float32, device=device) * 0.02 + 0.001
    static_bias = torch.randn(128, dtype=torch.float32, device=device) * 0.1

    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.linear_w8a8(
                static_xq, static_xs, static_wq, static_ws, static_bias, out_dtype=out_dtype
            )
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.linear_w8a8(
            static_xq, static_xs, static_wq, static_ws, static_bias, out_dtype=out_dtype
        )

    for seed in (1, 2):
        torch.manual_seed(seed)
        static_xq.copy_(torch.randint(-127, 128, (128, 128), dtype=torch.int8, device=device))
        static_xs.copy_(torch.rand(128, dtype=torch.float32, device=device) * 0.02 + 0.001)
        static_wq.copy_(torch.randint(-127, 128, (128, 128), dtype=torch.int8, device=device))
        static_ws.copy_(torch.rand(128, dtype=torch.float32, device=device) * 0.02 + 0.001)
        static_bias.copy_(torch.randn(128, dtype=torch.float32, device=device) * 0.1)
        graph.replay()
        ref = _ref_linear_w8a8(
            static_xq, static_xs, static_wq, static_ws, static_bias, out_dtype=out_dtype
        )
        torch.testing.assert_close(static_y, ref, **TOLERANCES[out_dtype])


@requires_cuda
def test_linear_w8a8_non_default_stream():
    device = torch.device("cuda:0")
    xq, xs, wq, ws = _make_inputs((256, 256, 256), device, seed=6)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.linear_w8a8(xq, xs, wq, ws, out_dtype=torch.float16)
    stream.synchronize()

    ref = _ref_linear_w8a8(xq, xs, wq, ws, out_dtype=torch.float16)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float16])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(4, 64, 128), (17, 33, 24), (1, 128, 256), (33, 33, 33)], ids=str)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
def test_linear_w8a8_out_param(device, shape, out_dtype):
    xq, xs, wq, ws = _make_inputs(shape, device, seed=7)
    ref = tinyops.linear_w8a8(xq, xs, wq, ws, out_dtype=out_dtype)
    out = torch.full_like(ref, 123.0)
    y = tinyops.linear_w8a8(xq, xs, wq, ws, out_dtype=out_dtype, out=out)
    assert y is out
    torch.testing.assert_close(y, ref, rtol=0, atol=0)

    # out dtype is taken from out when out_dtype is omitted.
    y2 = tinyops.linear_w8a8(xq, xs, wq, ws, out=out)
    torch.testing.assert_close(y2, ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_linear_w8a8_out_validation(device):
    xq, xs, wq, ws = _make_inputs((4, 16, 32), device)
    with pytest.raises(RuntimeError, match="out must have shape"):
        tinyops.linear_w8a8(xq, xs, wq, ws, out_dtype=torch.float32, out=torch.empty(4, 8, device=device))
    with pytest.raises(RuntimeError, match="out dtype must match"):
        tinyops.linear_w8a8(xq, xs, wq, ws, out_dtype=torch.float32, out=torch.empty(4, 16, dtype=torch.float16, device=device))
    with pytest.raises(RuntimeError, match="out must be contiguous"):
        tinyops.linear_w8a8(xq, xs, wq, ws, out_dtype=torch.float32, out=torch.empty(16, 4, device=device).t())
    if CUDA_AVAILABLE and device == "cpu":
        with pytest.raises(RuntimeError, match="out must be on the same device"):
            tinyops.linear_w8a8(xq, xs, wq, ws, out_dtype=torch.float32, out=torch.empty(4, 16, device="cuda:0"))
