"""Tests for int8 quantization / dequantization operators."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
OUT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _ref_quantize_rows(x: torch.Tensor):
    xf = x.float()
    absmax = xf.abs().amax(dim=-1)
    # Correctly rounded float32 scale (torch's CUDA scalar division can differ
    # by 1 ulp from round-to-nearest float32 division).
    scale = (absmax.double() / 127.0).float()
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(xf / safe.unsqueeze(-1)).clamp(-127, 127)
    q = torch.where(scale.unsqueeze(-1) > 0, q, torch.zeros_like(q))
    return q.to(torch.int8), scale


def _assert_quant_close(q, scale, q_ref, scale_ref):
    assert q.dtype == torch.int8
    assert scale.dtype == torch.float32
    assert q.shape == q_ref.shape
    assert scale.shape == scale_ref.shape
    torch.testing.assert_close(scale, scale_ref, rtol=0, atol=0)
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# quantize_per_token
# ---------------------------------------------------------------------------
QUANT_SHAPES = [
    (1,),
    (7,),
    (9,),
    (1023,),
    (4, 8),
    (1024, 33),
    (2, 3, 4),
    (5, 17, 129),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", QUANT_SHAPES, ids=str)
def test_quantize_per_token(device, dtype, shape):
    torch.manual_seed(0)
    x = (torch.randn(shape, dtype=torch.float32, device=device) * 3.0).to(dtype)
    x_before = x.clone()

    q, scale = tinyops.quantize_per_token(x)

    q_ref, scale_ref = _ref_quantize_rows(x)
    _assert_quant_close(q, scale, q_ref, scale_ref)
    assert q.device == x.device and scale.device == x.device
    assert q.is_contiguous() and scale.is_contiguous()
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_quantize_per_token_zero_rows(device, dtype):
    x = torch.zeros(4, 16, dtype=dtype, device=device)
    x[1, 5] = 2.0
    x[2, -1] = -1.0
    q, scale = tinyops.quantize_per_token(x)

    assert torch.all(q[0] == 0) and scale[0].item() == 0.0
    assert torch.all(q[3] == 0) and scale[3].item() == 0.0
    assert scale[1].item() == pytest.approx(2.0 / 127.0)
    assert q[1, 5].item() == 127
    assert q[2, -1].item() == -127
    q_ref, scale_ref = _ref_quantize_rows(x)
    _assert_quant_close(q, scale, q_ref, scale_ref)


@pytest.mark.parametrize("device", DEVICES)
def test_quantize_per_token_extreme_values(device):
    values = torch.tensor(
        [[127.0, -127.0, 0.0, 1.0, -1.0], [1e-30, -1e-30, 0.0, 0.0, 0.0]],
        dtype=torch.float32,
        device=device,
    )
    q, scale = tinyops.quantize_per_token(values)
    q_ref, scale_ref = _ref_quantize_rows(values)
    _assert_quant_close(q, scale, q_ref, scale_ref)
    assert q[0, 0].item() == 127 and q[0, 1].item() == -127


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0,), (0, 8), (2, 0, 3)], ids=str)
def test_quantize_per_token_empty(device, shape):
    x = torch.empty(shape, dtype=torch.float32, device=device)
    q, scale = tinyops.quantize_per_token(x)
    assert q.shape == shape and q.dtype == torch.int8
    assert scale.shape == shape[:-1] and scale.dtype == torch.float32


@pytest.mark.parametrize("device", DEVICES)
def test_quantize_per_token_k_zero(device):
    x = torch.empty(3, 0, dtype=torch.float32, device=device)
    q, scale = tinyops.quantize_per_token(x)
    assert q.shape == (3, 0)
    assert scale.shape == (3,)
    torch.testing.assert_close(scale, torch.zeros(3, device=device), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_quantize_per_token_validation(device):
    with pytest.raises(RuntimeError, match="at least 1 dimension"):
        tinyops.quantize_per_token(torch.tensor(1.0, device=device))
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.quantize_per_token(torch.arange(8, dtype=torch.int32, device=device))
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.quantize_per_token(torch.arange(8, dtype=torch.float64, device=device))
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.quantize_per_token(torch.randn(4, 8, device=device).t())


# ---------------------------------------------------------------------------
# quantize_per_channel
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(1, 1), (3, 7), (64, 128), (33, 1025)], ids=str)
def test_quantize_per_channel(device, dtype, shape):
    torch.manual_seed(1)
    w = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    w_before = w.clone()

    q, scale = tinyops.quantize_per_channel(w)

    q_ref, scale_ref = _ref_quantize_rows(w)
    _assert_quant_close(q, scale, q_ref, scale_ref)
    assert scale.shape == (shape[0],)
    torch.testing.assert_close(w, w_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_quantize_per_channel_validation(device):
    with pytest.raises(RuntimeError, match="must be 2-D"):
        tinyops.quantize_per_channel(torch.randn(8, device=device))
    with pytest.raises(RuntimeError, match="must be 2-D"):
        tinyops.quantize_per_channel(torch.randn(2, 3, 4, device=device))
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.quantize_per_channel(torch.randn(4, 8, device=device).t())
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.quantize_per_channel(torch.zeros(4, 8, dtype=torch.int8, device=device))


# ---------------------------------------------------------------------------
# dequantize
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(7,), (4, 8), (1024, 33), (2, 3, 4)], ids=str)
def test_dequantize_per_row(device, out_dtype, shape):
    torch.manual_seed(2)
    q = torch.randint(-127, 128, shape, dtype=torch.int8, device=device)
    scale_shape = shape[:-1]
    scale = torch.rand(scale_shape, dtype=torch.float32, device=device) * 0.05 + 0.001

    y = tinyops.dequantize(q, scale, out_dtype=out_dtype)

    ref = (q.float() * scale.unsqueeze(-1)).to(out_dtype)
    assert y.shape == shape and y.dtype == out_dtype and y.device == q.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
@pytest.mark.parametrize("scale_shape", [(), (1,)], ids=str)
def test_dequantize_per_tensor(device, out_dtype, scale_shape):
    torch.manual_seed(3)
    q = torch.randint(-127, 128, (5, 33), dtype=torch.int8, device=device)
    scale = torch.tensor(0.02, dtype=torch.float32, device=device).reshape(scale_shape)

    y = tinyops.dequantize(q, scale, out_dtype=out_dtype)

    ref = (q.float() * scale.float()).to(out_dtype)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)


def test_dequantize_default_dtype():
    q = torch.randint(-127, 128, (4, 8), dtype=torch.int8)
    scale = torch.full((4,), 0.5)
    y = tinyops.dequantize(q, scale)
    assert y.dtype == torch.float32
    torch.testing.assert_close(y, q.float() * scale.unsqueeze(-1), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0,), (0, 8), (2, 0, 3)], ids=str)
def test_dequantize_empty(device, shape):
    q = torch.empty(shape, dtype=torch.int8, device=device)
    scale = torch.empty(shape[:-1], dtype=torch.float32, device=device)
    y = tinyops.dequantize(q, scale, out_dtype=torch.float16)
    assert y.shape == shape and y.dtype == torch.float16


def test_dequantize_validation():
    q = torch.randint(-127, 128, (4, 8), dtype=torch.int8)
    scale = torch.ones(4)
    with pytest.raises(RuntimeError, match="q must be int8"):
        tinyops.dequantize(q.float(), scale)
    with pytest.raises(RuntimeError, match="q must be contiguous"):
        tinyops.dequantize(q.t(), scale)
    with pytest.raises(RuntimeError, match="scale must be float32"):
        tinyops.dequantize(q, scale.half())
    with pytest.raises(RuntimeError, match="scale must have shape"):
        tinyops.dequantize(q, torch.ones(3))
    with pytest.raises(RuntimeError, match="scale must have shape"):
        tinyops.dequantize(q, torch.ones(4, 8))
    with pytest.raises(RuntimeError, match="out_dtype must be"):
        tinyops.dequantize(q, scale, out_dtype=torch.int32)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.dequantize(q, torch.ones(4, device="cuda:0"))


# ---------------------------------------------------------------------------
# namespace / stream / graph
# ---------------------------------------------------------------------------
def test_torch_ops_namespace():
    torch.manual_seed(4)
    x = torch.randn(4, 8)
    q, scale = torch.ops.tinyops.quantize_per_token(x)
    q_ref, scale_ref = _ref_quantize_rows(x)
    _assert_quant_close(q, scale, q_ref, scale_ref)

    w = torch.randn(6, 8)
    wq, ws = torch.ops.tinyops.quantize_per_channel(w)
    wq_ref, ws_ref = _ref_quantize_rows(w)
    _assert_quant_close(wq, ws, wq_ref, ws_ref)

    y = torch.ops.tinyops.dequantize(wq, ws, out_dtype=torch.bfloat16)
    torch.testing.assert_close(y, (wq.float() * ws.unsqueeze(-1)).to(torch.bfloat16), rtol=0, atol=0)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_quantize_cuda_graph_capture_replay(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(5)
    static_x = torch.randn(256, 128, dtype=torch.float32, device=device).to(dtype)
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.quantize_per_token(static_x)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_q, static_scale = tinyops.quantize_per_token(static_x)

    for seed in (1, 2):
        torch.manual_seed(seed)
        new_x = torch.randn(256, 128, dtype=torch.float32, device=device).to(dtype)
        static_x.copy_(new_x)
        graph.replay()
        q_ref, scale_ref = _ref_quantize_rows(static_x)
        _assert_quant_close(static_q, static_scale, q_ref, scale_ref)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_dequantize_cuda_graph_capture_replay(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(6)
    static_q = torch.randint(-127, 128, (256, 128), dtype=torch.int8, device=device)
    static_scale = torch.rand(256, dtype=torch.float32, device=device) * 0.05 + 0.001
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.dequantize(static_q, static_scale, out_dtype=dtype)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.dequantize(static_q, static_scale, out_dtype=dtype)

    for seed in (1, 2):
        torch.manual_seed(seed)
        static_q.copy_(torch.randint(-127, 128, (256, 128), dtype=torch.int8, device=device))
        static_scale.copy_(torch.rand(256, dtype=torch.float32, device=device) * 0.05 + 0.001)
        graph.replay()
        ref = (static_q.float() * static_scale.unsqueeze(-1)).to(dtype)
        torch.testing.assert_close(static_y, ref, rtol=0, atol=0)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_quantize_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(7)
    x = (torch.randn((1 << 18) + 3, dtype=torch.float32, device=device)).to(dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        q, scale = tinyops.quantize_per_token(x)
        y = tinyops.dequantize(q, scale, out_dtype=dtype)
    stream.synchronize()

    q_ref, scale_ref = _ref_quantize_rows(x)
    _assert_quant_close(q, scale, q_ref, scale_ref)
    torch.testing.assert_close(y, (q.float() * scale.unsqueeze(-1)).to(dtype), rtol=0, atol=0)
