"""Tests for tinyops.linear_w4a16 (AWQ W4A16 GEMM + fused bias)."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
X_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
OUT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
BIAS_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: dict(rtol=1e-4, atol=2e-4),
    torch.float16: dict(rtol=2e-3, atol=2e-2),
    torch.bfloat16: dict(rtol=2e-2, atol=5e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")

AWQ_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]

# (M, N, K, group_size)
SHAPES = [
    (1, 8, 8, 8),
    (3, 16, 32, 16),
    (7, 24, 64, 32),
    (16, 64, 128, 128),
    (17, 64, 128, 64),
    (33, 72, 96, 32),
    (64, 64, 128, 128),
    (65, 40, 64, 64),
    (128, 128, 256, 64),
    (5, 16, 27, 9),  # odd K, group_size not a multiple of 32
    (9, 32, 40, 8),  # group_size smaller than BK
    (2, 56, 128, 128),
]


def _ref_dequant_w(qweight, scales, qzeros):
    K, J = qweight.shape
    groups = scales.shape[0]
    G = K // groups
    N = J * 8
    order = torch.tensor(AWQ_ORDER, dtype=torch.int64, device=qweight.device)
    q = ((qweight.to(torch.int64).unsqueeze(-1) >> (4 * order)) & 0xF).reshape(K, N)
    zp = ((qzeros.to(torch.int64).unsqueeze(-1) >> (4 * order)) & 0xF).reshape(groups, N)
    w = (q.float() - zp.float().repeat_interleave(G, dim=0)) * scales.float().repeat_interleave(
        G, dim=0
    )
    return w.to(scales.dtype).t().contiguous()  # (N, K)


def _ref_linear_w4a16(x, qweight, scales, qzeros, bias=None, out_dtype=torch.float32):
    w = _ref_dequant_w(qweight, scales, qzeros)  # (N, K) in scales dtype
    wf = w.float()
    if x.dtype != torch.float32:
        wf = wf.to(x.dtype).float()
    xf = x.float()
    M = xf.numel() // xf.shape[-1]
    y = xf.reshape(M, -1) @ wf.t()
    if bias is not None:
        y = y + bias.float().reshape(1, -1)
    return y.to(out_dtype).reshape(*x.shape[:-1], w.shape[0])


def _make_inputs(shape, x_dtype, device, seed=0, symmetric=False):
    torch.manual_seed(seed)
    M, N, K, G = shape
    x = (torch.randn(M, K, dtype=torch.float32, device=device) * 0.5).to(x_dtype)
    w = (torch.randn(N, K, dtype=torch.float32, device=device) * 0.5).to(x_dtype)
    qweight, scales, qzeros = tinyops.quantize_awq_weight(w, G, symmetric=symmetric)
    return x, qweight, scales, qzeros


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("x_dtype", X_DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_linear_w4a16(device, x_dtype, shape):
    x, qw, sc, qz = _make_inputs(shape, x_dtype, device, seed=0)
    y = tinyops.linear_w4a16(x, qw, sc, qz)
    ref = _ref_linear_w4a16(x, qw, sc, qz)
    assert y.shape == ref.shape and y.dtype == torch.float32 and y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
@pytest.mark.parametrize("bias_dtype", [None, *BIAS_DTYPES], ids=str)
def test_linear_w4a16_out_and_bias_dtypes(device, out_dtype, bias_dtype):
    x_dtype = torch.float16 if out_dtype == torch.float16 else torch.bfloat16
    shape = (64, 64, 128, 128) if device == "cuda:0" else (33, 32, 64, 32)
    x, qw, sc, qz = _make_inputs(shape, x_dtype, device, seed=1)
    bias = None
    if bias_dtype is not None:
        torch.manual_seed(2)
        bias = (torch.randn(shape[1], dtype=torch.float32, device=device) * 0.1).to(bias_dtype)
    y = tinyops.linear_w4a16(x, qw, sc, qz, bias=bias, out_dtype=out_dtype)
    ref = _ref_linear_w4a16(x, qw, sc, qz, bias=bias, out_dtype=out_dtype)
    assert y.dtype == out_dtype and y.shape == ref.shape
    torch.testing.assert_close(y, ref, **TOLERANCES[out_dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16], ids=str)
def test_linear_w4a16_symmetric_weights(device, x_dtype):
    x, qw, sc, qz = _make_inputs((17, 64, 128, 64), x_dtype, device, seed=3, symmetric=True)
    y = tinyops.linear_w4a16(x, qw, sc, qz, out_dtype=x_dtype)
    ref = _ref_linear_w4a16(x, qw, sc, qz, out_dtype=x_dtype)
    torch.testing.assert_close(y, ref, **TOLERANCES[x_dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("x_dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str)
def test_linear_w4a16_nd_input(device, x_dtype):
    torch.manual_seed(4)
    M, N, K, G = 6, 64, 128, 64
    x = (torch.randn(2, 3, K, dtype=torch.float32, device=device) * 0.5).to(x_dtype)
    w = (torch.randn(N, K, dtype=torch.float32, device=device) * 0.5).to(x_dtype)
    qw, sc, qz = tinyops.quantize_awq_weight(w, G)
    y = tinyops.linear_w4a16(x, qw, sc, qz)
    ref = _ref_linear_w4a16(x, qw, sc, qz)
    assert y.shape == (2, 3, N)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])

    # 1-D input.
    x1 = x[0, 0]
    y1 = tinyops.linear_w4a16(x1, qw, sc, qz)
    ref1 = _ref_linear_w4a16(x1, qw, sc, qz)
    assert y1.shape == (N,)
    torch.testing.assert_close(y1, ref1, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_linear_w4a16_zero_dims(device):
    # M == 0
    x0 = torch.empty(0, 128, dtype=torch.float16, device=device)
    w = torch.randn(64, 128, dtype=torch.float16, device=device)
    qw, sc, qz = tinyops.quantize_awq_weight(w, 64)
    y_empty = tinyops.linear_w4a16(x0, qw, sc, qz, out_dtype=torch.bfloat16)
    assert y_empty.shape == (0, 64) and y_empty.dtype == torch.bfloat16

    # N == 0
    x2 = torch.randn(4, 128, dtype=torch.float16, device=device)
    qw2 = torch.empty(128, 0, dtype=torch.int32, device=device)
    sc2 = torch.empty(2, 0, dtype=torch.float16, device=device)
    qz2 = torch.empty(2, 0, dtype=torch.int32, device=device)
    y_empty2 = tinyops.linear_w4a16(x2, qw2, sc2, qz2)
    assert y_empty2.shape == (4, 0)


@pytest.mark.parametrize("device", DEVICES)
def test_linear_w4a16_zero_weights_bias_only(device):
    # All-zero weights -> dequantized weight is exactly 0, so the output equals bias.
    x = torch.randn(9, 64, dtype=torch.float16, device=device)
    w = torch.zeros(16, 64, dtype=torch.float16, device=device)
    qw, sc, qz = tinyops.quantize_awq_weight(w, 32)
    bias = torch.arange(16, dtype=torch.float32, device=device) * 0.25
    y = tinyops.linear_w4a16(x, qw, sc, qz, bias=bias)
    torch.testing.assert_close(y, bias.unsqueeze(0).expand(9, 16), rtol=0, atol=0)


def test_linear_w4a16_validation():
    x, qw, sc, qz = _make_inputs((4, 16, 32, 16), torch.float16, "cpu")
    bias = torch.zeros(16, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="unsupported activation dtype"):
        tinyops.linear_w4a16(x.to(torch.int32), qw, sc, qz)
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.linear_w4a16(x.t().contiguous().t(), qw, sc, qz)
    with pytest.raises(RuntimeError, match="qweight must be int32"):
        tinyops.linear_w4a16(x, qw.to(torch.int64), sc, qz)
    with pytest.raises(RuntimeError, match="qweight must be 2-D"):
        tinyops.linear_w4a16(x, qw.reshape(-1), sc, qz)
    with pytest.raises(RuntimeError, match="scales dtype"):
        tinyops.linear_w4a16(x, qw, sc.float(), qz)
    with pytest.raises(RuntimeError, match="x last dim"):
        tinyops.linear_w4a16(torch.zeros(4, 48, dtype=torch.float16), qw, sc, qz)
    with pytest.raises(RuntimeError, match="scales N dim"):
        tinyops.linear_w4a16(x, qw, torch.zeros(2, 8, dtype=torch.float16), qz)
    with pytest.raises(RuntimeError, match="qzeros must have shape"):
        tinyops.linear_w4a16(x, qw, sc, torch.zeros(2, 1, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="divisible by the group count"):
        tinyops.linear_w4a16(
            x, qw, torch.zeros(3, 16, dtype=torch.float16),
            torch.zeros(3, 2, dtype=torch.int32),
        )
    with pytest.raises(RuntimeError, match="bias must be 1-D"):
        tinyops.linear_w4a16(x, qw, sc, qz, bias=torch.zeros(8))
    with pytest.raises(RuntimeError, match="unsupported bias dtype"):
        tinyops.linear_w4a16(x, qw, sc, qz, bias=torch.zeros(16, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="unsupported out_dtype"):
        tinyops.linear_w4a16(x, qw, sc, qz, out_dtype=torch.int32)
    with pytest.raises(RuntimeError, match="scales and qzeros must be contiguous"):
        tinyops.linear_w4a16(x, qw, sc.t().contiguous().t(), qz)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.linear_w4a16(
                x, qw, sc, torch.zeros(2, 2, dtype=torch.int32, device="cuda:0")
            )
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.linear_w4a16(
                x, qw, sc, qz, bias=torch.zeros(16, dtype=torch.float32, device="cuda:0")
            )


def test_torch_ops_namespace():
    x, qw, sc, qz = _make_inputs((17, 24, 64, 32), torch.float32, "cpu", seed=5)
    bias = torch.randn(24, dtype=torch.float32) * 0.1
    y = torch.ops.tinyops.linear_w4a16(x, qw, sc, qz, bias, None)
    ref = _ref_linear_w4a16(x, qw, sc, qz, bias=bias)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])


@requires_cuda
@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
def test_linear_w4a16_cuda_graph_capture_replay(x_dtype, out_dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(6)
    static_x = (torch.randn(64, 128, dtype=torch.float32, device=device) * 0.5).to(x_dtype)
    w = (torch.randn(128, 128, dtype=torch.float32, device=device) * 0.5).to(x_dtype)
    static_qw, static_sc, static_qz = tinyops.quantize_awq_weight(w, 64)
    static_bias = torch.randn(128, dtype=torch.float32, device=device) * 0.1

    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.linear_w4a16(
                static_x, static_qw, static_sc, static_qz, static_bias, out_dtype=out_dtype
            )
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.linear_w4a16(
            static_x, static_qw, static_sc, static_qz, static_bias, out_dtype=out_dtype
        )

    for seed in (1, 2):
        torch.manual_seed(seed)
        static_x.copy_(
            (torch.randn(64, 128, dtype=torch.float32, device=device) * 0.5).to(x_dtype)
        )
        static_bias.copy_(torch.randn(128, dtype=torch.float32, device=device) * 0.1)
        graph.replay()
        ref = _ref_linear_w4a16(
            static_x, static_qw, static_sc, static_qz, static_bias, out_dtype=out_dtype
        )
        torch.testing.assert_close(static_y, ref, **TOLERANCES[out_dtype])


@requires_cuda
@pytest.mark.parametrize("x_dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str)
def test_linear_w4a16_non_default_stream(x_dtype):
    device = torch.device("cuda:0")
    x, qw, sc, qz = _make_inputs((256, 256, 256, 128), x_dtype, device, seed=7)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.linear_w4a16(x, qw, sc, qz, out_dtype=x_dtype, stream=stream)
    stream.synchronize()

    ref = _ref_linear_w4a16(x, qw, sc, qz, out_dtype=x_dtype)
    torch.testing.assert_close(y, ref, **TOLERANCES[x_dtype])
