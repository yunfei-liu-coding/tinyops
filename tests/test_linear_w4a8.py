"""Tests for tinyops.linear_w4a8 (AWQ W4A8 GEMM + group scaling + bias)."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
OUT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
BIAS_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: dict(rtol=1e-4, atol=1e-3),
    torch.float16: dict(rtol=2e-3, atol=2e-2),
    torch.bfloat16: dict(rtol=2e-2, atol=5e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")

AWQ_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]

# (M, N, K, group_size)
SHAPES = [
    (1, 8, 32, 32),
    (3, 16, 64, 32),
    (7, 24, 96, 32),
    (16, 64, 128, 128),
    (17, 64, 128, 64),
    (33, 72, 192, 64),
    (64, 64, 128, 32),
    (65, 40, 64, 32),
    (128, 128, 256, 64),
    (300, 64, 128, 64),  # multiple BM=64 blocks
    (5, 16, 64, 16),  # group_size not a multiple of 32 (naive path)
    (9, 32, 40, 8),  # group_size smaller than BK
    (2, 56, 128, 128),
]


def _ref_w_int(qweight, w_qzeros):
    K, J = qweight.shape
    groups = w_qzeros.shape[0]
    G = K // groups
    N = J * 8
    order = torch.tensor(AWQ_ORDER, dtype=torch.int64, device=qweight.device)
    q = ((qweight.to(torch.int64).unsqueeze(-1) >> (4 * order)) & 0xF).reshape(K, N)
    zp = ((w_qzeros.to(torch.int64).unsqueeze(-1) >> (4 * order)) & 0xF).reshape(groups, N)
    return q - zp.repeat_interleave(G, dim=0)  # (K, N) int64


def _ref_linear_w4a8(x_q, x_scale, qweight, w_scales, w_qzeros, bias=None, out_dtype=torch.float32):
    """Reference: exact int32 per-group accumulation, fp32 group scaling."""
    K, J = qweight.shape
    N = J * 8
    groups = w_scales.shape[0]
    G = K // groups
    w_int = _ref_w_int(qweight, w_qzeros)  # (K, N)
    lead = x_q.shape[:-1]
    M = x_q.numel() // K
    # float64 matmul of small integers is exact (same as int32 accumulation).
    xq = x_q.reshape(M, K).to(torch.float64)
    per_group = x_scale.dim() == x_q.dim()
    xs = x_scale.reshape(M, groups) if per_group else x_scale.reshape(M, 1).expand(M, groups)
    acc = torch.zeros(M, N, dtype=torch.float32, device=x_q.device)
    for g in range(groups):
        sl = slice(g * G, (g + 1) * G)
        iacc = (xq[:, sl] @ w_int[sl].to(torch.float64)).to(torch.float32)
        acc = acc + iacc * (w_scales[g].float().unsqueeze(0) * xs[:, g].unsqueeze(1))
    if bias is not None:
        acc = acc + bias.float().reshape(1, -1)
    return acc.to(out_dtype).reshape(*lead, N)


def _make_inputs(shape, device, seed=0, symmetric=False):
    torch.manual_seed(seed)
    M, N, K, G = shape
    x = (torch.randn(M, K, dtype=torch.float32, device=device) * 0.5).to(torch.bfloat16)
    w = (torch.randn(N, K, dtype=torch.float32, device=device) * 0.5).to(torch.bfloat16)
    qweight, scales, qzeros = tinyops.quantize_awq_weight(w, G, symmetric=symmetric)
    w_scales = scales.float().contiguous()
    x_q, x_scale = tinyops.quantize_per_token_group_int8(x, G)
    return x_q, x_scale, qweight, w_scales, qzeros


def _quantize_per_token(x):
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True) / 127.0
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(xf / safe).clamp(-127, 127).to(torch.int8)
    q = torch.where(scale > 0, q, torch.zeros_like(q))
    return q, scale.squeeze(-1).contiguous()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_linear_w4a8(device, shape):
    xq, xs, qw, ws, qz = _make_inputs(shape, device, seed=0)
    y = tinyops.linear_w4a8(xq, xs, qw, ws, qz)
    ref = _ref_linear_w4a8(xq, xs, qw, ws, qz)
    assert y.shape == ref.shape and y.dtype == torch.float32 and y.device == xq.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
@pytest.mark.parametrize("bias_dtype", [None, *BIAS_DTYPES], ids=str)
def test_linear_w4a8_out_and_bias_dtypes(device, out_dtype, bias_dtype):
    shape = (64, 64, 128, 64) if device == "cuda:0" else (33, 32, 64, 32)
    xq, xs, qw, ws, qz = _make_inputs(shape, device, seed=1)
    bias = None
    if bias_dtype is not None:
        torch.manual_seed(2)
        bias = (torch.randn(shape[1], dtype=torch.float32, device=device) * 0.1).to(bias_dtype)
    y = tinyops.linear_w4a8(xq, xs, qw, ws, qz, bias=bias, out_dtype=out_dtype)
    ref = _ref_linear_w4a8(xq, xs, qw, ws, qz, bias=bias, out_dtype=out_dtype)
    assert y.dtype == out_dtype and y.shape == ref.shape
    torch.testing.assert_close(y, ref, **TOLERANCES[out_dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(16, 64, 128, 64), (65, 72, 192, 32), (5, 16, 64, 16)], ids=str)
def test_linear_w4a8_per_token_scale(device, out_dtype, shape):
    torch.manual_seed(3)
    M, N, K, G = shape
    x = (torch.randn(M, K, dtype=torch.float32, device=device) * 0.5).to(torch.bfloat16)
    w = (torch.randn(N, K, dtype=torch.float32, device=device) * 0.5).to(torch.bfloat16)
    qw, sc, qz = tinyops.quantize_awq_weight(w, G)
    ws = sc.float().contiguous()
    xq, xs = _quantize_per_token(x)
    bias = torch.randn(N, dtype=torch.float32, device=device) * 0.1
    y = tinyops.linear_w4a8(xq, xs, qw, ws, qz, bias=bias, out_dtype=out_dtype)
    ref = _ref_linear_w4a8(xq, xs, qw, ws, qz, bias=bias, out_dtype=out_dtype)
    torch.testing.assert_close(y, ref, **TOLERANCES[out_dtype])


@pytest.mark.parametrize("device", DEVICES)
def test_linear_w4a8_symmetric_weights(device):
    xq, xs, qw, ws, qz = _make_inputs((17, 64, 128, 64), device, seed=4, symmetric=True)
    y = tinyops.linear_w4a8(xq, xs, qw, ws, qz, out_dtype=torch.bfloat16)
    ref = _ref_linear_w4a8(xq, xs, qw, ws, qz, out_dtype=torch.bfloat16)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.bfloat16])


@pytest.mark.parametrize("device", DEVICES)
def test_linear_w4a8_nd_input(device):
    torch.manual_seed(5)
    N, K, G = 64, 128, 64
    groups = K // G
    x = (torch.randn(2, 3, K, dtype=torch.float32, device=device) * 0.5).to(torch.bfloat16)
    w = (torch.randn(N, K, dtype=torch.float32, device=device) * 0.5).to(torch.bfloat16)
    qw, sc, qz = tinyops.quantize_awq_weight(w, G)
    ws = sc.float().contiguous()

    # Per-token per-group scale with ND input.
    xq, xs = tinyops.quantize_per_token_group_int8(x.reshape(6, K), G)
    xs = xs.reshape(2, 3, groups)
    xq = xq.reshape(2, 3, K)
    y = tinyops.linear_w4a8(xq, xs, qw, ws, qz)
    ref = _ref_linear_w4a8(xq, xs, qw, ws, qz)
    assert y.shape == (2, 3, N)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])

    # Per-token scale with ND input.
    xq2, xs2 = _quantize_per_token(x.reshape(6, K))
    xq2 = xq2.reshape(2, 3, K)
    xs2 = xs2.reshape(2, 3)
    y2 = tinyops.linear_w4a8(xq2, xs2, qw, ws, qz)
    ref2 = _ref_linear_w4a8(xq2, xs2, qw, ws, qz)
    assert y2.shape == (2, 3, N)
    torch.testing.assert_close(y2, ref2, **TOLERANCES[torch.float32])

    # 1-D input (M == 1).
    xq1, xs1 = tinyops.quantize_per_token_group_int8(x[0, 0:1], G)
    y1 = tinyops.linear_w4a8(xq1[0], xs1[0], qw, ws, qz)
    ref1 = _ref_linear_w4a8(xq1[0], xs1[0], qw, ws, qz)
    assert y1.shape == (N,)
    torch.testing.assert_close(y1, ref1, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_linear_w4a8_zero_dims(device):
    # M == 0
    xq0 = torch.empty(0, 128, dtype=torch.int8, device=device)
    xs0 = torch.empty(0, 2, dtype=torch.float32, device=device)
    w = torch.randn(64, 128, dtype=torch.bfloat16, device=device)
    qw, sc, qz = tinyops.quantize_awq_weight(w, 64)
    y_empty = tinyops.linear_w4a8(xq0, xs0, qw, sc.float(), qz, out_dtype=torch.bfloat16)
    assert y_empty.shape == (0, 64) and y_empty.dtype == torch.bfloat16

    # N == 0
    xq2 = torch.zeros(4, 128, dtype=torch.int8, device=device)
    xs2 = torch.ones(4, dtype=torch.float32, device=device)
    qw2 = torch.empty(128, 0, dtype=torch.int32, device=device)
    ws2 = torch.empty(2, 0, dtype=torch.float32, device=device)
    qz2 = torch.empty(2, 0, dtype=torch.int32, device=device)
    y_empty2 = tinyops.linear_w4a8(xq2, xs2, qw2, ws2, qz2)
    assert y_empty2.shape == (4, 0)


@pytest.mark.parametrize("device", DEVICES)
def test_linear_w4a8_zero_weights_bias_only(device):
    xq = torch.zeros(9, 64, dtype=torch.int8, device=device)
    xs = torch.ones(9, dtype=torch.float32, device=device)
    w = torch.zeros(16, 64, dtype=torch.bfloat16, device=device)
    qw, sc, qz = tinyops.quantize_awq_weight(w, 32)
    bias = torch.arange(16, dtype=torch.float32, device=device) * 0.25
    y = tinyops.linear_w4a8(xq, xs, qw, sc.float(), qz, bias=bias)
    torch.testing.assert_close(y, bias.unsqueeze(0).expand(9, 16), rtol=0, atol=0)


def test_linear_w4a8_validation():
    xq, xs, qw, ws, qz = _make_inputs((4, 16, 32, 16), "cpu")
    bias = torch.zeros(16, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="x_q must be int8"):
        tinyops.linear_w4a8(xq.to(torch.int32), xs, qw, ws, qz)
    with pytest.raises(RuntimeError, match="x_q must be contiguous"):
        tinyops.linear_w4a8(xq.t().contiguous().t(), xs, qw, ws, qz)
    with pytest.raises(RuntimeError, match="qweight must be int32"):
        tinyops.linear_w4a8(xq, xs, qw.to(torch.int64), ws, qz)
    with pytest.raises(RuntimeError, match="qweight must be 2-D"):
        tinyops.linear_w4a8(xq, xs, qw.reshape(-1), ws, qz)
    with pytest.raises(RuntimeError, match="x_scale and w_scales must be float32"):
        tinyops.linear_w4a8(xq, xs, qw, ws.to(torch.float16), qz)
    with pytest.raises(RuntimeError, match="x_scale and w_scales must be float32"):
        tinyops.linear_w4a8(xq, xs.to(torch.float16), qw, ws, qz)
    with pytest.raises(RuntimeError, match="x_q last dim"):
        tinyops.linear_w4a8(torch.zeros(4, 48, dtype=torch.int8), xs, qw, ws, qz)
    with pytest.raises(RuntimeError, match="x_scale must have shape"):
        tinyops.linear_w4a8(xq, torch.zeros(4, 3, dtype=torch.float32), qw, ws, qz)
    with pytest.raises(RuntimeError, match="w_scales N dim"):
        tinyops.linear_w4a8(xq, xs, qw, torch.zeros(2, 8, dtype=torch.float32), qz)
    with pytest.raises(RuntimeError, match="w_qzeros must have shape"):
        tinyops.linear_w4a8(xq, xs, qw, ws, torch.zeros(2, 1, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="divisible by the group count"):
        tinyops.linear_w4a8(xq, xs, qw, torch.zeros(3, 16, dtype=torch.float32),
                            torch.zeros(3, 2, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="bias must be 1-D"):
        tinyops.linear_w4a8(xq, xs, qw, ws, qz, bias=torch.zeros(8))
    with pytest.raises(RuntimeError, match="unsupported bias dtype"):
        tinyops.linear_w4a8(xq, xs, qw, ws, qz, bias=torch.zeros(16, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="unsupported out_dtype"):
        tinyops.linear_w4a8(xq, xs, qw, ws, qz, out_dtype=torch.int32)
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.linear_w4a8(xq, xs, qw, ws.t().contiguous().t(), qz)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.linear_w4a8(xq, xs, qw, ws, torch.zeros(2, 2, dtype=torch.int32,
                                                             device="cuda:0"))
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.linear_w4a8(xq, xs, qw, ws, qz,
                                bias=torch.zeros(16, dtype=torch.float32, device="cuda:0"))


def test_torch_ops_namespace():
    xq, xs, qw, ws, qz = _make_inputs((17, 24, 64, 32), "cpu", seed=6)
    bias = torch.randn(24, dtype=torch.float32) * 0.1
    y = torch.ops.tinyops.linear_w4a8(xq, xs, qw, ws, qz, bias, None)
    ref = _ref_linear_w4a8(xq, xs, qw, ws, qz, bias=bias)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])


@requires_cuda
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
@pytest.mark.parametrize("per_group", [False, True], ids=["token", "group"])
def test_linear_w4a8_cuda_graph_capture_replay(out_dtype, per_group):
    device = torch.device("cuda:0")
    torch.manual_seed(7)
    M, N, K, G = 64, 128, 128, 64
    groups = K // G
    x = (torch.randn(M, K, dtype=torch.float32, device=device) * 0.5).to(torch.bfloat16)
    w = (torch.randn(N, K, dtype=torch.float32, device=device) * 0.5).to(torch.bfloat16)
    qw, sc, qz = tinyops.quantize_awq_weight(w, G)
    ws = sc.float().contiguous()
    static_bias = torch.randn(N, dtype=torch.float32, device=device) * 0.1

    static_xq = torch.empty(M, K, dtype=torch.int8, device=device)
    static_xs = torch.empty(M, groups, dtype=torch.float32, device=device)
    if not per_group:
        # Keep x_scale 2-D (M, 1) invalid for per-token; use a 1-D scale (M,).
        static_xs_tok = torch.empty(M, dtype=torch.float32, device=device)
    else:
        static_xs_tok = None

    def _load_x(seed):
        torch.manual_seed(seed)
        xc = (torch.randn(M, K, dtype=torch.float32, device=device) * 0.5).to(torch.bfloat16)
        q, s = tinyops.quantize_per_token_group_int8(xc, G)
        if per_group:
            static_xq.copy_(q)
            static_xs.copy_(s)
        else:
            q2, s2 = _quantize_per_token(xc)
            static_xq.copy_(q2)
            static_xs_tok.copy_(s2)

    _load_x(1)
    xs_arg = static_xs if per_group else static_xs_tok

    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.linear_w4a8(static_xq, xs_arg, qw, ws, qz, static_bias,
                                    out_dtype=out_dtype)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.linear_w4a8(static_xq, xs_arg, qw, ws, qz, static_bias,
                                       out_dtype=out_dtype)

    for seed in (2, 3):
        _load_x(seed)
        static_bias.copy_(torch.randn(N, dtype=torch.float32, device=device) * 0.1)
        graph.replay()
        ref = _ref_linear_w4a8(static_xq, xs_arg, qw, ws, qz, static_bias, out_dtype=out_dtype)
        torch.testing.assert_close(static_y, ref, **TOLERANCES[out_dtype])


@requires_cuda
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
def test_linear_w4a8_non_default_stream(out_dtype):
    device = torch.device("cuda:0")
    xq, xs, qw, ws, qz = _make_inputs((256, 256, 256, 128), device, seed=8)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.linear_w4a8(xq, xs, qw, ws, qz, out_dtype=out_dtype, stream=stream)
    stream.synchronize()

    ref = _ref_linear_w4a8(xq, xs, qw, ws, qz, out_dtype=out_dtype)
    torch.testing.assert_close(y, ref, **TOLERANCES[out_dtype])
