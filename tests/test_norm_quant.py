"""Tests for fused add + Gemma RMSNorm and Gemma RMSNorm + int8 quantization."""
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
    (1, 1),
    (3, 7),
    (4, 64),
    (5, 127),
    (3, 1023),
    (2, 3, 1024),
    (7, 4096),
    (256, 4096),
]
EPS = 1e-6
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _make_inputs(shape, dtype, device):
    hidden = shape[-1]
    x = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    residual = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    weight = (torch.randn(hidden, dtype=torch.float32, device=device) * 0.1).to(dtype)
    return x, residual, weight


def _ref_normed(residual_out, weight, eps=EPS):
    x_f = residual_out.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f * inv_rms * (1.0 + weight.float())).to(residual_out.dtype)


def _ref_quant(y):
    y_f = y.float()
    max_abs = y_f.abs().amax(dim=-1, keepdim=True)
    scale = max_abs / 127.0
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(y_f / safe).clamp(-127, 127)
    q = torch.where(scale > 0, q, torch.zeros_like(q))
    return q.to(torch.int8), scale.squeeze(-1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_add_gemma_rmsnorm(device, dtype, shape):
    torch.manual_seed(0)
    x, residual, weight = _make_inputs(shape, dtype, device)
    x_before, r_before = x.clone(), residual.clone()

    residual_out, normed = tinyops.add_gemma_rmsnorm(x, residual, weight, EPS)

    expected_res = x + residual
    assert residual_out.shape == x.shape
    assert residual_out.dtype == x.dtype
    assert normed.shape == x.shape
    assert normed.dtype == x.dtype
    torch.testing.assert_close(residual_out, expected_res, rtol=0, atol=0)
    torch.testing.assert_close(
        normed, _ref_normed(expected_res, weight), **TOLERANCES[dtype]
    )
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)
    torch.testing.assert_close(residual, r_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_gemma_rmsnorm_quant(device, dtype, shape):
    torch.manual_seed(1)
    x, _, weight = _make_inputs(shape, dtype, device)

    q, scale = tinyops.gemma_rmsnorm_quant(x, weight, EPS)

    normed = _ref_normed(x, weight)
    ref_q, ref_scale = _ref_quant(normed)
    assert q.shape == x.shape
    assert q.dtype == torch.int8
    assert scale.shape == x.shape[:-1]
    assert scale.dtype == torch.float32
    torch.testing.assert_close(q, ref_q, rtol=0, atol=1)
    torch.testing.assert_close(scale, ref_scale, **TOLERANCES[dtype])

    # Must match composing the separate tinyops operators.
    sep_q, sep_scale = tinyops.quantize_per_token(tinyops.gemma_rmsnorm(x, weight, EPS))
    torch.testing.assert_close(q, sep_q, rtol=0, atol=0)
    torch.testing.assert_close(scale, sep_scale, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_add_gemma_rmsnorm_quant(device, dtype, shape):
    torch.manual_seed(2)
    x, residual, weight = _make_inputs(shape, dtype, device)

    residual_out, q, scale = tinyops.add_gemma_rmsnorm_quant(x, residual, weight, EPS)

    expected_res = x + residual
    ref_q, ref_scale = _ref_quant(_ref_normed(expected_res, weight))
    assert residual_out.shape == x.shape and residual_out.dtype == x.dtype
    assert q.shape == x.shape and q.dtype == torch.int8
    assert scale.shape == x.shape[:-1] and scale.dtype == torch.float32
    torch.testing.assert_close(residual_out, expected_res, rtol=0, atol=0)
    torch.testing.assert_close(q, ref_q, rtol=0, atol=1)
    torch.testing.assert_close(scale, ref_scale, **TOLERANCES[dtype])

    sep_q, sep_scale = tinyops.quantize_per_token(
        tinyops.gemma_rmsnorm(expected_res, weight, EPS)
    )
    torch.testing.assert_close(q, sep_q, rtol=0, atol=0)
    torch.testing.assert_close(scale, sep_scale, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("device", DEVICES)
def test_zero_rows_and_zero_input(device):
    x = torch.empty((0, 512), dtype=torch.float32, device=device)
    r = torch.empty((0, 512), dtype=torch.float32, device=device)
    w = torch.zeros(512, dtype=torch.float32, device=device)
    ro, normed = tinyops.add_gemma_rmsnorm(x, r, w, EPS)
    assert ro.shape == (0, 512) and normed.shape == (0, 512)
    q, scale = tinyops.gemma_rmsnorm_quant(x, w, EPS)
    assert q.shape == (0, 512) and scale.shape == (0,)
    ro, q, scale = tinyops.add_gemma_rmsnorm_quant(x, r, w, EPS)
    assert ro.shape == (0, 512) and q.shape == (0, 512) and scale.shape == (0,)

    # All-zero input rows yield scale 0 and q 0.
    z = torch.zeros((3, 64), dtype=torch.float32, device=device)
    wz = torch.zeros(64, dtype=torch.float32, device=device)
    rz = torch.zeros((3, 64), dtype=torch.float32, device=device)
    q, scale = tinyops.gemma_rmsnorm_quant(z, wz, EPS)
    assert torch.all(q == 0) and torch.all(scale == 0)
    ro, q, scale = tinyops.add_gemma_rmsnorm_quant(z, rz, wz, EPS)
    assert torch.all(ro == 0) and torch.all(q == 0) and torch.all(scale == 0)


def test_rejects_bad_inputs():
    x = torch.randn(4, 8, dtype=torch.float32)
    r = torch.randn(4, 8, dtype=torch.float32)
    w = torch.zeros(8, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="residual must have the same shape"):
        tinyops.add_gemma_rmsnorm(x, torch.randn(4, 9), w, EPS)
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.add_gemma_rmsnorm(x, r.half(), w, EPS)
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.add_gemma_rmsnorm_quant(x, r.half(), w, EPS)
    with pytest.raises(RuntimeError, match="eps must be non-negative"):
        tinyops.gemma_rmsnorm_quant(x, w, -1.0)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(256, 4096), (5, 1023)], ids=str)
def test_norm_quant_cuda_graph_capture_replay(dtype, shape):
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    static_x, static_r, static_w = _make_inputs(shape, dtype, device)
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.add_gemma_rmsnorm_quant(static_x, static_r, static_w, EPS)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_ro, static_q, static_scale = tinyops.add_gemma_rmsnorm_quant(
            static_x, static_r, static_w, EPS
        )

    for seed in (4, 5):
        torch.manual_seed(seed)
        new_x, new_r, new_w = _make_inputs(shape, dtype, device)
        static_x.copy_(new_x)
        static_r.copy_(new_r)
        static_w.copy_(new_w)
        graph.replay()
        expected_res = static_x + static_r
        torch.testing.assert_close(static_ro, expected_res, rtol=0, atol=0)
        ref_q, ref_scale = _ref_quant(_ref_normed(expected_res, static_w))
        torch.testing.assert_close(static_q, ref_q, rtol=0, atol=1)
        torch.testing.assert_close(static_scale, ref_scale, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(3, 7), (4, 64), (5, 127), (3, 1023), (7, 4096)], ids=str)
def test_add_gemma_rmsnorm_inplace(device, dtype, shape):
    torch.manual_seed(5)
    x, residual, weight = _make_inputs(shape, dtype, device)
    x_before = x.clone()
    expected_res = x + residual

    out_ref, normed_ref = tinyops.add_gemma_rmsnorm(x, residual.clone(), weight, EPS)
    out, normed = tinyops.add_gemma_rmsnorm(x, residual, weight, EPS, inplace=True)

    assert out is residual
    torch.testing.assert_close(out, expected_res, rtol=0, atol=0)
    torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(normed, normed_ref, rtol=0, atol=0)
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(3, 7), (4, 64), (5, 127), (3, 1023), (7, 4096)], ids=str)
def test_add_gemma_rmsnorm_quant_inplace(device, dtype, shape):
    torch.manual_seed(6)
    x, residual, weight = _make_inputs(shape, dtype, device)
    x_before = x.clone()
    expected_res = x + residual

    ro_ref, q_ref, s_ref = tinyops.add_gemma_rmsnorm_quant(
        x, residual.clone(), weight, EPS
    )
    ro, q, scale = tinyops.add_gemma_rmsnorm_quant(x, residual, weight, EPS, inplace=True)

    assert ro is residual
    torch.testing.assert_close(ro, expected_res, rtol=0, atol=0)
    torch.testing.assert_close(ro, ro_ref, rtol=0, atol=0)
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)
    torch.testing.assert_close(scale, s_ref, rtol=0, atol=0)
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_rmsnorm_silu_mul_quant(device, dtype, shape):
    torch.manual_seed(7)
    x, gate, weight = _make_inputs(shape, dtype, device)
    x_before, gate_before = x.clone(), gate.clone()

    q, scale = tinyops.rmsnorm_silu_mul_quant(x, gate, weight, EPS)

    assert q.shape == x.shape and q.dtype == torch.int8 and q.device == x.device
    assert scale.dtype == torch.float32
    # Must match composing the separate tinyops operators bitwise. 3-D (T, G, D)
    # inputs normalize each D row per group and quantize per token over (G * D).
    if x.dim() == 3:
        assert scale.shape == (x.shape[0],)
        normed = tinyops.rmsnorm_silu_mul(x, gate, weight, EPS)
        sep_q, sep_scale = tinyops.quantize_per_token(normed.reshape(x.shape[0], -1))
        sep_q = sep_q.reshape(x.shape)
    else:
        assert scale.shape == x.shape[:-1]
        sep_q, sep_scale = tinyops.quantize_per_token(
            tinyops.rmsnorm_silu_mul(x, gate, weight, EPS)
        )
    torch.testing.assert_close(q, sep_q, rtol=0, atol=0)
    torch.testing.assert_close(scale, sep_scale, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)
    torch.testing.assert_close(gate, gate_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_rmsnorm_silu_mul_quant_zero_and_rejects(device):
    z = torch.zeros((3, 64), dtype=torch.float32, device=device)
    wz = torch.zeros(64, dtype=torch.float32, device=device)
    q, scale = tinyops.rmsnorm_silu_mul_quant(z, z, wz, EPS)
    assert torch.all(q == 0) and torch.all(scale == 0)

    empty = torch.empty((0, 64), dtype=torch.float32, device=device)
    w = torch.zeros(64, dtype=torch.float32, device=device)
    q0, s0 = tinyops.rmsnorm_silu_mul_quant(empty, empty, w, EPS)
    assert q0.shape == (0, 64) and s0.shape == (0,)

    x = torch.randn(4, 8, dtype=torch.float32, device=device)
    gate = torch.randn(4, 8, dtype=torch.float32, device=device)
    w8 = torch.zeros(8, dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError, match="same shape"):
        tinyops.rmsnorm_silu_mul_quant(x, torch.randn(4, 9, device=device), w8, EPS)
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.rmsnorm_silu_mul_quant(x, gate.half(), w8, EPS)
    with pytest.raises(RuntimeError, match="gate must be contiguous"):
        tinyops.rmsnorm_silu_mul_quant(x, gate.t().contiguous().t(), w8, EPS)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(2, 32, 128), (3, 4, 7), (1, 1, 64)], ids=str)
def test_rmsnorm_silu_mul_quant_grouped(device, dtype, shape):
    torch.manual_seed(11)
    t, g, d = shape
    x = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    gate = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    weight = (torch.randn(d, dtype=torch.float32, device=device) * 0.1).to(dtype)

    q, scale = tinyops.rmsnorm_silu_mul_quant(x, gate, weight, EPS)

    assert q.shape == shape and q.dtype == torch.int8
    assert scale.shape == (t,) and scale.dtype == torch.float32
    normed = tinyops.rmsnorm_silu_mul(x, gate, weight, EPS)
    sep_q, sep_scale = tinyops.quantize_per_token(normed.reshape(t, g * d))
    torch.testing.assert_close(q, sep_q.reshape(shape), rtol=0, atol=0)
    torch.testing.assert_close(scale, sep_scale, rtol=1e-6, atol=1e-8)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(32, 128), (5, 1023), (4, 8, 128)], ids=str)
def test_rmsnorm_silu_mul_quant_cuda_graph_capture_replay(dtype, shape):
    device = torch.device("cuda:0")
    torch.manual_seed(8)
    static_x, static_gate, static_w = _make_inputs(shape, dtype, device)
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.rmsnorm_silu_mul_quant(static_x, static_gate, static_w, EPS)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_q, static_scale = tinyops.rmsnorm_silu_mul_quant(
            static_x, static_gate, static_w, EPS
        )

    for seed in (9, 10):
        torch.manual_seed(seed)
        new_x, new_gate, new_w = _make_inputs(shape, dtype, device)
        static_x.copy_(new_x)
        static_gate.copy_(new_gate)
        static_w.copy_(new_w)
        graph.replay()
        normed = tinyops.rmsnorm_silu_mul(static_x, static_gate, static_w, EPS)
        if static_x.dim() == 3:
            ref_q, ref_scale = tinyops.quantize_per_token(
                normed.reshape(static_x.shape[0], -1)
            )
            ref_q = ref_q.reshape(static_x.shape)
        else:
            ref_q, ref_scale = tinyops.quantize_per_token(normed)
        torch.testing.assert_close(static_q, ref_q, rtol=0, atol=0)
        torch.testing.assert_close(static_scale, ref_scale, rtol=1e-6, atol=1e-8)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_norm_quant_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(4)
    x, r, w = _make_inputs((512, 4096), dtype, device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        ro, normed = tinyops.add_gemma_rmsnorm(x, r, w, EPS)
        q, scale = tinyops.gemma_rmsnorm_quant(x, w, EPS)
    stream.synchronize()
    expected_res = x + r
    torch.testing.assert_close(ro, expected_res, rtol=0, atol=0)
    torch.testing.assert_close(normed, _ref_normed(expected_res, w), **TOLERANCES[dtype])
    ref_q, ref_scale = _ref_quant(_ref_normed(x, w))
    torch.testing.assert_close(q, ref_q, rtol=0, atol=1)
    torch.testing.assert_close(scale, ref_scale, **TOLERANCES[dtype])
