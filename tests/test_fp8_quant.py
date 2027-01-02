"""Tests for per_token_group_quant_fp8, fp8_scaled_mm, mxfp8_group_quant and
mxfp8_dequantize."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
OUT_TOL = {
    torch.float32: dict(rtol=1e-4, atol=1e-4),
    torch.float16: dict(rtol=3e-3, atol=3e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=2e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _ref_group_fp8(x, group_size, eps, ue8m0):
    g = x.float().reshape(*x.shape[:-1], -1, group_size)
    amax = g.abs().amax(dim=-1)
    c = torch.clamp(amax, min=eps)
    scale = c / torch.full_like(c, 448.0)
    if ue8m0:
        mant, exp = torch.frexp(scale)
        ceil_log2 = torch.where(mant == 0.5, exp - 1, exp)
        scale = torch.ldexp(torch.ones_like(scale), ceil_log2)
    inv = torch.full_like(scale, 1.0) / scale
    q = (g * inv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(x.shape), scale


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("ue8m0", [False, True])
def test_per_token_group_quant_fp8(device, dtype, group_size, ue8m0):
    torch.manual_seed(0)
    x = (torch.randn(3, 5, 128, device=device) * 2.0).to(dtype)
    x[0, 0, :] = 0.0
    q, scale = tinyops.per_token_group_quant_fp8(x, group_size, 1e-10, ue8m0)
    ref_q, ref_scale = _ref_group_fp8(x, group_size, 1e-10, ue8m0)
    assert q.dtype == torch.float8_e4m3fn
    assert scale.dtype == torch.float32 and scale.shape == ref_scale.shape
    torch.testing.assert_close(scale, ref_scale, rtol=1e-6, atol=0)
    torch.testing.assert_close(q.float(), ref_q.float(), rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu"] + [f"cuda:{i}" for i in range(torch.cuda.device_count())])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("group_size", [512, 1024])
@pytest.mark.parametrize("ue8m0", [False, True])
def test_per_token_group_quant_fp8_large_group(device, dtype, group_size, ue8m0):
    """group_size >= 512 uses the block-per-group CUDA kernel."""
    torch.manual_seed(3)
    x = (torch.randn(3, 1024, device=device) * 2.0).to(dtype)
    x[1, :] = 0.0
    q, scale = tinyops.per_token_group_quant_fp8(x, group_size, 1e-10, ue8m0)
    # Compute the reference on CPU: torch.ldexp on a non-current CUDA device can
    # fault with cudaErrorIllegalAddress in some PyTorch builds.
    ref_q, ref_scale = _ref_group_fp8(x.cpu(), group_size, 1e-10, ue8m0)
    torch.testing.assert_close(scale.cpu(), ref_scale, rtol=1e-6, atol=0)
    torch.testing.assert_close(q.float().cpu(), ref_q.float(), rtol=0, atol=0)


def _ref_scaled_mm(x_q, x_scale, w_q, w_scale, bias, out_dtype):
    m, n = x_q.shape[0], w_q.shape[0]
    acc = x_q.float() @ w_q.float().T
    xs = x_scale.reshape(1, 1) if x_scale.numel() == 1 else x_scale.reshape(m, 1)
    ws = w_scale.reshape(1, 1) if w_scale.numel() == 1 else w_scale.reshape(1, n)
    out = acc * xs * ws
    if bias is not None:
        out = out + bias.float().reshape(1, n)
    return out.to(out_dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("out_dtype", DTYPES, ids=str)
@pytest.mark.parametrize("scale_mode", ["scalar", "row_col"])
@pytest.mark.parametrize("has_bias", [False, True])
def test_fp8_scaled_mm(device, out_dtype, scale_mode, has_bias):
    torch.manual_seed(1)
    m, n, k = 5, 7, 32
    x_q = torch.randn(m, k, device=device).to(torch.float8_e4m3fn)
    w_q = torch.randn(n, k, device=device).to(torch.float8_e4m3fn)
    if scale_mode == "scalar":
        x_scale = torch.tensor([0.5], device=device)
        w_scale = torch.tensor([0.25], device=device)
    else:
        x_scale = torch.rand(m, device=device) + 0.1
        w_scale = torch.rand(n, device=device) + 0.1
    bias = torch.randn(n, device=device).to(out_dtype) if has_bias else None
    out = tinyops.fp8_scaled_mm(x_q, x_scale, w_q, w_scale, bias, out_dtype)
    ref = _ref_scaled_mm(x_q, x_scale, w_q, w_scale, bias, out_dtype)
    assert out.shape == (m, n) and out.dtype == out_dtype
    torch.testing.assert_close(out, ref, **OUT_TOL[out_dtype])
    # Default out_dtype is bfloat16.
    out_bf = tinyops.fp8_scaled_mm(x_q, x_scale, w_q, w_scale, bias)
    assert out_bf.dtype == torch.bfloat16


@pytest.mark.parametrize("device", ["cpu"] + [f"cuda:{i}" for i in range(torch.cuda.device_count())])
@pytest.mark.parametrize("out_dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(1, 128, 128), (5, 200, 256), (17, 64, 384), (33, 128, 512)])
def test_fp8_scaled_mm_large_k(device, out_dtype, shape):
    """K % 128 == 0 shapes; on SM89+/SM120 CUDA this exercises the mma.sync path."""
    torch.manual_seed(2)
    m, n, k = shape
    x = torch.randn(m, k, device=device) * 2.0
    w = torch.randn(n, k, device=device) * 2.0
    x_q, x_scale = tinyops.per_token_group_quant_fp8(x, group_size=k)
    w_q, w_scale = tinyops.per_token_group_quant_fp8(w, group_size=k)
    x_scale = x_scale.reshape(-1).contiguous()
    w_scale = w_scale.reshape(-1).contiguous()
    bias = torch.randn(n, device=device).to(out_dtype)
    out = tinyops.fp8_scaled_mm(x_q, x_scale, w_q, w_scale, bias, out_dtype)
    ref = _ref_scaled_mm(x_q, x_scale, w_q, w_scale, bias, out_dtype)
    torch.testing.assert_close(out, ref, **OUT_TOL[out_dtype])


@pytest.mark.parametrize("device", ["cpu"] + [f"cuda:{i}" for i in range(torch.cuda.device_count())])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "shape",
    [(1, 128, 256), (3, 64, 512), (5, 128, 768), (16, 64, 256), (17, 64, 256), (2, 64, 128)],
)
@pytest.mark.parametrize("has_bias", [False, True])
def test_fp8_scaled_mm_quant(device, dtype, shape, has_bias):
    """Fused quant+GEMM on SM89+/SM120 decode shapes, fallback otherwise."""
    torch.manual_seed(5)
    m, n, k = shape
    x = (torch.randn(m, k, device=device) * 2.0).to(dtype)
    w = torch.randn(n, k, device=device) * 2.0
    w_q, w_scale = tinyops.per_token_group_quant_fp8(w, group_size=k)
    w_scale = w_scale.reshape(-1).contiguous()
    bias = torch.randn(n, device=device).to(dtype) if has_bias else None
    out = tinyops.fp8_scaled_mm_quant(x, w_q, w_scale, bias, out_dtype=dtype)
    # Reference via the separate quant + mm pair (bitwise identical to fused).
    x_q, x_scale = tinyops.per_token_group_quant_fp8(x, group_size=k)
    ref = tinyops.fp8_scaled_mm(x_q, x_scale.reshape(-1), w_q, w_scale, bias, out_dtype=dtype)
    assert out.shape == (m, n) and out.dtype == dtype
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    out_bf = tinyops.fp8_scaled_mm_quant(x, w_q, w_scale, bias)
    assert out_bf.dtype == torch.bfloat16


@pytest.mark.parametrize("device", ["cpu"] + [f"cuda:{i}" for i in range(torch.cuda.device_count())])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "shape",
    [(1, 128, 256), (3, 64, 512), (5, 128, 768), (16, 64, 256), (17, 64, 256), (2, 64, 128)],
)
@pytest.mark.parametrize("has_bias", [False, True])
def test_fp8_scaled_mm_quant_silu_mul(device, dtype, shape, has_bias):
    """Fused gate_up GEMM + SwiGLU matches fp8_scaled_mm_quant + gated_activation."""
    torch.manual_seed(6)
    m, n, k = shape
    x = (torch.randn(m, k, device=device) * 0.5).to(dtype)
    w = torch.randn(2 * n, k, device=device) * 0.5
    w_q, w_scale = tinyops.per_token_group_quant_fp8(w, group_size=k)
    w_scale = w_scale.reshape(-1).contiguous()
    bias = (torch.randn(2 * n, device=device) * 0.5).to(dtype) if has_bias else None
    out = tinyops.fp8_scaled_mm_quant_silu_mul(x, w_q, w_scale, bias, out_dtype=dtype)
    ref = tinyops.gated_activation(
        tinyops.fp8_scaled_mm_quant(x, w_q, w_scale, bias, out_dtype=dtype), "silu"
    )
    assert out.shape == (m, n) and out.dtype == dtype
    if dtype == torch.float32:
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    else:
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
    out_bf = tinyops.fp8_scaled_mm_quant_silu_mul(x, w_q, w_scale, bias)
    assert out_bf.dtype == torch.bfloat16 and out_bf.shape == (m, n)


def _ref_mxfp8_quant(x):
    g = x.float().reshape(*x.shape[:-1], -1, 32)
    amax = g.abs().amax(dim=-1).clamp(min=2.0 ** -126)
    ratio = amax / 448.0
    mant, exp = torch.frexp(ratio)
    ceil_log2 = exp - (mant == 0.5).long()
    biased = (ceil_log2 + 127).clamp(0, 254)
    scale = torch.ldexp(torch.ones_like(ratio), biased - 127)
    inv = 1.0 / scale
    q = (g * inv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(x.shape), biased.to(torch.uint8)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_mxfp8_roundtrip(device, dtype):
    torch.manual_seed(2)
    x = (torch.randn(2, 3, 128, device=device) * 3.0).to(dtype)
    x[0, 0, :32] = 0.0
    q, scale = tinyops.mxfp8_group_quant(x)
    ref_q, ref_scale = _ref_mxfp8_quant(x)
    assert q.dtype == torch.float8_e4m3fn and scale.dtype == torch.uint8
    torch.testing.assert_close(scale.cpu(), ref_scale.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(q.float(), ref_q.float(), rtol=0, atol=0)
    for out_dtype in DTYPES:
        deq = tinyops.mxfp8_dequantize(q, scale, out_dtype)
        s = torch.ldexp(torch.ones_like(scale, dtype=torch.float32), scale.long() - 127)
        ref = (q.float() * s.repeat_interleave(32, dim=-1)).to(out_dtype)
        assert deq.dtype == out_dtype
        torch.testing.assert_close(deq, ref, rtol=0, atol=0)


def test_fp8_validation():
    x = torch.randn(2, 64)
    with pytest.raises(RuntimeError, match="tinyops.per_token_group_quant_fp8"):
        tinyops.per_token_group_quant_fp8(x, 48)
    with pytest.raises(RuntimeError, match="tinyops.per_token_group_quant_fp8"):
        tinyops.per_token_group_quant_fp8(torch.randn(32, 64).t(), 32)
    q, s = tinyops.per_token_group_quant_fp8(x, 32)
    w = torch.randn(4, 64).to(torch.float8_e4m3fn)
    with pytest.raises(RuntimeError, match="tinyops.fp8_scaled_mm"):
        tinyops.fp8_scaled_mm(q, torch.ones(2), torch.randn(4, 32).to(torch.float8_e4m3fn),
                              torch.ones(4))
    with pytest.raises(RuntimeError, match="tinyops.fp8_scaled_mm"):
        tinyops.fp8_scaled_mm(q, torch.ones(3), w, torch.ones(4))
    with pytest.raises(RuntimeError, match="tinyops.fp8_scaled_mm"):
        tinyops.fp8_scaled_mm(q, torch.ones(2), w, torch.ones(4), torch.ones(3))
    with pytest.raises(RuntimeError, match="tinyops.fp8_scaled_mm"):
        tinyops.fp8_scaled_mm(q.float(), torch.ones(2), w, torch.ones(4))
    with pytest.raises(RuntimeError, match="tinyops.fp8_scaled_mm_quant"):
        tinyops.fp8_scaled_mm_quant(x, w, torch.ones(3))
    with pytest.raises(RuntimeError, match="tinyops.fp8_scaled_mm_quant"):
        tinyops.fp8_scaled_mm_quant(x.to(torch.float8_e4m3fn), w, torch.ones(4))
    with pytest.raises(RuntimeError, match="tinyops.fp8_scaled_mm_quant_silu_mul"):
        tinyops.fp8_scaled_mm_quant_silu_mul(x, w[:3], torch.ones(3))
    with pytest.raises(RuntimeError, match="tinyops.fp8_scaled_mm_quant_silu_mul"):
        tinyops.fp8_scaled_mm_quant_silu_mul(x, w, torch.ones(2))
    with pytest.raises(RuntimeError, match="tinyops.mxfp8_group_quant"):
        tinyops.mxfp8_group_quant(torch.randn(2, 48))
    with pytest.raises(RuntimeError, match="tinyops.mxfp8_dequantize"):
        tinyops.mxfp8_dequantize(q, torch.zeros(2, 1, dtype=torch.uint8))
    with pytest.raises(RuntimeError, match="tinyops.mxfp8_dequantize"):
        tinyops.mxfp8_dequantize(q, torch.zeros(2, 2, dtype=torch.int32))


@requires_cuda
def test_fp8_cuda_graph():
    device = "cuda:0"
    torch.manual_seed(3)
    x = torch.randn(4, 64, device=device, dtype=torch.bfloat16)
    tinyops.per_token_group_quant_fp8(x, 32)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        q, s = tinyops.per_token_group_quant_fp8(x, 32)
        mq, ms = tinyops.mxfp8_group_quant(x)
    x.copy_(torch.randn_like(x))
    g.replay()
    ref_q, ref_s = tinyops.per_token_group_quant_fp8(x, 32)
    torch.testing.assert_close(q.float(), ref_q.float(), rtol=0, atol=0)
    torch.testing.assert_close(s, ref_s, rtol=0, atol=0)


@requires_cuda
def test_fp8_non_default_stream():
    device = "cuda:0"
    torch.manual_seed(4)
    x = torch.randn(3, 64, device=device)
    ref_q, ref_s = tinyops.per_token_group_quant_fp8(x, 32)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        q, sc = tinyops.per_token_group_quant_fp8(x, 32)
    s.synchronize()
    torch.testing.assert_close(q.float(), ref_q.float(), rtol=0, atol=0)
    torch.testing.assert_close(sc, ref_s, rtol=0, atol=0)
