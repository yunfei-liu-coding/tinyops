"""Tests for tinyops.fake_quant_compressed_kv / quantize_compressed_kv_fp4 /
dequant_compressed_kv_fp4."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")
_FP4_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _ref_scale(amax):
    s = (amax / 6.0).clamp(min=2.0 ** -9, max=448.0)
    return s.to(torch.float8_e4m3fn).float()


def _ref_round_fp4(x):
    mag = x.abs()
    step = torch.where(mag < 2.0, 0.5, torch.where(mag < 4.0, 1.0, 2.0))
    return torch.round(mag / step) * step * torch.sign(x)


def _ref_fake_quant(x):
    if x.numel() == 0:
        return x.clone()
    blocks = x.float().reshape(*x.shape[:-1], -1, 16)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = _ref_scale(amax)
    q = _ref_round_fp4((blocks / scale).clamp(-6.0, 6.0))
    return (q * scale).reshape(x.shape).to(x.dtype)


def _ref_quantize(x):
    if x.numel() == 0:
        return (torch.zeros(x.shape[:-1] + (x.shape[-1] // 2,), dtype=torch.uint8),
                torch.zeros(x.shape[:-1] + (x.shape[-1] // 16,), dtype=torch.uint8))
    blocks = x.float().reshape(*x.shape[:-1], -1, 16)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = _ref_scale(amax)
    q = _ref_round_fp4((blocks / scale).clamp(-6.0, 6.0))
    mag = q.abs()
    vals = _FP4_VALUES.to(x.device)
    code = (mag.unsqueeze(-1) - vals).abs().argmin(dim=-1).to(torch.uint8)
    code = code | ((q < 0).to(torch.uint8) << 3)
    low = code[..., 0::2]
    high = code[..., 1::2]
    packed = (low | (high << 4)).reshape(x.shape[:-1] + (x.shape[-1] // 2,))
    scale_bits = scale.squeeze(-1).to(torch.float8_e4m3fn).view(torch.uint8)
    return packed, scale_bits


def _ref_dequant(codes, scales, out_dtype):
    low = (codes & 0x0F).long()
    high = ((codes >> 4) & 0x0F).long()
    nib = torch.stack([low, high], dim=-1).reshape(*codes.shape[:-1], -1)
    vals = _FP4_VALUES.to(codes.device)
    q = torch.where((nib & 8) != 0, -vals[nib & 7], vals[nib & 7])
    s = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return (q * s).to(out_dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(4, 32), (2, 3, 64), (1, 16), (0, 16)])
def test_fake_quant_compressed_kv(device, dtype, shape):
    torch.manual_seed(0)
    x = (torch.randn(shape, device=device) * 3.0).to(dtype)
    out = tinyops.fake_quant_compressed_kv(x)
    ref = _ref_fake_quant(x)
    assert out.shape == x.shape and out.dtype == dtype
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_quantize_dequant_fp4(device, dtype):
    torch.manual_seed(1)
    x = (torch.randn(3, 48, device=device) * 4.0).to(dtype)
    x[0, :16] = 0.0
    x[1, :16] = 100.0
    codes, scales = tinyops.quantize_compressed_kv_fp4(x)
    ref_codes, ref_scales = _ref_quantize(x)
    assert codes.dtype == torch.uint8 and scales.dtype == torch.uint8
    torch.testing.assert_close(codes.cpu(), ref_codes.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(scales.cpu(), ref_scales.cpu(), rtol=0, atol=0)
    for out_dtype in DTYPES:
        deq = tinyops.dequant_compressed_kv_fp4(codes, scales, out_dtype)
        ref = _ref_dequant(codes, scales, out_dtype)
        torch.testing.assert_close(deq, ref, rtol=0, atol=0)
    # Round trip through codes equals fake_quant cast to x.dtype.
    deq = tinyops.dequant_compressed_kv_fp4(codes, scales, dtype)
    fake = tinyops.fake_quant_compressed_kv(x)
    torch.testing.assert_close(deq, fake, rtol=0, atol=0)


def test_fp4_validation():
    with pytest.raises(RuntimeError, match="tinyops.fake_quant_compressed_kv"):
        tinyops.fake_quant_compressed_kv(torch.randn(2, 24))
    with pytest.raises(RuntimeError, match="tinyops.fake_quant_compressed_kv"):
        tinyops.fake_quant_compressed_kv(torch.randn(16, 2).t())
    with pytest.raises(RuntimeError, match="tinyops.quantize_compressed_kv_fp4"):
        tinyops.quantize_compressed_kv_fp4(torch.randn(16, 8).t())
    codes = torch.zeros(2, 16, dtype=torch.uint8)
    scales = torch.zeros(2, 2, dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="tinyops.dequant_compressed_kv_fp4"):
        tinyops.dequant_compressed_kv_fp4(codes, torch.zeros(2, 1, dtype=torch.uint8))
    with pytest.raises(RuntimeError, match="tinyops.dequant_compressed_kv_fp4"):
        tinyops.dequant_compressed_kv_fp4(codes.float(), scales)
    with pytest.raises(RuntimeError, match="tinyops.dequant_compressed_kv_fp4"):
        tinyops.dequant_compressed_kv_fp4(codes, scales, torch.int32)


@requires_cuda
def test_fp4_cuda_graph():
    device = "cuda:0"
    torch.manual_seed(2)
    x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
    tinyops.fake_quant_compressed_kv(x)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = tinyops.fake_quant_compressed_kv(x)
    x.copy_(torch.randn_like(x))
    g.replay()
    ref = tinyops.fake_quant_compressed_kv(x)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@requires_cuda
def test_fp4_non_default_stream():
    device = "cuda:0"
    torch.manual_seed(3)
    x = torch.randn(4, 32, device=device)
    ref = tinyops.fake_quant_compressed_kv(x)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        out = tinyops.fake_quant_compressed_kv(x)
    s.synchronize()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
