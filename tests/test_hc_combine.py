"""Tests for tinyops.hc_combine / tinyops.hc_combine_norm (Qwen4 mHC gated residual)."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: dict(rtol=1e-4, atol=1e-3),
    torch.float16: dict(rtol=2e-3, atol=2e-2),
    torch.bfloat16: dict(rtol=2e-2, atol=5e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")

# (leading shape, hidden hs, hc)
SHAPES = [
    ((1,), 8, 4),  # decode, tiny
    ((3,), 16, 4),
    ((16,), 24, 4),  # hs not a multiple of 8
    ((17,), 32, 4),
    ((33,), 40, 4),
    ((64,), 64, 4),
    ((65,), 12, 3),  # hc=3, hs not a multiple of 8
    ((7,), 16, 1),  # hc=1
    ((4,), 8, 8),  # hc=8
    ((2, 3), 16, 4),  # 3-D input
    ((128,), 128, 4),
    ((300,), 64, 4),  # multiple row blocks
]


def _ref_combine(block, residual, normed, inject, hc):
    hs = block.shape[-1]
    logits = normed.float() @ inject.float().t() / hc
    gate = 2.0 * torch.sigmoid(logits)
    r = residual.float().reshape(*residual.shape[:-1], hc, hs)
    out = r + gate.unsqueeze(-1) * block.float().unsqueeze(-2)
    return out.reshape(residual.shape).to(residual.dtype)


def _ref_combine_norm(block, residual, normed, inject, norm_weight, hc, eps=1e-6):
    combined = _ref_combine(block, residual, normed, inject, hc)
    hs = block.shape[-1]
    v = combined.float().reshape(*combined.shape[:-1], hc, hs)
    inv_rms = torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + eps)
    w = 1.0 + norm_weight.float().reshape(hc, hs)
    normalized = (v * inv_rms * w).reshape(combined.shape).to(residual.dtype)
    return combined, normalized


def _make_inputs(leading, hs, hc, dtype, device, seed=0):
    torch.manual_seed(seed)
    K = hs * hc
    block = torch.randn(*leading, hs, dtype=torch.float32, device=device) * 0.5
    residual = torch.randn(*leading, K, dtype=torch.float32, device=device)
    normed = torch.randn(*leading, K, dtype=torch.float32, device=device)
    inject = torch.randn(hc, K, dtype=torch.float32, device=device) * (1.0 / K**0.5)
    weight = torch.randn(K, dtype=torch.float32, device=device) * 0.1
    return (
        block.to(dtype),
        residual.to(dtype),
        normed.to(dtype),
        inject.to(dtype),
        weight.to(dtype),
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("leading,hs,hc", SHAPES, ids=str)
def test_hc_combine(device, dtype, leading, hs, hc):
    block, residual, normed, inject, _ = _make_inputs(leading, hs, hc, dtype, device)
    before = [t.clone() for t in (block, residual, normed, inject)]

    out = tinyops.hc_combine(block, residual, normed, inject, hc)

    ref = _ref_combine(block, residual, normed, inject, hc)
    assert out.shape == residual.shape
    assert out.dtype == residual.dtype
    assert out.device == residual.device
    assert out.is_contiguous()
    torch.testing.assert_close(out, ref, **TOLERANCES[dtype])
    for t, b in zip((block, residual, normed, inject), before):
        torch.testing.assert_close(t, b, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("leading,hs,hc", SHAPES, ids=str)
def test_hc_combine_norm(device, dtype, leading, hs, hc):
    block, residual, normed, inject, weight = _make_inputs(leading, hs, hc, dtype, device)
    before = [t.clone() for t in (block, residual, normed, inject, weight)]

    combined, normalized = tinyops.hc_combine_norm(
        block, residual, normed, inject, weight, hc, 1e-6
    )

    ref_c, ref_n = _ref_combine_norm(block, residual, normed, inject, weight, hc, 1e-6)
    for out, ref in ((combined, ref_c), (normalized, ref_n)):
        assert out.shape == residual.shape
        assert out.dtype == residual.dtype
        assert out.device == residual.device
        assert out.is_contiguous()
        torch.testing.assert_close(out, ref, **TOLERANCES[dtype])
    for t, b in zip((block, residual, normed, inject, weight), before):
        torch.testing.assert_close(t, b, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("eps", [1e-6, 1e-2])
def test_hc_combine_norm_eps(device, eps):
    block, residual, normed, inject, weight = _make_inputs(
        (32,), 64, 4, torch.float32, device, seed=3
    )
    combined, normalized = tinyops.hc_combine_norm(
        block, residual, normed, inject, weight, 4, eps
    )
    ref_c, ref_n = _ref_combine_norm(block, residual, normed, inject, weight, 4, eps)
    torch.testing.assert_close(combined, ref_c, **TOLERANCES[torch.float32])
    torch.testing.assert_close(normalized, ref_n, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_hc_combine_qwen4_shape(device):
    """Qwen4 mHC shape: hidden=2560, hc=4, K=10240 (bf16, shared-memory cache path)."""
    torch.manual_seed(7)
    rows, hs, hc = 8, 2560, 4
    K = hs * hc
    block = (torch.randn(rows, hs, device=device) * 0.5).to(torch.bfloat16)
    residual = torch.randn(rows, K, device=device).to(torch.bfloat16)
    normed = torch.randn(rows, K, device=device).to(torch.bfloat16)
    inject = (torch.randn(hc, K, device=device) * 0.02).to(torch.bfloat16)
    weight = (torch.randn(K, device=device) * 0.1).to(torch.bfloat16)

    out = tinyops.hc_combine(block, residual, normed, inject, hc)
    assert out.shape == (rows, K) and out.dtype == torch.bfloat16
    torch.testing.assert_close(
        out, _ref_combine(block, residual, normed, inject, hc), **TOLERANCES[torch.bfloat16]
    )

    combined, normalized = tinyops.hc_combine_norm(
        block, residual, normed, inject, weight, hc, 1e-6
    )
    ref_c, ref_n = _ref_combine_norm(block, residual, normed, inject, weight, hc, 1e-6)
    assert normalized.shape == (rows, K) and normalized.dtype == torch.bfloat16
    torch.testing.assert_close(combined, ref_c, **TOLERANCES[torch.bfloat16])
    torch.testing.assert_close(normalized, ref_n, **TOLERANCES[torch.bfloat16])


@pytest.mark.parametrize("device", DEVICES)
def test_hc_combine_zero_rows(device):
    rows, hs, hc = 0, 16, 4
    K = hs * hc
    block = torch.empty(rows, hs, dtype=torch.bfloat16, device=device)
    residual = torch.empty(rows, K, dtype=torch.bfloat16, device=device)
    normed = torch.empty(rows, K, dtype=torch.bfloat16, device=device)
    inject = torch.zeros(hc, K, dtype=torch.bfloat16, device=device)
    weight = torch.zeros(K, dtype=torch.bfloat16, device=device)

    out = tinyops.hc_combine(block, residual, normed, inject, hc)
    assert out.shape == (0, K) and out.dtype == torch.bfloat16 and out.device == residual.device

    combined, normalized = tinyops.hc_combine_norm(
        block, residual, normed, inject, weight, hc, 1e-6
    )
    assert combined.shape == (0, K) and combined.device == residual.device
    assert normalized.shape == (0, K) and normalized.device == residual.device


def test_hc_combine_validation():
    block, residual, normed, inject, weight = _make_inputs(
        (8,), 16, 4, torch.float32, "cpu", seed=1
    )
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.hc_combine(
            torch.zeros(8, 16, dtype=torch.int32), residual, normed, inject, 4
        )
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.hc_combine(block, residual.t().contiguous().t(), normed, inject, 4)
    with pytest.raises(RuntimeError, match="at least 1 dimension"):
        tinyops.hc_combine(torch.tensor(1.0), residual, normed, inject, 4)
    with pytest.raises(RuntimeError, match="same number of dimensions"):
        tinyops.hc_combine(block.reshape(8, 4, 4), residual, normed, inject, 4)
    with pytest.raises(RuntimeError, match="leading dimensions must match"):
        tinyops.hc_combine(torch.zeros(4, 16), residual, normed, inject, 4)
    with pytest.raises(RuntimeError, match="same shape as residual"):
        tinyops.hc_combine(block, residual, torch.zeros(8, 32), inject, 4)
    with pytest.raises(RuntimeError, match="hc must be >= 1"):
        tinyops.hc_combine(block, residual, normed, inject, 0)
    with pytest.raises(RuntimeError, match="must be positive and divisible by hc"):
        tinyops.hc_combine(block, residual, normed, inject, 3)
    with pytest.raises(RuntimeError, match="block_output last dimension"):
        tinyops.hc_combine(torch.zeros(8, 15), residual, normed, inject, 4)
    with pytest.raises(RuntimeError, match="inject_weight shape"):
        tinyops.hc_combine(block, residual, normed, torch.zeros(4, 32), 4)
    with pytest.raises(RuntimeError, match="inject_weight shape"):
        tinyops.hc_combine(block, residual, normed, torch.zeros(3, 64), 4)
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.hc_combine(block, residual, normed, inject.half(), 4)

    # hc_combine_norm specific checks
    with pytest.raises(RuntimeError, match="norm_weight must have the same dtype"):
        tinyops.hc_combine_norm(block, residual, normed, inject, weight.half(), 4, 1e-6)
    with pytest.raises(RuntimeError, match="norm_weight shape"):
        tinyops.hc_combine_norm(block, residual, normed, inject, torch.zeros(32), 4, 1e-6)
    with pytest.raises(RuntimeError, match="norm_weight must be contiguous"):
        tinyops.hc_combine_norm(
            block, residual, normed, inject, weight.reshape(4, 16).t().contiguous().t(), 4, 1e-6
        )
    with pytest.raises(RuntimeError, match="eps must be non-negative"):
        tinyops.hc_combine_norm(block, residual, normed, inject, weight, 4, -1e-3)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.hc_combine(
                block, residual, normed, inject.cuda(), 4
            )
        with pytest.raises(RuntimeError, match="same device as residual"):
            tinyops.hc_combine_norm(
                block, residual, normed, inject, weight.cuda(), 4, 1e-6
            )


def test_hc_combine_torch_ops_namespace():
    block, residual, normed, inject, weight = _make_inputs(
        (8,), 16, 4, torch.float32, "cpu", seed=2
    )
    out = torch.ops.tinyops.hc_combine(block, residual, normed, inject, 4)
    torch.testing.assert_close(
        out, _ref_combine(block, residual, normed, inject, 4), **TOLERANCES[torch.float32]
    )
    combined, normalized = torch.ops.tinyops.hc_combine_norm(
        block, residual, normed, inject, weight, 4, 1e-6
    )
    ref_c, ref_n = _ref_combine_norm(block, residual, normed, inject, weight, 4, 1e-6)
    torch.testing.assert_close(combined, ref_c, **TOLERANCES[torch.float32])
    torch.testing.assert_close(normalized, ref_n, **TOLERANCES[torch.float32])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "leading,hs,hc",
    [((64,), 64, 4), ((4,), 16, 4)],
    ids=str,
)
def test_hc_combine_cuda_graph_capture_replay(dtype, leading, hs, hc):
    device = torch.device("cuda:0")
    static_block, static_residual, static_normed, static_inject, static_weight = _make_inputs(
        leading, hs, hc, dtype, device, seed=3
    )

    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.hc_combine(
                static_block, static_residual, static_normed, static_inject, hc
            )
            _ = tinyops.hc_combine_norm(
                static_block, static_residual, static_normed, static_inject, static_weight, hc, 1e-6
            )
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = tinyops.hc_combine(
            static_block, static_residual, static_normed, static_inject, hc
        )
        static_combined, static_normalized = tinyops.hc_combine_norm(
            static_block, static_residual, static_normed, static_inject, static_weight, hc, 1e-6
        )

    for seed in (4, 5):
        new = _make_inputs(leading, hs, hc, dtype, device, seed=seed)
        for dst, src in zip(
            (static_block, static_residual, static_normed, static_inject, static_weight), new
        ):
            dst.copy_(src)
        graph.replay()
        ref_out = _ref_combine(
            static_block, static_residual, static_normed, static_inject, hc
        )
        ref_c, ref_n = _ref_combine_norm(
            static_block, static_residual, static_normed, static_inject, static_weight, hc, 1e-6
        )
        torch.testing.assert_close(static_out, ref_out, **TOLERANCES[dtype])
        torch.testing.assert_close(static_combined, ref_c, **TOLERANCES[dtype])
        torch.testing.assert_close(static_normalized, ref_n, **TOLERANCES[dtype])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_hc_combine_non_default_stream(dtype):
    device = torch.device("cuda:0")
    block, residual, normed, inject, weight = _make_inputs((128,), 128, 4, dtype, device, seed=6)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        out = tinyops.hc_combine(block, residual, normed, inject, 4)
        combined, normalized = tinyops.hc_combine_norm(
            block, residual, normed, inject, weight, 4, 1e-6
        )
    stream.synchronize()

    ref_out = _ref_combine(block, residual, normed, inject, 4)
    ref_c, ref_n = _ref_combine_norm(block, residual, normed, inject, weight, 4, 1e-6)
    torch.testing.assert_close(out, ref_out, **TOLERANCES[dtype])
    torch.testing.assert_close(combined, ref_c, **TOLERANCES[dtype])
    torch.testing.assert_close(normalized, ref_n, **TOLERANCES[dtype])
