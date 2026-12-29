"""Tests for tinyops.hc_mix (Qwen4 mHC low-rank mix)."""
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

# (leading shape, hidden hs, hc, lowrank L)
SHAPES = [
    ((1,), 8, 4, 4),  # decode, tiny
    ((1,), 64, 4, 32),  # decode GEMV fast path (aligned K and lowrank)
    ((1,), 256, 4, 64),  # decode GEMV fast path, wider
    ((3,), 16, 4, 8),
    ((16,), 24, 4, 16),
    ((17,), 32, 4, 32),
    ((33,), 64, 4, 33),  # odd lowrank
    ((64,), 40, 4, 20),  # hs not a multiple of 64
    ((65,), 12, 3, 9),  # hc=3, odd hs and lowrank
    ((7,), 16, 1, 5),  # hc=1
    ((4,), 8, 8, 16),  # hc=8
    ((128,), 128, 4, 64),  # prefill BM=64
    ((300,), 64, 4, 32),  # multiple BM=64 blocks
    ((2, 3), 16, 4, 8),  # 3-D input
]


def _ref(x, w_down, w_up, hc):
    hs = x.shape[-1] // hc
    a = (x.float() @ w_down.float().t()) / hc
    t = (a * torch.sigmoid(a)).to(x.dtype)
    g = torch.sigmoid(t.float() @ w_up.float().t())
    xg = x.float().reshape(*x.shape[:-1], hc, hs)
    gg = g.reshape(*x.shape[:-1], hc, hs)
    return (gg * xg).mean(dim=-2).to(x.dtype)


def _make_inputs(leading, hs, hc, lowrank, dtype, device, seed=0):
    torch.manual_seed(seed)
    K = hs * hc
    x = torch.randn(*leading, K, dtype=torch.float32, device=device)
    w_down = torch.randn(lowrank, K, dtype=torch.float32, device=device) * (1.0 / K**0.5)
    w_up = torch.randn(K, lowrank, dtype=torch.float32, device=device) * (1.0 / lowrank**0.5)
    return x.to(dtype), w_down.to(dtype), w_up.to(dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("leading,hs,hc,lowrank", SHAPES, ids=str)
def test_hc_mix(device, dtype, leading, hs, hc, lowrank):
    x, w_down, w_up = _make_inputs(leading, hs, hc, lowrank, dtype, device)
    x_before = x.clone()
    wd_before = w_down.clone()
    wu_before = w_up.clone()

    y = tinyops.hc_mix(x, w_down, w_up, hc)

    ref = _ref(x, w_down, w_up, hc)
    assert y.shape == ref.shape
    assert y.dtype == x.dtype
    assert y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, ref, **TOLERANCES[dtype])
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)
    torch.testing.assert_close(w_down, wd_before, rtol=0, atol=0)
    torch.testing.assert_close(w_up, wu_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_hc_mix_qwen4_shape(device):
    """Qwen4 mHC shape: hidden=2560, hc=4, lowrank=320."""
    torch.manual_seed(7)
    M, hs, hc, lowrank = 8, 2560, 4, 320
    K = hs * hc
    x = torch.randn(M, K, dtype=torch.float32, device=device).to(torch.bfloat16)
    w_down = (torch.randn(lowrank, K, device=device) * 0.02).to(torch.bfloat16)
    w_up = (torch.randn(K, lowrank, device=device) * 0.05).to(torch.bfloat16)
    y = tinyops.hc_mix(x, w_down, w_up, hc)
    assert y.shape == (M, hs) and y.dtype == torch.bfloat16
    torch.testing.assert_close(y, _ref(x, w_down, w_up, hc), **TOLERANCES[torch.bfloat16])


@pytest.mark.parametrize("device", DEVICES)
def test_hc_mix_zero_rows(device):
    x = torch.empty(0, 64, dtype=torch.bfloat16, device=device)
    w_down = torch.zeros(8, 64, dtype=torch.bfloat16, device=device)
    w_up = torch.zeros(64, 8, dtype=torch.bfloat16, device=device)
    y = tinyops.hc_mix(x, w_down, w_up, 4)
    assert y.shape == (0, 16)
    assert y.dtype == x.dtype
    assert y.device == x.device


def test_hc_mix_validation():
    x, w_down, w_up = _make_inputs((8,), 16, 4, 8, torch.float32, "cpu", seed=1)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.hc_mix(torch.zeros(8, 64, dtype=torch.int32), w_down, w_up, 4)
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.hc_mix(x.t(), w_down, w_up, 4)
    with pytest.raises(RuntimeError, match="at least 1 dimension"):
        tinyops.hc_mix(torch.tensor(1.0), w_down, w_up, 4)
    with pytest.raises(RuntimeError, match="same dtype as x"):
        tinyops.hc_mix(x, w_down.half(), w_up, 4)
    with pytest.raises(RuntimeError, match="same dtype as x"):
        tinyops.hc_mix(x, w_down, w_up.half(), 4)
    with pytest.raises(RuntimeError, match="w_down must be 2-D"):
        tinyops.hc_mix(x, w_down.reshape(-1), w_up, 4)
    with pytest.raises(RuntimeError, match="w_up must be 2-D"):
        tinyops.hc_mix(x, w_down, w_up.reshape(-1), 4)
    with pytest.raises(RuntimeError, match="w_down and w_up must be contiguous"):
        tinyops.hc_mix(x, w_down.t().contiguous().t(), w_up, 4)
    with pytest.raises(RuntimeError, match="hc must be >= 1"):
        tinyops.hc_mix(x, w_down, w_up, 0)
    with pytest.raises(RuntimeError, match="must be divisible by hc"):
        tinyops.hc_mix(x, w_down, w_up, 3)
    with pytest.raises(RuntimeError, match="does not match x last dim"):
        tinyops.hc_mix(x, torch.zeros(8, 32), w_up, 4)
    with pytest.raises(RuntimeError, match="w_up shape"):
        tinyops.hc_mix(x, w_down, torch.zeros(64, 7), 4)
    with pytest.raises(RuntimeError, match="w_up shape"):
        tinyops.hc_mix(x, w_down, torch.zeros(32, 8), 4)
    with pytest.raises(RuntimeError, match="lowrank must be > 0"):
        tinyops.hc_mix(x, torch.zeros(0, 64), torch.zeros(64, 0), 4)
    with pytest.raises(RuntimeError, match="last dimension must be > 0"):
        tinyops.hc_mix(torch.zeros(2, 0), torch.zeros(0, 0), torch.zeros(0, 0), 4)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.hc_mix(x, w_down, torch.zeros(64, 8, device="cuda:0"), 4)


def test_hc_mix_torch_ops_namespace():
    x, w_down, w_up = _make_inputs((8,), 16, 4, 8, torch.float32, "cpu", seed=2)
    y = torch.ops.tinyops.hc_mix(x, w_down, w_up, 4)
    torch.testing.assert_close(y, _ref(x, w_down, w_up, 4), **TOLERANCES[torch.float32])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "leading,hs,hc,lowrank",
    [((64,), 64, 4, 32), ((4,), 16, 4, 8)],
    ids=str,
)
def test_hc_mix_cuda_graph_capture_replay(dtype, leading, hs, hc, lowrank):
    device = torch.device("cuda:0")
    static_x, static_wd, static_wu = _make_inputs(
        leading, hs, hc, lowrank, dtype, device, seed=3
    )

    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.hc_mix(static_x, static_wd, static_wu, hc)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.hc_mix(static_x, static_wd, static_wu, hc)

    for seed in (4, 5):
        new_x, new_wd, new_wu = _make_inputs(
            leading, hs, hc, lowrank, dtype, device, seed=seed
        )
        static_x.copy_(new_x)
        static_wd.copy_(new_wd)
        static_wu.copy_(new_wu)
        graph.replay()
        torch.testing.assert_close(
            static_y, _ref(static_x, static_wd, static_wu, hc), **TOLERANCES[dtype]
        )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_hc_mix_non_default_stream(dtype):
    device = torch.device("cuda:0")
    x, w_down, w_up = _make_inputs((128,), 128, 4, 64, dtype, device, seed=6)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.hc_mix(x, w_down, w_up, 4)
    stream.synchronize()

    torch.testing.assert_close(y, _ref(x, w_down, w_up, 4), **TOLERANCES[dtype])
