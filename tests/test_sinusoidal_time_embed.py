"""Tests for tinyops.sinusoidal_time_embed (pi0.5 flow-matching time embedding)."""
from __future__ import annotations

import math

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
# float32 scaling can reach ~1570 for large dimensions, where a 1-2 ulp pow
# difference vs torch's eager float32 chain amplifies to ~1e-4 in sin/cos.
TOLERANCES = {
    torch.float32: dict(rtol=2e-4, atol=3e-4),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _reference(time, dimension, min_period=4e-3, max_period=4.0):
    half = dimension // 2
    fraction = torch.linspace(0.0, 1.0, half, dtype=torch.float32, device=time.device)
    period = min_period * (max_period / min_period) ** fraction
    scaling = 1.0 / period * 2.0 * math.pi
    sin_input = scaling[None, :] * time[:, None].to(torch.float32)
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1).to(time.dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("dimension", [2, 16, 64, 256, 1024], ids=str)
@pytest.mark.parametrize("batch", [0, 1, 7], ids=str)
def test_sinusoidal_time_embed(device, dtype, dimension, batch):
    torch.manual_seed(0)
    time = torch.rand(batch, dtype=torch.float32, device=device).to(dtype)
    out = tinyops.sinusoidal_time_embed(time, dimension)
    ref = _reference(time, dimension)
    assert out.shape == (batch, dimension)
    assert out.dtype == time.dtype and out.device == time.device
    assert out.is_contiguous()
    torch.testing.assert_close(out, ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "min_period,max_period",
    [(4e-3, 4.0), (0.01, 10.0), (1.0, 1.0), (0.5, 2.0)],
    ids=str,
)
def test_sinusoidal_time_embed_custom_periods(device, dtype, min_period, max_period):
    torch.manual_seed(1)
    time = (torch.randn(5, device=device) * 2.0).to(dtype)
    out = tinyops.sinusoidal_time_embed(
        time, 32, min_period=min_period, max_period=max_period
    )
    ref = _reference(time, 32, min_period=min_period, max_period=max_period)
    torch.testing.assert_close(out, ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
def test_sinusoidal_time_embed_edge_values(device):
    time = torch.tensor([0.0, 1.0, 0.5, -0.25, 3.0], dtype=torch.float32, device=device)
    out = tinyops.sinusoidal_time_embed(time, 16, min_period=1.0, max_period=4.0)
    ref = _reference(time, 16, min_period=1.0, max_period=4.0)
    torch.testing.assert_close(out, ref, rtol=2e-4, atol=2e-4)
    # time == 0 -> sin part 0, cos part 1.
    torch.testing.assert_close(out[0, :8], torch.zeros(8, device=device), rtol=0, atol=1e-6)
    torch.testing.assert_close(out[0, 8:], torch.ones(8, device=device), rtol=0, atol=1e-6)


def test_sinusoidal_time_embed_pi05_time_mlp_pipeline():
    torch.manual_seed(2)
    time = torch.rand(3, dtype=torch.bfloat16)
    emb = tinyops.sinusoidal_time_embed(time, 32)  # (3, 32) bf16
    w1 = torch.randn(64, 32, dtype=torch.bfloat16) * 0.1
    b1 = torch.randn(64, dtype=torch.bfloat16) * 0.1
    w2 = torch.randn(1024, 64, dtype=torch.bfloat16) * 0.1
    b2 = torch.randn(1024, dtype=torch.bfloat16) * 0.1
    h = tinyops.silu(tinyops.linear(emb, w1, b1))
    cond = tinyops.silu(tinyops.linear(h, w2, b2))
    assert cond.shape == (3, 1024) and cond.dtype == torch.bfloat16
    assert torch.isfinite(cond).all()


def test_sinusoidal_time_embed_torch_ops_namespace():
    time = torch.tensor([0.25, 0.75], dtype=torch.float32)
    out = torch.ops.tinyops.sinusoidal_time_embed(time, 8, 4e-3, 4.0)
    ref = _reference(time, 8)
    torch.testing.assert_close(out, ref, rtol=2e-4, atol=3e-4)


def test_sinusoidal_time_embed_validation():
    time = torch.rand(4, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="time must be 1-D"):
        tinyops.sinusoidal_time_embed(time.view(2, 2), 8)
    with pytest.raises(RuntimeError, match="time must be 1-D"):
        tinyops.sinusoidal_time_embed(time[0], 8)
    with pytest.raises(RuntimeError, match="time must be contiguous"):
        tinyops.sinusoidal_time_embed(torch.rand(8, dtype=torch.float32)[::2], 8)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.sinusoidal_time_embed(time.int(), 8)
    with pytest.raises(RuntimeError, match="dimension must be a positive even integer"):
        tinyops.sinusoidal_time_embed(time, 7)
    with pytest.raises(RuntimeError, match="dimension must be a positive even integer"):
        tinyops.sinusoidal_time_embed(time, 0)
    with pytest.raises(RuntimeError, match="dimension must be a positive even integer"):
        tinyops.sinusoidal_time_embed(time, -4)
    with pytest.raises(RuntimeError, match="min_period must be > 0"):
        tinyops.sinusoidal_time_embed(time, 8, min_period=0.0)
    with pytest.raises(RuntimeError, match="min_period must be > 0"):
        tinyops.sinusoidal_time_embed(time, 8, min_period=-1.0)
    with pytest.raises(RuntimeError, match="max_period must be > 0"):
        tinyops.sinusoidal_time_embed(time, 8, max_period=0.0)
    with pytest.raises(RuntimeError, match="max_period must be > 0"):
        tinyops.sinusoidal_time_embed(time, 8, max_period=float("nan"))


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_sinusoidal_time_embed_cuda_graph_and_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    static_time = torch.rand(4, dtype=torch.float32, device=device).to(dtype)

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.sinusoidal_time_embed(static_time, 32)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = tinyops.sinusoidal_time_embed(static_time, 32)

    static_time.copy_(torch.linspace(0.1, 0.9, 4, device=device).to(dtype))
    graph.replay()
    ref = _reference(static_time, 32)
    torch.testing.assert_close(static_out, ref, **TOLERANCES[dtype])

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        out = tinyops.sinusoidal_time_embed(static_time, 32)
    stream.synchronize()
    torch.testing.assert_close(out, ref, **TOLERANCES[dtype])

    side2 = torch.cuda.Stream(device=device)
    side2.wait_stream(torch.cuda.current_stream(device))
    out2 = tinyops.sinusoidal_time_embed(static_time, 32, stream=side2)
    side2.synchronize()
    torch.testing.assert_close(out2, ref, **TOLERANCES[dtype])
