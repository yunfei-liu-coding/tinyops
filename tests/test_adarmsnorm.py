"""Tests for tinyops.adarmsnorm against PyTorch's reference implementation."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: dict(rtol=2e-5, atol=2e-5),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}
# (x_shape, modulation_shape)
PATTERNS = [
    ((4, 8, 64), (4, 192)),  # (B, S, D) with per-batch modulation
    ((4, 8, 64), (1, 192)),  # (B, S, D) with a single broadcast row
    ((32, 64), (32, 192)),  # same-rank rows
    ((32, 64), (1, 192)),  # single row broadcast over tokens
    ((2, 3, 5, 128), (2, 3, 5, 384)),  # 4-D same-rank
    ((5, 1023), (5, 3069)),  # odd hidden (scalar path)
    ((6, 127), (1, 381)),  # odd hidden + broadcast
]
EPS = 1e-6
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _make_inputs(x_shape, mod_shape, dtype, device):
    x = (torch.randn(x_shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    modulation = (torch.randn(mod_shape, dtype=torch.float32, device=device) * 0.5).to(dtype)
    return x, modulation


def _reference(x, modulation, eps=EPS):
    dtype = x.dtype
    hidden = x.shape[-1]
    rows = x.numel() // hidden
    mod_rows = modulation.numel() // (3 * hidden)
    group = rows // mod_rows
    # Each modulation row broadcasts across ``group`` consecutive rows of x.
    mod = (
        modulation.reshape(mod_rows, 1, 3 * hidden)
        .expand(mod_rows, group, 3 * hidden)
        .reshape(*x.shape[:-1], 3 * hidden)
    )
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    scale, shift, _ = mod.chunk(3, dim=-1)
    out = (xf * inv_rms * (1.0 + scale.float()) + shift.float()).to(dtype)
    gate = modulation.chunk(3, dim=-1)[2].to(dtype)
    return out, gate


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("x_shape,mod_shape", PATTERNS, ids=str)
def test_adarmsnorm(device, dtype, x_shape, mod_shape):
    torch.manual_seed(0)
    x, modulation = _make_inputs(x_shape, mod_shape, dtype, device)
    x_before, mod_before = x.clone(), modulation.clone()

    out, gate = tinyops.adarmsnorm(x, modulation, EPS)
    ref_out, ref_gate = _reference(x, modulation)

    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert out.device == x.device
    assert out.is_contiguous()
    assert gate.shape == (*mod_shape[:-1], x_shape[-1])
    assert gate.dtype == x.dtype
    assert gate.device == x.device
    assert gate.is_contiguous()
    torch.testing.assert_close(out, ref_out, **TOLERANCES[dtype])
    torch.testing.assert_close(gate, ref_gate, rtol=0, atol=0)
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)
    torch.testing.assert_close(modulation, mod_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("eps", [1e-6, 1e-5, 1e-3], ids=str)
def test_adarmsnorm_eps_values(device, eps):
    torch.manual_seed(1)
    x, modulation = _make_inputs((4, 8, 128), (4, 384), torch.float32, device)
    out, gate = tinyops.adarmsnorm(x, modulation, eps)
    ref_out, ref_gate = _reference(x, modulation, eps)
    torch.testing.assert_close(out, ref_out, **TOLERANCES[torch.float32])
    torch.testing.assert_close(gate, ref_gate, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_adarmsnorm_default_eps(device):
    torch.manual_seed(2)
    x, modulation = _make_inputs((4, 8, 128), (1, 384), torch.float32, device)
    out, _ = tinyops.adarmsnorm(x, modulation)
    ref_out, _ = _reference(x, modulation, 1e-6)
    torch.testing.assert_close(out, ref_out, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_adarmsnorm_zero_rows(device):
    x = torch.empty((0, 16), dtype=torch.float32, device=device)
    modulation = torch.randn((1, 48), dtype=torch.float32, device=device)
    out, gate = tinyops.adarmsnorm(x, modulation, EPS)
    assert out.shape == (0, 16)
    assert out.dtype == x.dtype
    assert gate.shape == (1, 16)
    assert gate.dtype == x.dtype
    torch.testing.assert_close(gate, torch.zeros_like(gate), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_adarmsnorm_rejects_non_contiguous(device):
    x = torch.randn(8, 16, dtype=torch.float32, device=device).t()
    modulation = torch.randn(8, 24, dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.adarmsnorm(x, modulation, EPS)

    x = torch.randn(4, 8, dtype=torch.float32, device=device)
    modulation = torch.randn(4, 24, dtype=torch.float32, device=device).t()
    assert not modulation.is_contiguous()
    with pytest.raises(RuntimeError, match="modulation must be contiguous"):
        tinyops.adarmsnorm(x, modulation, EPS)


def test_adarmsnorm_rejects_bad_shapes():
    x = torch.randn(4, 8, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="does not match 3 \\* hidden_size"):
        tinyops.adarmsnorm(x, torch.randn(4, 16), EPS)
    with pytest.raises(RuntimeError, match="must be divisible by modulation rows"):
        tinyops.adarmsnorm(torch.randn(5, 8), torch.randn(2, 24), EPS)
    with pytest.raises(RuntimeError, match="at least one row"):
        tinyops.adarmsnorm(x, torch.empty(0, 24), EPS)
    with pytest.raises(RuntimeError, match="at least 1 dimension"):
        tinyops.adarmsnorm(torch.tensor(1.0), torch.randn(3), EPS)
    with pytest.raises(RuntimeError, match="modulation must have at least 1 dimension"):
        tinyops.adarmsnorm(x, torch.tensor(1.0), EPS)
    with pytest.raises(RuntimeError, match="normalized dimension must be > 0"):
        tinyops.adarmsnorm(torch.empty(2, 0), torch.empty(2, 0), EPS)


def test_adarmsnorm_rejects_dtype_and_device_mismatch():
    x = torch.randn(4, 8, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.adarmsnorm(x, torch.randn(4, 24, dtype=torch.float16), EPS)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.adarmsnorm(x, torch.randn(4, 24, device="cuda:0"), EPS)


def test_adarmsnorm_rejects_bad_inputs():
    x = torch.randn(4, 8, dtype=torch.float32)
    modulation = torch.randn(4, 24, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="eps must be non-negative"):
        tinyops.adarmsnorm(x, modulation, -1.0)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.adarmsnorm(x.to(torch.int32), modulation.to(torch.int32), EPS)


def test_torch_ops_namespace():
    torch.manual_seed(3)
    x, modulation = _make_inputs((4, 8, 64), (4, 192), torch.float32, "cpu")
    out, gate = torch.ops.tinyops.adarmsnorm(x, modulation, EPS)
    ref_out, ref_gate = _reference(x, modulation)
    torch.testing.assert_close(out, ref_out, **TOLERANCES[torch.float32])
    torch.testing.assert_close(gate, ref_gate, rtol=0, atol=0)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("mod_rows", [1, 8], ids=str)
def test_adarmsnorm_cuda_graph_capture_replay(dtype, mod_rows):
    device = torch.device("cuda:0")
    x_shape = (256, 1024)
    mod_shape = (mod_rows, 3072)
    torch.manual_seed(4)
    static_x, static_mod = _make_inputs(x_shape, mod_shape, dtype, device)

    # Warm up on a side stream so capture does not include lazy initialization.
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.adarmsnorm(static_x, static_mod, EPS)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out, static_gate = tinyops.adarmsnorm(static_x, static_mod, EPS)

    for seed in (1, 2):
        torch.manual_seed(seed)
        new_x, new_mod = _make_inputs(x_shape, mod_shape, dtype, device)
        static_x.copy_(new_x)
        static_mod.copy_(new_mod)
        graph.replay()
        ref_out, ref_gate = _reference(static_x, static_mod)
        torch.testing.assert_close(static_out, ref_out, **TOLERANCES[dtype])
        torch.testing.assert_close(static_gate, ref_gate, rtol=0, atol=0)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_adarmsnorm_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(5)
    x, modulation = _make_inputs((512, 1024), (16, 3072), dtype, device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        out, gate = tinyops.adarmsnorm(x, modulation, EPS)
    stream.synchronize()

    ref_out, ref_gate = _reference(x, modulation)
    torch.testing.assert_close(out, ref_out, **TOLERANCES[dtype])
    torch.testing.assert_close(gate, ref_gate, rtol=0, atol=0)
