"""Tests for tinyops.silu_and_mul_quant (fused SwiGLU + per-token int8 quant)."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
SHAPES = [
    (1,),
    (7,),
    (9,),
    (1023,),
    (4, 8),
    (1024, 33),
    (2, 3, 4),
]
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_silu_and_mul_quant(device, dtype, shape):
    torch.manual_seed(0)
    gate = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    up = (torch.randn(shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    gate_before = gate.clone()
    up_before = up.clone()

    q, scale = tinyops.silu_and_mul_quant(gate, up)

    assert q.dtype == torch.int8 and q.shape == gate.shape
    assert scale.dtype == torch.float32 and scale.shape == gate.shape[:-1]
    assert q.device == gate.device and scale.device == gate.device
    assert q.is_contiguous() and scale.is_contiguous()

    # Reference value: silu_and_mul's exact rounding boundary, quantized in fp32.
    ref_y = tinyops.silu_and_mul(gate, up).float()
    # Scale matches up to fast-exp differences in silu; dequantized output must
    # stay within the quantization step of the reference activation.
    deq = q.float() * scale.unsqueeze(-1)
    bound = scale.unsqueeze(-1) * 1.05 + ref_y.abs() * 1e-4 + 1e-5
    assert torch.all((deq - ref_y).abs() <= bound), (
        f"max err {(deq - ref_y).abs().max().item()} exceeds bound"
    )
    assert torch.all(scale >= 0)
    torch.testing.assert_close(gate, gate_before, rtol=0, atol=0)
    torch.testing.assert_close(up, up_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_silu_and_mul_quant_zero_rows(device, dtype):
    gate = torch.full((4, 16), -1000.0, dtype=dtype, device=device)
    up = torch.ones_like(gate)
    gate[2] = 0.0
    up[2] = 0.0
    q, scale = tinyops.silu_and_mul_quant(gate, up)

    # silu(-1000) underflows to 0 -> rows 0, 1, 3 are all zero; row 2 is 0 * 0 = 0.
    assert torch.all(q == 0)
    assert torch.all(scale == 0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0,), (0, 8), (2, 0, 3)], ids=str)
def test_silu_and_mul_quant_empty(device, shape):
    gate = torch.empty(shape, dtype=torch.float32, device=device)
    up = torch.empty(shape, dtype=torch.float32, device=device)
    q, scale = tinyops.silu_and_mul_quant(gate, up)
    assert q.shape == shape and q.dtype == torch.int8
    assert scale.shape == shape[:-1] and scale.dtype == torch.float32


def test_silu_and_mul_quant_validation():
    gate = torch.randn(4, 8)
    with pytest.raises(RuntimeError, match="at least 1 dimension"):
        tinyops.silu_and_mul_quant(torch.tensor(1.0), torch.tensor(1.0))
    with pytest.raises(RuntimeError, match="same shape"):
        tinyops.silu_and_mul_quant(gate, torch.randn(4, 4))
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.silu_and_mul_quant(gate, torch.randn(4, 8, dtype=torch.float16))
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.silu_and_mul_quant(gate.t(), torch.ones(8, 4))
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.silu_and_mul_quant(gate.int(), torch.ones(4, 8, dtype=torch.int32))
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.silu_and_mul_quant(gate, torch.randn(4, 8, device="cuda:0"))


def test_torch_ops_namespace():
    torch.manual_seed(1)
    gate = torch.randn(8, 32)
    up = torch.randn(8, 32)
    q, scale = torch.ops.tinyops.silu_and_mul_quant(gate, up)
    deq = q.float() * scale.unsqueeze(-1)
    ref = F.silu(gate) * up
    bound = scale.unsqueeze(-1) * 1.05 + ref.abs() * 1e-4 + 1e-5
    assert torch.all((deq - ref).abs() <= bound)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_silu_and_mul_quant_cuda_graph_capture_replay(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(2)
    static_gate = (torch.randn(256, 128, dtype=torch.float32, device=device) * 2.0).to(dtype)
    static_up = (torch.randn(256, 128, dtype=torch.float32, device=device) * 2.0).to(dtype)
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.silu_and_mul_quant(static_gate, static_up)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_q, static_scale = tinyops.silu_and_mul_quant(static_gate, static_up)

    for seed in (1, 2):
        torch.manual_seed(seed)
        static_gate.copy_((torch.randn(256, 128, dtype=torch.float32, device=device) * 2.0).to(dtype))
        static_up.copy_((torch.randn(256, 128, dtype=torch.float32, device=device) * 2.0).to(dtype))
        graph.replay()
        ref_y = tinyops.silu_and_mul(static_gate, static_up).float()
        deq = static_q.float() * static_scale.unsqueeze(-1)
        bound = static_scale.unsqueeze(-1) * 1.05 + ref_y.abs() * 1e-4 + 1e-5
        assert torch.all((deq - ref_y).abs() <= bound)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_silu_and_mul_quant_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    gate = (torch.randn((1 << 18) + 3, dtype=torch.float32, device=device) * 2.0).to(dtype)
    up = (torch.randn((1 << 18) + 3, dtype=torch.float32, device=device) * 2.0).to(dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        q, scale = tinyops.silu_and_mul_quant(gate, up)
    stream.synchronize()

    ref_y = tinyops.silu_and_mul(gate, up).float()
    deq = q.float() * scale.unsqueeze(-1)
    bound = scale.unsqueeze(-1) * 1.05 + ref_y.abs() * 1e-4 + 1e-5
    assert torch.all((deq - ref_y).abs() <= bound)
