"""Tests for tinyops.qwen4_gate_value and tinyops.qwen4_gate_reduce."""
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
# (tokens, hc, hidden)
SHAPES = [(1, 4, 8), (5, 4, 16), (16, 1, 32), (32, 4, 2560), (0, 4, 8)]
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _round_dtype(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if dtype == torch.float32:
        return x
    return x.to(dtype).float()


def _ref_gate_value(gate, value):
    dtype = gate.dtype
    g = gate[..., 0].float()
    magnitude = torch.clamp(g.abs(), min=1e-6)
    root = _round_dtype(torch.sqrt(magnitude), dtype)
    transformed = _round_dtype(root * torch.sign(g), dtype)
    activated = _round_dtype(torch.sigmoid(transformed), dtype)
    return (activated.unsqueeze(-1) * value.float().unsqueeze(-2)).to(dtype)


def _ref_gate_reduce(key, query, value):
    dtype = key.dtype
    product = _round_dtype(key.float() * query.float(), dtype)
    gate = _round_dtype(product.sum(dim=-1, keepdim=True), dtype)
    gate = _round_dtype(gate * (key.shape[-1] ** -0.5), dtype)
    magnitude = _round_dtype(torch.clamp(gate.abs(), min=1e-6), dtype)
    root = _round_dtype(torch.sqrt(magnitude), dtype)
    transformed = _round_dtype(root * torch.sign(gate), dtype)
    activated = _round_dtype(torch.sigmoid(transformed), dtype)
    return (activated * value.float().unsqueeze(-2)).to(dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("tokens,hc,hidden", SHAPES, ids=str)
def test_qwen4_gate_value(device, dtype, tokens, hc, hidden):
    torch.manual_seed(0)
    gate = (torch.randn(tokens, hc, 1, device=device) * 3.0).to(dtype)
    value = torch.randn(tokens, hidden, device=device, dtype=dtype)
    gate_before, value_before = gate.clone(), value.clone()

    out = tinyops.qwen4_gate_value(gate, value)

    ref = _ref_gate_value(gate, value)
    assert out.shape == (tokens, hc, hidden)
    assert out.dtype == dtype
    assert out.device == gate.device
    assert out.is_contiguous()
    torch.testing.assert_close(out, ref, **TOLERANCES[dtype])
    torch.testing.assert_close(gate, gate_before, rtol=0, atol=0)
    torch.testing.assert_close(value, value_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("tokens,hc,hidden", SHAPES, ids=str)
def test_qwen4_gate_reduce(device, dtype, tokens, hc, hidden):
    torch.manual_seed(1)
    key = torch.randn(tokens, hc, hidden, device=device, dtype=dtype)
    query = torch.randn(tokens, hc, hidden, device=device, dtype=dtype)
    value = torch.randn(tokens, hidden, device=device, dtype=dtype)
    key_before, query_before, value_before = key.clone(), query.clone(), value.clone()

    out = tinyops.qwen4_gate_reduce(key, query, value)

    ref = _ref_gate_reduce(key, query, value)
    assert out.shape == (tokens, hc, hidden)
    assert out.dtype == dtype
    assert out.device == key.device
    assert out.is_contiguous()
    torch.testing.assert_close(out, ref, **TOLERANCES[dtype])
    torch.testing.assert_close(key, key_before, rtol=0, atol=0)
    torch.testing.assert_close(query, query_before, rtol=0, atol=0)
    torch.testing.assert_close(value, value_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_qwen4_gate_edge_values(device, dtype):
    torch.manual_seed(2)
    hc, hidden = 4, 16
    special = torch.tensor(
        [0.0, 1e-8, -1e-8, 1e-6, -1e-6, 1e-4, -1e-4, 1e-2, -1e-2, 0.5, -0.5, 1.0, -1.0, 10.0, -10.0, 1e4],
        device=device,
        dtype=dtype,
    )
    # (tokens=4, hc=4) covers the 16 special gate values.
    gate = special.reshape(4, hc, 1).contiguous()
    value = torch.tensor(
        [[0.0, 1.0, -1.0, 2.0, 0.5, -0.5, 1e-3, -1e-3, 3.0, -3.0, 0.1, -0.1, 4.0, -4.0, 1e2, -1e2]]
        * 4,
        device=device,
        dtype=dtype,
    )
    out = tinyops.qwen4_gate_value(gate, value)
    torch.testing.assert_close(out, _ref_gate_value(gate, value), **TOLERANCES[dtype])

    # Build key/query whose hidden dot product reproduces the same gate values:
    # key[:, :, 0] = g * sqrt(hidden), query = 1 elsewhere 0 -> sum = g * sqrt(hidden).
    sqrt_h = hidden ** 0.5
    key = torch.zeros(4, hc, hidden, device=device, dtype=dtype)
    query = torch.zeros(4, hc, hidden, device=device, dtype=dtype)
    key[..., 0] = (special.reshape(4, hc).float() * sqrt_h).to(dtype)
    query[..., 0] = 1.0
    out2 = tinyops.qwen4_gate_reduce(key, query, value)
    torch.testing.assert_close(out2, _ref_gate_reduce(key, query, value), **TOLERANCES[dtype])


def test_qwen4_gate_validation():
    gate = torch.randn(2, 4, 1, dtype=torch.float32)
    value = torch.randn(2, 16, dtype=torch.float32)
    key = torch.randn(2, 4, 16, dtype=torch.float32)
    query = torch.randn(2, 4, 16, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="gate has unsupported dtype"):
        tinyops.qwen4_gate_value(gate.int(), value)
    with pytest.raises(RuntimeError, match="value has unsupported dtype"):
        tinyops.qwen4_gate_value(gate, value.int())
    with pytest.raises(RuntimeError, match="gate must have shape"):
        tinyops.qwen4_gate_value(torch.randn(2, 4), value)
    with pytest.raises(RuntimeError, match="gate must have shape"):
        tinyops.qwen4_gate_value(torch.randn(2, 4, 2), value)
    with pytest.raises(RuntimeError, match="value must have shape"):
        tinyops.qwen4_gate_value(gate, torch.randn(2, 4, 16))
    with pytest.raises(RuntimeError, match="value.size\\(0\\)"):
        tinyops.qwen4_gate_value(gate, torch.randn(3, 16))
    with pytest.raises(RuntimeError, match="hc must be > 0"):
        tinyops.qwen4_gate_value(torch.randn(2, 0, 1), value)
    with pytest.raises(RuntimeError, match="hidden must be > 0"):
        tinyops.qwen4_gate_value(gate, torch.randn(2, 0))
    with pytest.raises(RuntimeError, match="gate must be contiguous"):
        tinyops.qwen4_gate_value(torch.randn(4, 2, 1).transpose(0, 1), value)
    with pytest.raises(RuntimeError, match="value must be contiguous"):
        tinyops.qwen4_gate_value(gate, torch.randn(16, 2).t())

    with pytest.raises(RuntimeError, match="key has unsupported dtype"):
        tinyops.qwen4_gate_reduce(key.int(), query, value)
    with pytest.raises(RuntimeError, match="query must have the same dtype as key"):
        tinyops.qwen4_gate_reduce(key, query.half(), value)
    with pytest.raises(RuntimeError, match="value must have the same dtype as key"):
        tinyops.qwen4_gate_reduce(key, query, value.half())
    with pytest.raises(RuntimeError, match="query shape"):
        tinyops.qwen4_gate_reduce(key, torch.randn(2, 2, 16), value)
    with pytest.raises(RuntimeError, match="key must have shape"):
        tinyops.qwen4_gate_reduce(torch.randn(2, 64), query, value)
    with pytest.raises(RuntimeError, match="value must have shape"):
        tinyops.qwen4_gate_reduce(key, query, torch.randn(2, 4, 16))
    with pytest.raises(RuntimeError, match="value.size\\(0\\)"):
        tinyops.qwen4_gate_reduce(key, query, torch.randn(3, 16))
    with pytest.raises(RuntimeError, match="value.size\\(1\\)"):
        tinyops.qwen4_gate_reduce(key, query, torch.randn(2, 8))
    with pytest.raises(RuntimeError, match="hc must be > 0"):
        tinyops.qwen4_gate_reduce(torch.randn(2, 0, 16), torch.randn(2, 0, 16), value)
    with pytest.raises(RuntimeError, match="hidden must be > 0"):
        tinyops.qwen4_gate_reduce(torch.randn(2, 4, 0), torch.randn(2, 4, 0), torch.randn(2, 0))
    with pytest.raises(RuntimeError, match="key must be contiguous"):
        tinyops.qwen4_gate_reduce(torch.randn(2, 16, 4).transpose(1, 2), query, value)
    with pytest.raises(RuntimeError, match="query must be contiguous"):
        tinyops.qwen4_gate_reduce(key, torch.randn(2, 16, 4).transpose(1, 2), value)
    with pytest.raises(RuntimeError, match="value must be contiguous"):
        tinyops.qwen4_gate_reduce(key, query, torch.randn(16, 2).t())

    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="value must be on the same device as gate"):
            tinyops.qwen4_gate_value(gate, value.cuda())
        with pytest.raises(RuntimeError, match="query must be on the same device as key"):
            tinyops.qwen4_gate_reduce(key, query.cuda(), value)
        with pytest.raises(RuntimeError, match="value must be on the same device as key"):
            tinyops.qwen4_gate_reduce(key, query, value.cuda())


def test_qwen4_gate_torch_ops_namespace():
    torch.manual_seed(3)
    gate = torch.randn(3, 2, 1, dtype=torch.bfloat16)
    value = torch.randn(3, 32, dtype=torch.bfloat16)
    key = torch.randn(3, 2, 32, dtype=torch.bfloat16)
    query = torch.randn(3, 2, 32, dtype=torch.bfloat16)
    out1 = torch.ops.tinyops.qwen4_gate_value(gate, value)
    out2 = torch.ops.tinyops.qwen4_gate_reduce(key, query, value)
    torch.testing.assert_close(out1, _ref_gate_value(gate, value), **TOLERANCES[torch.bfloat16])
    torch.testing.assert_close(
        out2, _ref_gate_reduce(key, query, value), **TOLERANCES[torch.bfloat16]
    )


@requires_cuda
@pytest.mark.parametrize("op", ["value", "reduce"])
@pytest.mark.parametrize("tokens", [1, 16], ids=["decode", "prefill"])
def test_qwen4_gate_cuda_graph_capture_replay(op, tokens):
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    hc, hidden = 4, 64
    torch.manual_seed(4)
    static_gate = torch.randn(tokens, hc, 1, device=device, dtype=dtype)
    static_key = torch.randn(tokens, hc, hidden, device=device, dtype=dtype)
    static_query = torch.randn(tokens, hc, hidden, device=device, dtype=dtype)
    static_value = torch.randn(tokens, hidden, device=device, dtype=dtype)

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            if op == "value":
                _ = tinyops.qwen4_gate_value(static_gate, static_value)
            else:
                _ = tinyops.qwen4_gate_reduce(static_key, static_query, static_value)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        if op == "value":
            static_out = tinyops.qwen4_gate_value(static_gate, static_value)
        else:
            static_out = tinyops.qwen4_gate_reduce(static_key, static_query, static_value)

    for seed in (10, 11):
        torch.manual_seed(seed)
        static_gate.copy_(torch.randn_like(static_gate) * 2.0)
        static_key.copy_(torch.randn_like(static_key))
        static_query.copy_(torch.randn_like(static_query))
        static_value.copy_(torch.randn_like(static_value))
        graph.replay()
        if op == "value":
            ref = _ref_gate_value(static_gate, static_value)
        else:
            ref = _ref_gate_reduce(static_key, static_query, static_value)
        torch.testing.assert_close(static_out, ref, **TOLERANCES[dtype])


@requires_cuda
def test_qwen4_gate_non_default_stream():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.manual_seed(5)
    gate = torch.randn(8, 4, 1, device=device, dtype=dtype)
    key = torch.randn(8, 4, 128, device=device, dtype=dtype)
    query = torch.randn(8, 4, 128, device=device, dtype=dtype)
    value = torch.randn(8, 128, device=device, dtype=dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        out1 = tinyops.qwen4_gate_value(gate, value)
        out2 = tinyops.qwen4_gate_reduce(key, query, value)
    stream.synchronize()
    torch.testing.assert_close(out1, _ref_gate_value(gate, value), **TOLERANCES[dtype])
    torch.testing.assert_close(out2, _ref_gate_reduce(key, query, value), **TOLERANCES[dtype])
