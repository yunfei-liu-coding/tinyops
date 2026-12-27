"""Tests for tinyops.moe_permute_quant (fused expert permutation + int8 quant)."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _ref_gather(x, sorted_ids, topk):
    T, H = x.shape
    ids = sorted_ids.to(torch.int64)
    out = torch.zeros((ids.numel(), H), dtype=x.dtype, device=x.device)
    valid = (ids >= 0) & (ids < T * topk)
    if valid.any():
        out[valid] = x[ids[valid] // topk]
    return out


def _ref_quant_rows(xp, group_size):
    P, H = xp.shape
    xf = xp.float()
    if group_size == 0:
        max_abs = xf.abs().amax(dim=-1, keepdim=True)
        scale = max_abs / 127.0
        safe = torch.where(scale > 0, scale, torch.ones_like(scale))
        q = torch.round(xf / safe).clamp(-127, 127).to(torch.int8)
        q = torch.where(scale > 0, q, torch.zeros_like(q))
        return q, scale.squeeze(-1).contiguous()
    groups = H // group_size
    xg = xf.reshape(P, groups, group_size)
    max_abs = xg.abs().amax(dim=-1, keepdim=True)
    scale = max_abs / 127.0
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(xg / safe).clamp(-127, 127).to(torch.int8)
    q = torch.where(scale > 0, q, torch.zeros_like(q))
    return q.reshape(P, H), scale.squeeze(-1).contiguous()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("group_size", [0, 16, 32, 64], ids=str)
def test_moe_permute_quant(device, dtype, group_size):
    torch.manual_seed(0)
    T, H, topk = 7, 128, 3
    x = (torch.randn(T, H, device=device) * 0.7).to(dtype)
    # Mix valid (including duplicates), negative, out-of-range and padding ids.
    ids = torch.tensor(
        [20, 0, 20, 5, 13, 2, 7, 18, 10, 1, 4, 6, 9, 12, 15, 3, 17, 8, 11, 14, 19,
         -1, T * topk, T * topk + 3],
        dtype=torch.int32,
        device=device,
    )
    q, scale = tinyops.moe_permute_quant(x, ids, topk, group_size=group_size)
    xp = _ref_gather(x, ids, topk)
    ref_q, ref_scale = _ref_quant_rows(xp, group_size)
    assert q.dtype == torch.int8 and scale.dtype == torch.float32
    assert q.device == x.device and scale.device == x.device
    assert q.shape == (ids.numel(), H)
    assert scale.shape == ((ids.numel(),) if group_size == 0 else (ids.numel(), H // group_size))
    assert torch.equal(q, ref_q)
    torch.testing.assert_close(scale, ref_scale, rtol=1e-6, atol=1e-7)
    # Padding rows are exactly zero.
    assert torch.all(q[-3:] == 0)
    assert torch.all(scale[-3:] == 0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("H,group_size", [(1, 0), (100, 0), (96, 16), (96, 32), (128, 128)], ids=str)
def test_moe_permute_quant_odd_sizes(device, dtype, H, group_size):
    torch.manual_seed(1)
    T, topk = 3, 2
    x = (torch.randn(T, H, device=device) * 0.5).to(dtype)
    ids = torch.tensor([0, 3, 1, 4, 2, 5], dtype=torch.int32, device=device)
    q, scale = tinyops.moe_permute_quant(x, ids, topk, group_size=group_size)
    xp = _ref_gather(x, ids, topk)
    ref_q, ref_scale = _ref_quant_rows(xp, group_size)
    assert torch.equal(q, ref_q)
    torch.testing.assert_close(scale, ref_scale, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("group_size", [0, 16], ids=str)
def test_moe_permute_quant_zero_rows_and_groups(device, group_size):
    torch.manual_seed(2)
    T, H, topk = 4, 64, 2
    x = torch.zeros(T, H, device=device, dtype=torch.float32)
    x[0] = 1.0
    x[1, :32] = -2.0
    x[2] = 0.0
    x[3] = 0.5
    ids = torch.tensor([0, 4, 2, 6, 1, 3, 5, 7], dtype=torch.int32, device=device)
    q, scale = tinyops.moe_permute_quant(x, ids, topk, group_size=group_size)
    xp = _ref_gather(x, ids, topk)
    ref_q, ref_scale = _ref_quant_rows(xp, group_size)
    assert torch.equal(q, ref_q)
    torch.testing.assert_close(scale, ref_scale, rtol=1e-6, atol=1e-7)
    # Zero rows / groups: q = 0 and scale = 0. Rows p=1 and p=6 map to token 2 (zeros);
    # row p=2 maps to token 1 whose second half is zero.
    if group_size == 0:
        for p in (1, 6):
            assert torch.all(q[p] == 0) and scale[p] == 0
    else:
        for p in (1, 6):
            assert torch.all(q[p] == 0) and torch.all(scale[p] == 0)
        assert scale[2, 0] > 0 and torch.any(q[2, :32] != 0)
        assert scale[2, 2] == 0 and torch.all(q[2, 32:] == 0)


@pytest.mark.parametrize("device", DEVICES)
def test_moe_permute_quant_int64_ids(device):
    torch.manual_seed(3)
    x = torch.randn(5, 64, device=device, dtype=torch.bfloat16)
    ids = torch.tensor([7, 0, 12, 3, -1, 99], dtype=torch.int64, device=device)
    q, scale = tinyops.moe_permute_quant(x, ids, 3, group_size=0)
    xp = _ref_gather(x, ids, 3)
    ref_q, ref_scale = _ref_quant_rows(xp, 0)
    assert torch.equal(q, ref_q)
    torch.testing.assert_close(scale, ref_scale, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("device", DEVICES)
def test_moe_permute_quant_matches_unfused_pipeline(device):
    torch.manual_seed(4)
    T, H, topk = 6, 128, 3
    x = torch.randn(T, H, device=device, dtype=torch.bfloat16)
    ids = torch.randint(0, T * topk, (T * topk,), dtype=torch.int32, device=device)
    sorted_ids = torch.cat([ids, torch.full((4,), T * topk, dtype=torch.int32, device=device)])
    for group_size in (0, 32):
        q, scale = tinyops.moe_permute_quant(x, sorted_ids, topk, group_size=group_size)
        xp = tinyops.moe_permute(x, sorted_ids, topk)
        if group_size == 0:
            ref_q, ref_scale = tinyops.quantize_per_token(xp)
            ref_scale = ref_scale.reshape(-1)
        else:
            ref_q, ref_scale = tinyops.quantize_per_token_group_int8(xp, group_size)
        assert torch.equal(q, ref_q)
        torch.testing.assert_close(scale, ref_scale, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("device", DEVICES)
def test_moe_permute_quant_empty(device):
    x = torch.empty(4, 64, device=device)
    ids = torch.empty(0, dtype=torch.int32, device=device)
    q, scale = tinyops.moe_permute_quant(x, ids, 2)
    assert q.shape == (0, 64) and q.dtype == torch.int8
    assert scale.shape == (0,) and scale.dtype == torch.float32

    q2, scale2 = tinyops.moe_permute_quant(x, ids, 2, group_size=16)
    assert q2.shape == (0, 64) and scale2.shape == (0, 4)


@pytest.mark.parametrize("device", DEVICES)
def test_moe_permute_quant_validation(device):
    x = torch.randn(4, 64, device=device)
    ids = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="x must be 2-D"):
        tinyops.moe_permute_quant(x.reshape(-1), ids, 2)
    with pytest.raises(RuntimeError, match="x must be float32, float16 or bfloat16"):
        tinyops.moe_permute_quant(torch.zeros(4, 64, dtype=torch.int32, device=device), ids, 2)
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.moe_permute_quant(x.t().contiguous().t(), ids, 2)
    with pytest.raises(RuntimeError, match="sorted_token_ids must be 1-D"):
        tinyops.moe_permute_quant(x, ids.reshape(1, 3), 2)
    with pytest.raises(RuntimeError, match="sorted_token_ids must be int32 or int64"):
        tinyops.moe_permute_quant(x, ids.to(torch.float32), 2)
    with pytest.raises(RuntimeError, match="sorted_token_ids must be contiguous"):
        tinyops.moe_permute_quant(x, torch.arange(6, dtype=torch.int32, device=device)[::2], 2)
    with pytest.raises(RuntimeError, match="topk must be >= 1"):
        tinyops.moe_permute_quant(x, ids, 0)
    with pytest.raises(RuntimeError, match="group_size must be >= 0"):
        tinyops.moe_permute_quant(x, ids, 2, group_size=-1)
    with pytest.raises(RuntimeError, match="must be divisible by group_size"):
        tinyops.moe_permute_quant(x, ids, 2, group_size=48)
    if CUDA_AVAILABLE and device == "cpu":
        with pytest.raises(RuntimeError, match="on x's device"):
            tinyops.moe_permute_quant(x, ids.cuda(), 2)


def test_moe_permute_quant_torch_ops_namespace():
    torch.manual_seed(5)
    x = torch.randn(3, 32)
    ids = torch.tensor([0, 4, 2, 1, 5, 3], dtype=torch.int32)
    q, scale = torch.ops.tinyops.moe_permute_quant(x, ids, 2, 16)
    ref_q, ref_scale = _ref_quant_rows(_ref_gather(x, ids, 2), 16)
    assert torch.equal(q, ref_q)
    torch.testing.assert_close(scale, ref_scale, rtol=1e-6, atol=1e-7)


@requires_cuda
def test_moe_permute_quant_cuda_graph_capture_replay():
    device = torch.device("cuda:0")
    torch.manual_seed(6)
    T, H, topk = 8, 128, 3
    static_x = torch.randn(T, H, device=device, dtype=torch.bfloat16)
    static_ids = torch.randint(0, T * topk, (T * topk + 4,), dtype=torch.int32, device=device)
    static_ids[-4:] = T * topk

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.moe_permute_quant(static_x, static_ids, topk, group_size=32)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, scale = tinyops.moe_permute_quant(static_x, static_ids, topk, group_size=32)

    for seed in (7, 8):
        torch.manual_seed(seed)
        static_x.copy_(torch.randn_like(static_x))
        graph.replay()
        ref_q, ref_scale = _ref_quant_rows(_ref_gather(static_x, static_ids, topk), 32)
        assert torch.equal(q, ref_q)
        torch.testing.assert_close(scale, ref_scale, rtol=1e-6, atol=1e-7)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("group_size", [0, 32], ids=str)
def test_moe_permute_quant_non_default_stream(dtype, group_size):
    device = torch.device("cuda:0")
    torch.manual_seed(9)
    x = (torch.randn(5, 64, device=device) * 0.5).to(dtype)
    ids = torch.randint(0, 15, (12,), dtype=torch.int32, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        q, scale = tinyops.moe_permute_quant(x, ids, 3, group_size=group_size, stream=stream)
    stream.synchronize()
    ref_q, ref_scale = _ref_quant_rows(_ref_gather(x, ids, 3), group_size)
    assert torch.equal(q, ref_q)
    torch.testing.assert_close(scale, ref_scale, rtol=1e-6, atol=1e-7)
