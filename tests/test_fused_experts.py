"""Tests for tinyops.fused_experts (fused MoE experts forward)."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: dict(rtol=1e-4, atol=2e-4),
    torch.float16: dict(rtol=3e-3, atol=2e-2),
    torch.bfloat16: dict(rtol=2e-2, atol=5e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _ref_fused_experts(hidden, w13, w2, topk_weights, topk_ids):
    T, H = hidden.shape
    E, N13, _ = w13.shape
    I = N13 // 2
    K = topk_weights.shape[1]
    dtype = hidden.dtype
    out = torch.zeros(T, H, dtype=torch.float32, device=hidden.device)
    for t in range(T):
        acc = torch.zeros(H, dtype=torch.float32, device=hidden.device)
        for j in range(K):
            e = int(topk_ids[t, j])
            w = float(topk_weights[t, j])
            gu = (hidden[t].float() @ w13[e].float().T).to(dtype)
            gate = gu[:I].float()
            up = gu[I:].float()
            act = (F.silu(gate).to(dtype).float() * up).to(dtype)
            down = (act.float() @ w2[e].float().T).to(dtype)
            acc += w * down.float()
        out[t] = acc
    return out.to(dtype)


def _make_inputs(T, H, I, E, K, dtype, device, seed=0):
    torch.manual_seed(seed)
    hidden = (torch.randn(T, H, device=device) * 0.5).to(dtype)
    w13 = (torch.randn(E, 2 * I, H, device=device) * 0.2).to(dtype)
    w2 = (torch.randn(E, H, I, device=device) * 0.2).to(dtype)
    logits = torch.randn(T, E, device=device)
    weights, ids = tinyops.topk_softmax(logits, K)
    return hidden, w13, w2, weights, ids


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("block_m", [8, 16, 32, 64, 5], ids=str)
def test_fused_experts(device, dtype, block_m):
    T, H, I, E, K = 7, 64, 32, 5, 3
    hidden, w13, w2, weights, ids = _make_inputs(T, H, I, E, K, dtype, device, seed=0)
    out = tinyops.fused_experts(hidden, w13, w2, weights, ids, block_m=block_m)
    ref = _ref_fused_experts(hidden, w13, w2, weights, ids)
    assert out.shape == (T, H) and out.dtype == dtype and out.device == hidden.device
    assert out.is_contiguous()
    torch.testing.assert_close(out, ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("block_m", [8, 16, 64], ids=str)
def test_fused_experts_matches_composed_pipeline(device, dtype, block_m):
    T, H, I, E, K = 9, 48, 24, 4, 2
    hidden, w13, w2, weights, ids = _make_inputs(T, H, I, E, K, dtype, device, seed=1)
    out = tinyops.fused_experts(hidden, w13, w2, weights, ids, block_m=block_m)

    sorted_ids, expert_ids, num_post = tinyops.moe_align_block_size(ids, E, block_m)
    xp = tinyops.moe_permute(hidden, sorted_ids, K)
    gate_up = tinyops.grouped_gemm(xp, w13, expert_ids, block_m, num_rows=num_post)
    act = tinyops.silu_and_mul(gate_up[:, :I].contiguous(), gate_up[:, I:].contiguous())
    down = tinyops.grouped_gemm(act, w2, expert_ids, block_m, num_rows=num_post)
    ref = tinyops.moe_sum_reduce(down, weights, sorted_ids, K, T)
    torch.testing.assert_close(out, ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_fused_experts_decode_single_token(device, dtype):
    T, H, I, E, K = 1, 128, 64, 8, 2
    hidden, w13, w2, weights, ids = _make_inputs(T, H, I, E, K, dtype, device, seed=2)
    out = tinyops.fused_experts(hidden, w13, w2, weights, ids, block_m=16)
    ref = _ref_fused_experts(hidden, w13, w2, weights, ids)
    torch.testing.assert_close(out, ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
def test_fused_experts_duplicate_experts_and_int64_ids(device):
    T, H, I, E, K = 5, 32, 16, 4, 4
    hidden, w13, w2, weights, _ = _make_inputs(T, H, I, E, K, torch.float32, device, seed=3)
    ids = torch.tensor(
        [[0, 0, 1, 2], [2, 2, 2, 0], [1, 1, 1, 1], [0, 2, 0, 2], [1, 0, 2, 1]],
        dtype=torch.int64,
        device=device,
    )
    out = tinyops.fused_experts(hidden, w13, w2, weights, ids, block_m=8)
    ref = _ref_fused_experts(hidden, w13, w2, weights, ids)
    torch.testing.assert_close(out, ref, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_fused_experts_zero_topk_and_empty(device):
    T, H, I, E, K = 4, 32, 16, 3, 2
    hidden, w13, w2, weights, ids = _make_inputs(T, H, I, E, K, torch.bfloat16, device, seed=4)
    out = tinyops.fused_experts(
        hidden, w13, w2, torch.empty(T, 0, device=device), torch.empty(T, 0, dtype=torch.int32,
                                                                        device=device)
    )
    assert out.shape == (T, H) and torch.all(out == 0)

    hidden0 = torch.empty(0, H, dtype=torch.bfloat16, device=device)
    w0 = torch.empty(0, 0, device=device)
    ids0 = torch.empty(0, 0, dtype=torch.int32, device=device)
    out0 = tinyops.fused_experts(hidden0, w13, w2, w0, ids0)
    assert out0.shape == (0, H)

    # Zero intermediate width -> zero output.
    w13_z = torch.empty(E, 0, H, dtype=torch.bfloat16, device=device)
    w2_z = torch.empty(E, H, 0, dtype=torch.bfloat16, device=device)
    out_z = tinyops.fused_experts(hidden, w13_z, w2_z, weights, ids)
    assert out_z.shape == (T, H) and torch.all(out_z == 0)


@pytest.mark.parametrize("device", DEVICES)
def test_fused_experts_validation(device):
    T, H, I, E, K = 4, 32, 16, 3, 2
    hidden, w13, w2, weights, ids = _make_inputs(T, H, I, E, K, torch.float32, device, seed=5)
    with pytest.raises(RuntimeError, match="hidden must be float32, float16 or bfloat16"):
        tinyops.fused_experts(hidden.to(torch.int32), w13, w2, weights, ids)
    with pytest.raises(RuntimeError, match="hidden must be 2-D"):
        tinyops.fused_experts(hidden.reshape(-1), w13, w2, weights, ids)
    with pytest.raises(RuntimeError, match="hidden must be contiguous"):
        tinyops.fused_experts(hidden.t().contiguous().t(), w13, w2, weights, ids)
    with pytest.raises(RuntimeError, match="w13 and w2 must have hidden's dtype"):
        tinyops.fused_experts(hidden, w13.half(), w2, weights, ids)
    with pytest.raises(RuntimeError, match="w13 must be 3-D"):
        tinyops.fused_experts(hidden, w13.reshape(E, -1), w2, weights, ids)
    with pytest.raises(RuntimeError, match="w13.size\\(1\\) must be even"):
        tinyops.fused_experts(
            hidden, torch.zeros(E, 2 * I + 1, H, device=device),
            torch.zeros(E, H, I, device=device), weights, ids,
        )
    with pytest.raises(RuntimeError, match="w2 must have shape"):
        tinyops.fused_experts(hidden, w13, w2[:, :, : I - 1].contiguous(), weights, ids)
    with pytest.raises(RuntimeError, match="topk_weights must be float32"):
        tinyops.fused_experts(hidden, w13, w2, weights.half(), ids)
    with pytest.raises(RuntimeError, match="topk_ids must be int32 or int64"):
        tinyops.fused_experts(hidden, w13, w2, weights, ids.float())
    with pytest.raises(RuntimeError, match="topk_weights/topk_ids must have shape"):
        tinyops.fused_experts(hidden, w13, w2, weights[:2], ids)
    with pytest.raises(RuntimeError, match="block_m must be >= 1"):
        tinyops.fused_experts(hidden, w13, w2, weights, ids, block_m=0)
    with pytest.raises(RuntimeError, match="topk_weights and topk_ids must be contiguous"):
        tinyops.fused_experts(hidden, w13, w2, weights.t().contiguous().t(), ids)
    if device == "cpu":
        bad_ids = ids.clone()
        bad_ids[0, 0] = E
        with pytest.raises(RuntimeError, match="out of range"):
            tinyops.fused_experts(hidden, w13, w2, weights, bad_ids)
        if CUDA_AVAILABLE:
            with pytest.raises(RuntimeError, match="on hidden's device"):
                tinyops.fused_experts(hidden, w13, w2, weights.cuda(), ids)


def test_fused_experts_torch_ops_namespace():
    T, H, I, E, K = 4, 32, 16, 3, 2
    hidden, w13, w2, weights, ids = _make_inputs(
        T, H, I, E, K, torch.float32, "cpu", seed=6
    )
    out = torch.ops.tinyops.fused_experts(hidden, w13, w2, weights, ids, 8)
    ref = _ref_fused_experts(hidden, w13, w2, weights, ids)
    torch.testing.assert_close(out, ref, **TOLERANCES[torch.float32])


@requires_cuda
def test_fused_experts_cuda_graph_capture_replay():
    device = torch.device("cuda:0")
    T, H, I, E, K, block_m = 8, 64, 32, 4, 2, 8
    static_hidden, static_w13, static_w2, static_weights, static_ids = _make_inputs(
        T, H, I, E, K, torch.bfloat16, device, seed=7
    )

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.fused_experts(
                static_hidden, static_w13, static_w2, static_weights, static_ids,
                block_m=block_m,
            )
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = tinyops.fused_experts(
            static_hidden, static_w13, static_w2, static_weights, static_ids, block_m=block_m
        )

    for seed in (8, 9):
        torch.manual_seed(seed)
        static_hidden.copy_(torch.randn_like(static_hidden) * 0.5)
        static_w13.copy_(torch.randn_like(static_w13) * 0.2)
        static_w2.copy_(torch.randn_like(static_w2) * 0.2)
        logits = torch.randn(T, E, device=device)
        w, ids = tinyops.topk_softmax(logits, K)
        static_weights.copy_(w)
        static_ids.copy_(ids)
        graph.replay()
        ref = _ref_fused_experts(static_hidden, static_w13, static_w2, static_weights, static_ids)
        torch.testing.assert_close(out, ref, **TOLERANCES[torch.bfloat16])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("block_m", [8, 64], ids=str)
def test_fused_experts_non_default_stream(dtype, block_m):
    device = torch.device("cuda:0")
    T, H, I, E, K = 6, 64, 32, 4, 3
    hidden, w13, w2, weights, ids = _make_inputs(T, H, I, E, K, dtype, device, seed=10)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        out = tinyops.fused_experts(
            hidden, w13, w2, weights, ids, block_m=block_m, stream=stream
        )
    stream.synchronize()
    ref = _ref_fused_experts(hidden, w13, w2, weights, ids)
    torch.testing.assert_close(out, ref, **TOLERANCES[dtype])
