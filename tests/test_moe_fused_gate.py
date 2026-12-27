"""Tests for tinyops.moe_fused_gate (fused MoE router gate)."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
SCORING_FUNCS = ["softmax", "sigmoid", "sqrtsoftplus"]
WEIGHT_TOLERANCES = {
    torch.float32: dict(rtol=1e-4, atol=1e-5),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _ref_moe_fused_gate(
    scores,
    topk,
    bias=None,
    scoring_func="softmax",
    normalize=True,
    routed_scaling_factor=1.0,
    num_expert_group=1,
    topk_group=1,
):
    s = scores.float()
    if scoring_func == "softmax":
        activated = torch.softmax(s, dim=-1)
    elif scoring_func == "sigmoid":
        activated = torch.sigmoid(s)
    else:
        activated = F.softplus(s).sqrt()
    rank = activated + (bias.float() if bias is not None else 0.0)
    if num_expert_group > 1:
        epg = rank.shape[-1] // num_expert_group
        grouped = rank.reshape(*rank.shape[:-1], num_expert_group, epg)
        # Sum of the top-2 values in each group (missing 2nd value -> -inf).
        if epg >= 2:
            group_score = grouped.topk(2, dim=-1).values.sum(dim=-1)
        else:
            group_score = grouped.squeeze(-1) + float("-inf")
        keep = group_score.argsort(dim=-1, descending=True, stable=True)[..., :topk_group]
        keep_bool = torch.zeros(
            *rank.shape[:-1], num_expert_group, dtype=torch.bool, device=rank.device
        )
        keep_bool.scatter_(-1, keep, True)
        mask = keep_bool.unsqueeze(-1).expand(*rank.shape[:-1], num_expert_group, epg)
        rank = rank.masked_fill(~mask.reshape_as(rank), float("-inf"))
    order = rank.argsort(dim=-1, descending=True, stable=True)[..., :topk]
    weights = activated.gather(-1, order)
    if normalize:
        total = weights.sum(dim=-1, keepdim=True)
        weights = weights / torch.where(total > 0, total, torch.ones_like(total))
    weights = weights * routed_scaling_factor
    return weights, order.to(torch.int32)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("scoring_func", SCORING_FUNCS)
def test_moe_fused_gate_scoring(device, dtype, scoring_func):
    torch.manual_seed(0)
    scores = (torch.randn(5, 16, device=device) * 1.5).to(dtype)
    bias = (torch.randn(16, device=device) * 0.2).to(dtype)
    weights, ids = tinyops.moe_fused_gate(
        scores,
        4,
        bias=bias,
        scoring_func=scoring_func,
        normalize=True,
        routed_scaling_factor=1.5,
        stream=None,
    )
    ref_w, ref_ids = _ref_moe_fused_gate(
        scores, 4, bias=bias, scoring_func=scoring_func, normalize=True,
        routed_scaling_factor=1.5,
    )
    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
    assert weights.shape == (5, 4) and ids.shape == (5, 4)
    assert weights.device == scores.device and ids.device == scores.device
    assert torch.equal(ids, ref_ids)
    tol = WEIGHT_TOLERANCES[dtype]
    torch.testing.assert_close(weights, ref_w, **tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("normalize", [True, False], ids=str)
@pytest.mark.parametrize("use_bias", [False, True], ids=str)
def test_moe_fused_gate_normalize_scale_bias(device, normalize, use_bias):
    torch.manual_seed(1)
    scores = torch.randn(4, 12, device=device)
    bias = torch.randn(12, device=device) * 0.1 if use_bias else None
    weights, ids = tinyops.moe_fused_gate(
        scores, 3, bias=bias, scoring_func="sigmoid", normalize=normalize,
        routed_scaling_factor=2.0,
    )
    ref_w, ref_ids = _ref_moe_fused_gate(
        scores, 3, bias=bias, scoring_func="sigmoid", normalize=normalize,
        routed_scaling_factor=2.0,
    )
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_w, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "num_expert_group,topk_group",
    [(4, 1), (4, 2), (2, 1), (8, 3)],
    ids=str,
)
@pytest.mark.parametrize("scoring_func", SCORING_FUNCS)
def test_moe_fused_gate_grouped_routing(device, num_expert_group, topk_group, scoring_func):
    torch.manual_seed(2)
    scores = torch.randn(6, 16, device=device, dtype=torch.bfloat16)
    bias = torch.randn(16, device=device, dtype=torch.float32) * 0.3
    weights, ids = tinyops.moe_fused_gate(
        scores,
        4,
        bias=bias,
        scoring_func=scoring_func,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
    )
    ref_w, ref_ids = _ref_moe_fused_gate(
        scores, 4, bias=bias, scoring_func=scoring_func,
        num_expert_group=num_expert_group, topk_group=topk_group,
    )
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_w, **WEIGHT_TOLERANCES[torch.bfloat16])


@pytest.mark.parametrize("device", DEVICES)
def test_moe_fused_gate_leading_dims_and_1d(device):
    torch.manual_seed(3)
    scores = torch.randn(2, 3, 8, device=device)
    weights, ids = tinyops.moe_fused_gate(scores, 2)
    ref_w, ref_ids = _ref_moe_fused_gate(scores, 2)
    assert weights.shape == (2, 3, 2) and ids.shape == (2, 3, 2)
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_w, rtol=1e-4, atol=1e-5)

    scores_1d = scores[0, 0]
    w1, i1 = tinyops.moe_fused_gate(scores_1d, 2)
    ref_w1, ref_i1 = _ref_moe_fused_gate(scores_1d, 2)
    assert w1.shape == (2,) and i1.shape == (2,)
    assert torch.equal(i1, ref_i1)
    torch.testing.assert_close(w1, ref_w1, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_moe_fused_gate_ties_are_deterministic(device):
    # Equal scores / equal bias -> lowest expert ids win.
    scores = torch.zeros(2, 8, device=device)
    weights, ids = tinyops.moe_fused_gate(scores, 3, scoring_func="sigmoid", normalize=False)
    expected = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.int32, device=device)
    assert torch.equal(ids, expected)
    torch.testing.assert_close(weights, torch.full((2, 3), 0.5, device=device))

    # All -inf scores: softmax produces zero weights but still deterministic ids.
    scores = torch.full((2, 4), float("-inf"), device=device)
    w_inf, i_inf = tinyops.moe_fused_gate(scores, 2, scoring_func="softmax")
    assert torch.equal(i_inf, torch.tensor([[0, 1], [0, 1]], dtype=torch.int32, device=device))
    assert torch.all(w_inf == 0)

    # Tied group scores: lowest group ids are kept.
    scores = torch.zeros(1, 8, device=device)
    _, ids_g = tinyops.moe_fused_gate(
        scores, 2, scoring_func="sigmoid", normalize=False,
        num_expert_group=4, topk_group=2,
    )
    assert torch.equal(ids_g, torch.tensor([[0, 1]], dtype=torch.int32, device=device))

    # Ties created by bias ranking still select lower expert id.
    scores = torch.zeros(1, 4, device=device)
    bias = torch.tensor([0.0, 1.0, 1.0, 0.0], device=device)
    w_b, i_b = tinyops.moe_fused_gate(scores, 2, bias=bias, scoring_func="sigmoid")
    assert torch.equal(i_b, torch.tensor([[1, 2]], dtype=torch.int32, device=device))
    assert torch.allclose(w_b, torch.tensor([[0.5, 0.5]], device=device))


@pytest.mark.parametrize("device", DEVICES)
def test_moe_fused_gate_empty_rows(device):
    scores = torch.empty(0, 8, device=device)
    weights, ids = tinyops.moe_fused_gate(scores, 3)
    assert weights.shape == (0, 3) and ids.shape == (0, 3)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
    assert weights.device == scores.device


@pytest.mark.parametrize("device", DEVICES)
def test_moe_fused_gate_validation(device):
    scores = torch.randn(3, 8, device=device)
    with pytest.raises(RuntimeError, match="unknown scoring_func"):
        tinyops.moe_fused_gate(scores, 2, scoring_func="relu")
    with pytest.raises(RuntimeError, match="topk must be in"):
        tinyops.moe_fused_gate(scores, 0)
    with pytest.raises(RuntimeError, match="topk must be in"):
        tinyops.moe_fused_gate(scores, 9)
    with pytest.raises(RuntimeError, match="divisible by num_expert_group"):
        tinyops.moe_fused_gate(scores, 2, num_expert_group=3, topk_group=1)
    with pytest.raises(RuntimeError, match="topk_group must be in"):
        tinyops.moe_fused_gate(scores, 2, num_expert_group=4, topk_group=5)
    with pytest.raises(RuntimeError, match="topk_group must be in"):
        tinyops.moe_fused_gate(scores, 2, num_expert_group=4, topk_group=0)
    with pytest.raises(RuntimeError, match="bias must have shape"):
        tinyops.moe_fused_gate(scores, 2, bias=torch.zeros(7, device=device))
    with pytest.raises(RuntimeError, match="bias must be contiguous"):
        b = torch.zeros(16, device=device)[::2]
        tinyops.moe_fused_gate(scores, 2, bias=b)
    with pytest.raises(RuntimeError, match="bias must be float32, float16 or bfloat16"):
        tinyops.moe_fused_gate(scores, 2, bias=torch.zeros(8, dtype=torch.int32, device=device))
    with pytest.raises(RuntimeError, match="scores must be contiguous"):
        tinyops.moe_fused_gate(scores.t().contiguous().t(), 2)
    with pytest.raises(RuntimeError, match="scores must be floating point"):
        tinyops.moe_fused_gate(torch.zeros(3, 8, dtype=torch.int32, device=device), 2)
    with pytest.raises(RuntimeError, match="scores must be float32, float16 or bfloat16"):
        tinyops.moe_fused_gate(torch.zeros(3, 8, dtype=torch.float64, device=device), 2)
    with pytest.raises(RuntimeError, match="at least 1 dim"):
        tinyops.moe_fused_gate(torch.tensor(1.0, device=device), 1)
    with pytest.raises(RuntimeError, match="routed_scaling_factor must be finite"):
        tinyops.moe_fused_gate(scores, 2, routed_scaling_factor=float("nan"))
    if CUDA_AVAILABLE and device == "cpu":
        with pytest.raises(RuntimeError, match="device"):
            tinyops.moe_fused_gate(scores, 2, bias=torch.zeros(8, device="cuda:0"))


def test_moe_fused_gate_torch_ops_namespace():
    torch.manual_seed(4)
    scores = torch.randn(4, 8)
    bias = torch.randn(8) * 0.1
    weights, ids = torch.ops.tinyops.moe_fused_gate(scores, 2, bias, "sigmoid", True, 1.0, 2, 1)
    ref_w, ref_ids = _ref_moe_fused_gate(
        scores, 2, bias=bias, scoring_func="sigmoid", num_expert_group=2, topk_group=1
    )
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_w, rtol=1e-4, atol=1e-5)


@requires_cuda
def test_moe_fused_gate_cuda_graph_capture_replay():
    device = torch.device("cuda:0")
    torch.manual_seed(5)
    static_scores = torch.randn(8, 16, device=device, dtype=torch.bfloat16)
    static_bias = torch.randn(16, device=device, dtype=torch.float32) * 0.2

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.moe_fused_gate(
                static_scores, 4, bias=static_bias, scoring_func="sigmoid",
                num_expert_group=4, topk_group=2,
            )
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids = tinyops.moe_fused_gate(
            static_scores, 4, bias=static_bias, scoring_func="sigmoid",
            num_expert_group=4, topk_group=2,
        )

    for seed in (6, 7):
        torch.manual_seed(seed)
        static_scores.copy_(torch.randn_like(static_scores))
        static_bias.copy_(torch.randn_like(static_bias) * 0.2)
        graph.replay()
        ref_w, ref_ids = _ref_moe_fused_gate(
            static_scores, 4, bias=static_bias, scoring_func="sigmoid",
            num_expert_group=4, topk_group=2,
        )
        assert torch.equal(ids, ref_ids)
        torch.testing.assert_close(weights, ref_w, **WEIGHT_TOLERANCES[torch.bfloat16])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_moe_fused_gate_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(8)
    scores = (torch.randn(6, 12, device=device) * 1.5).to(dtype)
    bias = (torch.randn(12, device=device) * 0.2).to(dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        weights, ids = tinyops.moe_fused_gate(
            scores, 3, bias=bias, scoring_func="sqrtsoftplus", stream=stream
        )
    stream.synchronize()
    ref_w, ref_ids = _ref_moe_fused_gate(scores, 3, bias=bias, scoring_func="sqrtsoftplus")
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_w, **WEIGHT_TOLERANCES[dtype])
