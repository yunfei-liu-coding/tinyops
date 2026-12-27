"""Tests for the MoE operator family (Qwen4-35B-A3B / Qwen2Moe):

topk_softmax, shared_expert_gate, moe_align_block_size, moe_permute,
grouped_gemm, moe_sum_reduce, moe_topk_sum and a composed MoE layer pipeline.
"""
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
# Matmul-like reductions accumulate K terms; allow a slightly wider fp32 band.
MATMUL_TOLERANCES = {
    torch.float32: dict(rtol=1e-4, atol=1e-4),
    torch.float16: dict(rtol=3e-3, atol=3e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


# --------------------------------------------------------------------------- #
# Reference implementations
# --------------------------------------------------------------------------- #
def _ref_topk_softmax(logits, k, normalize=True):
    # Stable descending sort breaks ties by the lower expert index, matching
    # tinyops.topk_softmax (torch.topk's tie order is unspecified).
    probs = torch.softmax(logits.float(), dim=-1)
    sorted_probs, sorted_ids = torch.sort(probs, dim=-1, descending=True, stable=True)
    weights = sorted_probs[..., :k]
    ids = sorted_ids[..., :k]
    if normalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights, ids.to(torch.int32)


def _ref_shared_expert_gate(x, weight, out):
    gate = torch.sigmoid(x.float() @ weight.float())
    return (out.float() * gate.unsqueeze(-1)).to(out.dtype)


def _ref_align_layout(topk_ids, num_experts, block_size):
    """Deterministic per-expert block layout expected from moe_align_block_size."""
    flat = topk_ids.reshape(-1).to(torch.int64).cpu()
    counts = torch.bincount(flat, minlength=num_experts)
    padded = ((counts + block_size - 1) // block_size) * block_size
    offsets = torch.zeros(num_experts + 1, dtype=torch.int64)
    offsets[1:] = torch.cumsum(padded, dim=0)
    num_post = int(padded.sum())
    expert_ids = []
    for e, cnt in enumerate(counts.tolist()):
        expert_ids.extend([e] * ((cnt + block_size - 1) // block_size))
    max_padded = flat.numel() + num_experts * (block_size - 1)
    max_blocks = (max_padded + block_size - 1) // block_size
    return flat, counts, offsets, num_post, expert_ids, max_blocks


def _check_align_output(topk_ids, num_experts, block_size, sorted_ids, expert_ids, num_post):
    flat, counts, offsets, ref_post, ref_expert_ids, max_blocks = _ref_align_layout(
        topk_ids, num_experts, block_size
    )
    device = topk_ids.device
    assert sorted_ids.dtype == torch.int32 and sorted_ids.device == device
    assert expert_ids.dtype == torch.int32 and expert_ids.device == device
    assert num_post.dtype == torch.int32 and num_post.device == device
    assert sorted_ids.shape == (max_blocks * block_size,)
    assert expert_ids.shape == (max_blocks,)
    assert num_post.shape == (1,)
    assert int(num_post.item()) == ref_post

    exp_ids = torch.full((max_blocks,), -1, dtype=torch.int32, device=device)
    if ref_expert_ids:
        exp_ids[: len(ref_expert_ids)] = torch.tensor(ref_expert_ids, dtype=torch.int32, device=device)
    assert torch.equal(expert_ids, exp_ids)

    sorted_cpu = sorted_ids.cpu()
    sentinel = flat.numel()
    for e in range(num_experts):
        start, end = int(offsets[e]), int(offsets[e + 1])
        count = int(counts[e])
        valid = sorted_cpu[start : start + count]
        expected = torch.nonzero(flat == e, as_tuple=False).squeeze(1)
        assert valid.numel() == expected.numel()
        assert torch.equal(torch.sort(valid).values, torch.sort(expected).values)
        if end > start + count:
            pad = sorted_cpu[start + count : end]
            assert torch.all(pad == sentinel)
    if sorted_cpu.numel() > ref_post:
        assert torch.all(sorted_cpu[ref_post:] == sentinel)
    assert ref_post == int(offsets[-1])


def _ref_moe_permute(x, sorted_ids, topk):
    num_tokens = x.shape[0]
    ids = sorted_ids.to(torch.int64)
    num_assignments = num_tokens * topk
    out = torch.zeros((ids.numel(),) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
    valid = (ids >= 0) & (ids < num_assignments)
    if valid.any():
        out[valid] = x[ids[valid] // topk]
    return out


def _ref_grouped_gemm(x, weight, expert_ids, block_m, bias=None, num_rows=None):
    M, K = x.shape
    E, N, _ = weight.shape
    y = torch.zeros((M, N), dtype=x.dtype, device=x.device)
    for b in range((M + block_m - 1) // block_m):
        e = int(expert_ids[b])
        r0 = b * block_m
        r1 = min(M, r0 + block_m)
        if e < 0 or e >= E:
            continue
        out = x[r0:r1].float() @ weight[e].float().T
        if bias is not None:
            out = out + bias[e].float()
        y[r0:r1] = out.to(x.dtype)
    if num_rows is not None:
        y[min(M, int(num_rows)) :] = 0
    return y


def _ref_moe_sum_reduce(x, topk_weights, sorted_ids, topk, num_tokens):
    H = x.shape[1]
    ids = sorted_ids.to(torch.int64)
    valid = (ids >= 0) & (ids < num_tokens * topk)
    out = torch.zeros((num_tokens, H), dtype=torch.float32, device=x.device)
    if valid.any():
        sel = ids[valid]
        tokens = sel // topk
        slots = sel % topk
        w = topk_weights[tokens, slots].unsqueeze(-1)
        out.index_add_(0, tokens, x[valid].float() * w)
    return out.to(x.dtype)


def _ref_moe_topk_sum(x, weights):
    return (x.float() * weights.float().unsqueeze(-1)).sum(dim=-2).to(x.dtype)


def _ref_moe_pipeline(hidden, router_w, w13, w2, k):
    """MoE layer mirroring tinyops' rounding boundaries (float32 reference)."""
    dtype = hidden.dtype
    T, _ = hidden.shape
    I = w13.shape[1] // 2
    logits = hidden.float() @ router_w.float().T
    weights, ids = _ref_topk_softmax(logits, k)
    out = torch.zeros(T, hidden.shape[1], dtype=torch.float32, device=hidden.device)
    for t in range(T):
        for j in range(k):
            e = int(ids[t, j])
            gu = (hidden[t].float() @ w13[e].float().T).to(dtype)
            gate, up = gu[:I].float(), gu[I:].float()
            act = (torch.nn.functional.silu(gate).to(dtype).float() * up).to(dtype)
            down = (act.float() @ w2[e].float().T).to(dtype)
            out[t] += weights[t, j] * down.float()
    return out.to(dtype)


# --------------------------------------------------------------------------- #
# topk_softmax
# --------------------------------------------------------------------------- #
TOPK_CASES = [
    (1, 4, 1),
    (3, 8, 2),
    (5, 16, 4),
    (7, 128, 8),
    (2, 256, 8),
    (4, 33, 3),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("rows,experts,k", TOPK_CASES)
def test_topk_softmax_matches_reference(device, dtype, rows, experts, k):
    torch.manual_seed(0)
    logits = (torch.randn(rows, experts, device=device) * 2.0).to(dtype)
    logits_before = logits.clone()

    weights, ids = tinyops.topk_softmax(logits, k)

    ref_w, ref_ids = _ref_topk_softmax(logits, k)
    assert weights.shape == (rows, k) and weights.dtype == torch.float32
    assert ids.shape == (rows, k) and ids.dtype == torch.int32
    assert weights.device == logits.device and ids.device == logits.device
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_w, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(rows, device=device))
    torch.testing.assert_close(logits, logits_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_topk_softmax_without_renormalize(device, dtype):
    torch.manual_seed(1)
    logits = (torch.randn(6, 32, device=device) * 2.0).to(dtype)
    weights, ids = tinyops.topk_softmax(logits, 4, normalize=False)
    ref_w, ref_ids = _ref_topk_softmax(logits, 4, normalize=False)
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_w, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_topk_softmax_leading_dims(device):
    torch.manual_seed(2)
    logits = torch.randn(2, 3, 16, device=device)
    weights, ids = tinyops.topk_softmax(logits, 4)
    ref_w, ref_ids = _ref_topk_softmax(logits, 4)
    assert weights.shape == (2, 3, 4) and ids.shape == (2, 3, 4)
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_w, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_topk_softmax_tie_breaks_to_lower_index(device):
    logits = torch.zeros(2, 8, device=device)
    weights, ids = tinyops.topk_softmax(logits, 4)
    expected = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int32, device=device)
    assert torch.equal(ids, expected)
    torch.testing.assert_close(weights, torch.full((2, 4), 0.25, device=device))


@pytest.mark.parametrize("device", DEVICES)
def test_topk_softmax_k_equals_experts(device):
    torch.manual_seed(3)
    logits = torch.randn(4, 8, device=device)
    weights, ids = tinyops.topk_softmax(logits, 8)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(4, device=device))
    assert sorted(ids[0].tolist()) == list(range(8))


@pytest.mark.parametrize("device", DEVICES)
def test_topk_softmax_zero_rows(device):
    logits = torch.empty((0, 8), device=device)
    weights, ids = tinyops.topk_softmax(logits, 2)
    assert weights.shape == (0, 2) and weights.dtype == torch.float32
    assert ids.shape == (0, 2) and ids.dtype == torch.int32
    assert weights.device == logits.device and ids.device == logits.device


def test_topk_softmax_rejects_bad_inputs():
    logits = torch.randn(4, 8)
    with pytest.raises(RuntimeError, match="at least 1 dimension"):
        tinyops.topk_softmax(torch.tensor(1.0), 1)
    with pytest.raises(RuntimeError, match="k must be >= 1"):
        tinyops.topk_softmax(logits, 0)
    with pytest.raises(RuntimeError, match="must be <= number of experts"):
        tinyops.topk_softmax(logits, 9)
    with pytest.raises(RuntimeError, match="logits must be contiguous"):
        tinyops.topk_softmax(torch.randn(8, 4).t(), 2)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.topk_softmax(torch.zeros(4, 8, dtype=torch.int32), 2)


def test_topk_softmax_torch_ops_namespace():
    torch.manual_seed(4)
    logits = torch.randn(4, 16)
    w, i = torch.ops.tinyops.topk_softmax(logits, 4, True)
    ref_w, ref_i = _ref_topk_softmax(logits, 4)
    assert torch.equal(i, ref_i)
    torch.testing.assert_close(w, ref_w, rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------- #
# shared_expert_gate
# --------------------------------------------------------------------------- #
GATE_SHAPES = [
    (1, 1),
    (4, 127),
    (3, 2560),
    (2, 3, 128),
    (5, 64),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", GATE_SHAPES, ids=str)
def test_shared_expert_gate_matches_reference(device, dtype, shape):
    torch.manual_seed(0)
    hidden = shape[-1]
    x = (torch.randn(shape, device=device) * 0.5).to(dtype)
    weight = (torch.randn(hidden, device=device) * 0.1).to(dtype)
    out = (torch.randn(shape, device=device) * 0.5).to(dtype)
    x_before, w_before, o_before = x.clone(), weight.clone(), out.clone()

    y = tinyops.shared_expert_gate(x, weight, out)

    assert y.shape == out.shape and y.dtype == dtype and y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, _ref_shared_expert_gate(x, weight, out), **TOLERANCES[dtype])
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)
    torch.testing.assert_close(weight, w_before, rtol=0, atol=0)
    torch.testing.assert_close(out, o_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_shared_expert_gate_zero_rows(device):
    x = torch.empty((0, 64), device=device)
    weight = torch.randn(64, device=device)
    out = torch.empty((0, 64), device=device)
    y = tinyops.shared_expert_gate(x, weight, out)
    assert y.shape == (0, 64) and y.dtype == x.dtype and y.device == x.device


def test_shared_expert_gate_rejects_bad_inputs():
    x = torch.randn(4, 8)
    w = torch.randn(8)
    out = torch.randn(4, 8)
    with pytest.raises(RuntimeError, match="must match x shape"):
        tinyops.shared_expert_gate(x, w, torch.randn(4, 9))
    with pytest.raises(RuntimeError, match="weight size"):
        tinyops.shared_expert_gate(x, torch.randn(7), out)
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.shared_expert_gate(x, w.half(), out)
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.shared_expert_gate(x, w, out.half())
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.shared_expert_gate(x.t(), torch.randn(4), out.t())
    with pytest.raises(RuntimeError, match="at least 1 dimension"):
        tinyops.shared_expert_gate(torch.tensor(1.0), torch.randn(1), torch.tensor(1.0))
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.shared_expert_gate(x.int(), w.int(), out.int())


# --------------------------------------------------------------------------- #
# moe_align_block_size
# --------------------------------------------------------------------------- #
ALIGN_CASES = [
    (3, 2, 3, 2),
    (17, 4, 8, 4),
    (5, 8, 1, 1),
    (33, 8, 128, 16),
    (7, 1, 1, 64),
    (0, 4, 8, 16),
    (1, 2, 4, 3),
]


def _make_topk_ids(rows, k, experts, dtype, device):
    torch.manual_seed(rows * 100 + k * 10 + experts)
    return torch.randint(0, experts, (rows, k), device=device, dtype=dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows,k,experts,block_size", ALIGN_CASES)
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64], ids=str)
def test_moe_align_block_size_layout(device, rows, k, experts, block_size, idx_dtype):
    topk_ids = _make_topk_ids(rows, k, experts, idx_dtype, device)
    topk_before = topk_ids.clone()
    sorted_ids, expert_ids, num_post = tinyops.moe_align_block_size(
        topk_ids, experts, block_size
    )
    _check_align_output(topk_ids, experts, block_size, sorted_ids, expert_ids, num_post)
    assert torch.equal(topk_ids, topk_before)


@pytest.mark.parametrize("device", DEVICES)
def test_moe_align_block_size_matches_permute_and_reduce(device):
    """Every assignment appears once and round-trips through moe_permute."""
    torch.manual_seed(5)
    rows, k, experts, block_size = 19, 4, 6, 8
    topk_ids = torch.randint(0, experts, (rows, k), device=device, dtype=torch.int32)
    sorted_ids, expert_ids, num_post = tinyops.moe_align_block_size(topk_ids, experts, block_size)
    x = torch.randn(rows, 16, device=device)
    permuted = tinyops.moe_permute(x, sorted_ids, k)
    sentinel = rows * k
    valid = sorted_ids < sentinel
    assert int(valid.sum().item()) == sentinel
    # Padding rows are zero.
    assert torch.all(permuted[~valid] == 0)
    # The valid rows are a permutation of the expanded tokens (each token k times).
    expected = x.repeat_interleave(k, dim=0)
    got = permuted[valid]
    order = torch.argsort(sorted_ids[valid])
    assert torch.equal(got[order], expected)


def test_moe_align_block_size_rejects_bad_inputs():
    ids = torch.tensor([[0, 1], [2, 0]], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="block_size must be >= 1"):
        tinyops.moe_align_block_size(ids, 3, 0)
    with pytest.raises(RuntimeError, match="num_experts must be >= 1"):
        tinyops.moe_align_block_size(ids, 0, 4)
    with pytest.raises(RuntimeError, match="int32 or int64"):
        tinyops.moe_align_block_size(ids.float(), 3, 4)
    with pytest.raises(RuntimeError, match="topk_ids must be contiguous"):
        tinyops.moe_align_block_size(torch.tensor([[0, 1], [2, 0]], dtype=torch.int32).t(), 3, 4)
    with pytest.raises(RuntimeError, match="out of range"):
        tinyops.moe_align_block_size(torch.tensor([[0, 3]], dtype=torch.int32), 3, 4)
    with pytest.raises(RuntimeError, match="out of range"):
        tinyops.moe_align_block_size(torch.tensor([[-1, 0]], dtype=torch.int64), 3, 4)


# --------------------------------------------------------------------------- #
# moe_permute
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("trailing", [(), (2,), (2, 3)], ids=str)
def test_moe_permute_matches_reference(device, dtype, trailing):
    torch.manual_seed(0)
    rows, topk, hidden = 6, 3, 8
    x = torch.randn(rows, hidden, *trailing, device=device, dtype=torch.float32).to(dtype)
    # Mix valid ids (0 .. rows*topk-1), the sentinel and a negative id.
    sorted_ids = torch.tensor([5, 0, 17, 3, 18, 8, -1, 11, 14, 19], dtype=torch.int32, device=device)
    x_before = x.clone()

    y = tinyops.moe_permute(x, sorted_ids, topk)

    ref = _ref_moe_permute(x, sorted_ids, topk)
    assert y.shape == ref.shape and y.dtype == dtype and y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64], ids=str)
def test_moe_permute_index_dtypes(device, idx_dtype):
    torch.manual_seed(1)
    x = torch.randn(5, 12, device=device)
    sorted_ids = torch.tensor([7, 2, 15, 0, 4], dtype=idx_dtype, device=device)
    y = tinyops.moe_permute(x, sorted_ids, 3)
    torch.testing.assert_close(y, _ref_moe_permute(x, sorted_ids, 3), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_moe_permute_any_dtype_bytes(device):
    x = torch.arange(24, dtype=torch.int16, device=device).reshape(4, 6)
    sorted_ids = torch.tensor([3, 0, 7], dtype=torch.int32, device=device)
    y = tinyops.moe_permute(x, sorted_ids, 2)
    torch.testing.assert_close(y, _ref_moe_permute(x, sorted_ids, 2), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_moe_permute_zero_rows(device):
    x = torch.empty((0, 8), device=device)
    sorted_ids = torch.tensor([0, 1], dtype=torch.int32, device=device)
    y = tinyops.moe_permute(x, sorted_ids, 2)
    assert y.shape == (2, 8) and torch.all(y == 0)


def test_moe_permute_rejects_bad_inputs():
    x = torch.randn(4, 8)
    ids = torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.moe_permute(x.t(), ids, 2)
    with pytest.raises(RuntimeError, match="sorted_token_ids must be 1-D"):
        tinyops.moe_permute(x, ids.reshape(2, 1), 2)
    with pytest.raises(RuntimeError, match="int32 or int64"):
        tinyops.moe_permute(x, ids.float(), 2)
    with pytest.raises(RuntimeError, match="topk must be >= 1"):
        tinyops.moe_permute(x, ids, 0)
    with pytest.raises(RuntimeError, match="at least 1 dimension"):
        tinyops.moe_permute(torch.tensor(1.0), ids, 2)


# --------------------------------------------------------------------------- #
# grouped_gemm
# --------------------------------------------------------------------------- #
GROUPED_CASES = [
    # (M, N, K, E, block_m, expert_ids)
    (48, 64, 32, 4, 16, [2, 0, 2]),
    (32, 64, 32, 2, 8, [1, 0, 1, 0]),
    (64, 65, 33, 3, 32, [0, 2]),
    (128, 40, 17, 4, 64, [3, 1]),
    (12, 17, 19, 3, 5, [2, 0, 1]),  # row fallback (block_m not tiled)
    (10, 9, 7, 2, 4, [1, 0, 1]),  # M not a multiple of block_m
    (16, 8, 8, 1, 16, [0]),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("M,N,K,E,block_m,ids", GROUPED_CASES)
def test_grouped_gemm_matches_reference(device, dtype, M, N, K, E, block_m, ids):
    torch.manual_seed(0)
    x = (torch.randn(M, K, device=device) * 0.5).to(dtype)
    weight = (torch.randn(E, N, K, device=device) * (1.0 / max(K, 1) ** 0.5)).to(dtype)
    expert_ids = torch.tensor(ids, dtype=torch.int32, device=device)
    x_before = x.clone()
    w_before = weight.clone()

    y = tinyops.grouped_gemm(x, weight, expert_ids, block_m)

    ref = _ref_grouped_gemm(x, weight, expert_ids, block_m)
    assert y.shape == (M, N) and y.dtype == dtype and y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, ref, **MATMUL_TOLERANCES[dtype])
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)
    torch.testing.assert_close(weight, w_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("block_m", [4, 8, 16, 32, 64])
def test_grouped_gemm_with_bias(device, dtype, block_m):
    torch.manual_seed(1)
    M, N, K, E = 3 * block_m, 24, 40, 3
    x = (torch.randn(M, K, device=device) * 0.5).to(dtype)
    weight = (torch.randn(E, N, K, device=device) * 0.2).to(dtype)
    bias = (torch.randn(E, N, device=device) * 0.5).to(dtype)
    expert_ids = torch.tensor([0, 2, 1], dtype=torch.int32, device=device)

    y = tinyops.grouped_gemm(x, weight, expert_ids, block_m, bias=bias)

    ref = _ref_grouped_gemm(x, weight, expert_ids, block_m, bias=bias)
    torch.testing.assert_close(y, ref, **MATMUL_TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("block_m", [5, 16])
def test_grouped_gemm_num_rows_skips_padding(device, dtype, block_m):
    torch.manual_seed(6)
    M, N, K, E = 4 * block_m, 12, 16, 3
    x = torch.randn(M, K, device=device).to(dtype)
    weight = (torch.randn(E, N, K, device=device) * 0.2).to(dtype)
    expert_ids = torch.tensor([0, 1, 2, 0], dtype=torch.int32, device=device)
    limit = 2 * block_m - 1  # the second active block is partially valid
    num_rows = torch.tensor([limit], dtype=torch.int32, device=device)

    y = tinyops.grouped_gemm(x, weight, expert_ids, block_m, num_rows=num_rows)

    ref = _ref_grouped_gemm(x, weight, expert_ids, block_m, num_rows=limit)
    assert torch.all(y[limit:] == 0)
    torch.testing.assert_close(y[:limit], ref[:limit], **MATMUL_TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
def test_grouped_gemm_num_rows_int64_and_over_bound(device):
    torch.manual_seed(7)
    x = torch.randn(16, 8, device=device)
    weight = torch.randn(2, 6, 8, device=device) * 0.2
    expert_ids = torch.tensor([0, 1], dtype=torch.int32, device=device)
    num_rows = torch.tensor([3], dtype=torch.int64, device=device)
    y = tinyops.grouped_gemm(x, weight, expert_ids, 8, num_rows=num_rows)
    ref = _ref_grouped_gemm(x, weight, expert_ids, 8, num_rows=3)
    torch.testing.assert_close(y, ref, **MATMUL_TOLERANCES[torch.float32])
    # A bound larger than M is clamped to M.
    y2 = tinyops.grouped_gemm(
        x, weight, expert_ids, 8, num_rows=torch.tensor([999], dtype=torch.int32, device=device)
    )
    torch.testing.assert_close(
        y2, _ref_grouped_gemm(x, weight, expert_ids, 8), **MATMUL_TOLERANCES[torch.float32]
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_grouped_gemm_skips_invalid_expert_blocks(device, dtype):
    torch.manual_seed(2)
    M, N, K, E, block_m = 48, 16, 32, 2, 16
    x = torch.randn(M, K, device=device).to(dtype)
    weight = (torch.randn(E, N, K, device=device) * 0.2).to(dtype)
    bias = (torch.randn(E, N, device=device) * 0.5).to(dtype)
    # -1 (unused block) and 5 (>= E) must be zero-filled without bias.
    expert_ids = torch.tensor([0, -1, 5], dtype=torch.int32, device=device)

    y = tinyops.grouped_gemm(x, weight, expert_ids, block_m, bias=bias)

    ref = _ref_grouped_gemm(x, weight, expert_ids, block_m, bias=bias)
    torch.testing.assert_close(y, ref, **MATMUL_TOLERANCES[dtype])
    assert torch.all(y[16:] == 0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("use_bias", [False, True], ids=str)
def test_grouped_gemm_zero_k(device, use_bias):
    torch.manual_seed(3)
    M, N, K, E, block_m = 32, 12, 0, 2, 16
    x = torch.empty(M, K, device=device)
    weight = torch.empty(E, N, K, device=device)
    bias = torch.randn(E, N, device=device) if use_bias else None
    expert_ids = torch.tensor([1, 0], dtype=torch.int32, device=device)

    y = tinyops.grouped_gemm(x, weight, expert_ids, block_m, bias=bias)

    ref = _ref_grouped_gemm(x, weight, expert_ids, block_m, bias=bias)
    torch.testing.assert_close(y, ref, **MATMUL_TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_grouped_gemm_int64_expert_ids_and_empty(device):
    torch.manual_seed(4)
    x = torch.randn(16, 8, device=device)
    weight = torch.randn(2, 6, 8, device=device) * 0.2
    expert_ids = torch.tensor([1, 0], dtype=torch.int64, device=device)
    y = tinyops.grouped_gemm(x, weight, expert_ids, 8)
    torch.testing.assert_close(y, _ref_grouped_gemm(x, weight, expert_ids, 8), **MATMUL_TOLERANCES[torch.float32])

    empty = tinyops.grouped_gemm(
        torch.empty(0, 8, device=device), weight, torch.empty(0, dtype=torch.int32, device=device), 8
    )
    assert empty.shape == (0, 6) and empty.dtype == torch.float32


def test_grouped_gemm_rejects_bad_inputs():
    x = torch.randn(32, 16)
    w = torch.randn(2, 8, 16)
    ids = torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="x must be 2-D"):
        tinyops.grouped_gemm(x.reshape(32, 16, 1), w, ids, 16)
    with pytest.raises(RuntimeError, match="weight must be 3-D"):
        tinyops.grouped_gemm(x, w[0], ids, 16)
    with pytest.raises(RuntimeError, match="does not match x K"):
        tinyops.grouped_gemm(x, torch.randn(2, 8, 15), ids, 16)
    with pytest.raises(RuntimeError, match="expert_ids length"):
        tinyops.grouped_gemm(x, w, ids[:1], 16)
    with pytest.raises(RuntimeError, match="expert_ids must be 1-D"):
        tinyops.grouped_gemm(x, w, ids.reshape(2, 1), 16)
    with pytest.raises(RuntimeError, match="int32 or int64"):
        tinyops.grouped_gemm(x, w, ids.float(), 16)
    with pytest.raises(RuntimeError, match="block_m must be >= 1"):
        tinyops.grouped_gemm(x, w, ids, 0)
    with pytest.raises(RuntimeError, match="bias shape"):
        tinyops.grouped_gemm(x, w, ids, 16, bias=torch.randn(2, 9))
    with pytest.raises(RuntimeError, match="num_rows must be int32 or int64"):
        tinyops.grouped_gemm(x, w, ids, 16, num_rows=torch.tensor([3.0]))
    with pytest.raises(RuntimeError, match="num_rows must hold exactly one value"):
        tinyops.grouped_gemm(x, w, ids, 16, num_rows=torch.tensor([3, 4], dtype=torch.int32))
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.grouped_gemm(x.half(), w, ids, 16)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.grouped_gemm(x.int(), w.int(), ids, 16)


# --------------------------------------------------------------------------- #
# moe_sum_reduce
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_moe_sum_reduce_matches_reference(device, dtype):
    torch.manual_seed(0)
    rows, k, experts, block_size, hidden = 13, 4, 5, 8, 32
    logits = torch.randn(rows, experts, device=device)
    weights, ids = tinyops.topk_softmax(logits, k)
    sorted_ids, _, _ = tinyops.moe_align_block_size(ids, experts, block_size)
    x = (torch.randn(sorted_ids.numel(), hidden, device=device) * 0.5).to(dtype)

    out = tinyops.moe_sum_reduce(x, weights, sorted_ids, k, rows)

    ref = _ref_moe_sum_reduce(x, weights, sorted_ids, k, rows)
    assert out.shape == (rows, hidden) and out.dtype == dtype and out.device == x.device
    assert out.is_contiguous()
    torch.testing.assert_close(out, ref, **MATMUL_TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
def test_moe_sum_reduce_manual_layout(device):
    """Hand-built padded layout with sentinels, negative ids and int64 ids."""
    torch.manual_seed(1)
    num_tokens, k, hidden = 3, 2, 5
    weights = torch.rand(num_tokens, k, device=device)
    x = torch.randn(7, hidden, device=device)
    # assignment ids: token0 has slots 0,1 -> ids 0,1; token1 -> 2,3; token2 -> 4,5.
    sorted_ids = torch.tensor([4, 0, 6, 1, -1, 3, 7], dtype=torch.int64, device=device)
    out = tinyops.moe_sum_reduce(x, weights, sorted_ids, k, num_tokens)
    ref = _ref_moe_sum_reduce(x, weights, sorted_ids, k, num_tokens)
    torch.testing.assert_close(out, ref, **MATMUL_TOLERANCES[torch.float32])
    # Layout: p=1 -> id 0 (token 0, slot 0); p=3 -> id 1 (token 0, slot 1);
    # p=5 -> id 3 (token 1, slot 1); p=0 -> id 4 (token 2, slot 0); the rest skip.
    torch.testing.assert_close(
        out[0], weights[0, 0] * x[1] + weights[0, 1] * x[3], **MATMUL_TOLERANCES[torch.float32]
    )
    torch.testing.assert_close(out[1], weights[1, 1] * x[5], **MATMUL_TOLERANCES[torch.float32])
    torch.testing.assert_close(out[2], weights[2, 0] * x[0], **MATMUL_TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_moe_sum_reduce_empty(device):
    weights = torch.empty(0, 4, device=device)
    x = torch.empty(0, 8, device=device)
    sorted_ids = torch.empty(0, dtype=torch.int32, device=device)
    out = tinyops.moe_sum_reduce(x, weights, sorted_ids, 4, 0)
    assert out.shape == (0, 8) and out.dtype == torch.float32


def test_moe_sum_reduce_rejects_bad_inputs():
    x = torch.randn(8, 16)
    weights = torch.rand(4, 2)
    ids = torch.zeros(8, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="topk_weights must be float32"):
        tinyops.moe_sum_reduce(x, weights.half(), ids, 2, 4)
    with pytest.raises(RuntimeError, match="topk_weights shape"):
        tinyops.moe_sum_reduce(x, torch.rand(4, 3), ids, 2, 4)
    with pytest.raises(RuntimeError, match="does not match x rows"):
        tinyops.moe_sum_reduce(x, weights, ids[:4], 2, 4)
    with pytest.raises(RuntimeError, match="x must be 2-D"):
        tinyops.moe_sum_reduce(x.reshape(2, 4, 16), weights, ids, 2, 4)
    with pytest.raises(RuntimeError, match="int32 or int64"):
        tinyops.moe_sum_reduce(x, weights, ids.float(), 2, 4)
    with pytest.raises(RuntimeError, match="topk must be >= 1"):
        tinyops.moe_sum_reduce(x, weights, ids, 0, 4)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.moe_sum_reduce(x.int(), weights, ids, 2, 4)


# --------------------------------------------------------------------------- #
# moe_topk_sum
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(5, 4, 16), (3, 8, 127), (2, 3, 8, 32)], ids=str)
def test_moe_topk_sum_matches_reference(device, dtype, shape):
    torch.manual_seed(0)
    x = (torch.randn(shape, device=device) * 0.5).to(dtype)
    weights = torch.rand(shape[:-1], device=device)
    x_before = x.clone()

    out = tinyops.moe_topk_sum(x, weights)

    ref = _ref_moe_topk_sum(x, weights)
    assert out.shape == shape[:-2] + (shape[-1],)
    assert out.dtype == dtype and out.device == x.device
    assert out.is_contiguous()
    torch.testing.assert_close(out, ref, **MATMUL_TOLERANCES[dtype])
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_moe_topk_sum_zero_topk_and_empty(device):
    x = torch.randn(3, 0, 8, device=device)
    w = torch.rand(3, 0, device=device)
    out = tinyops.moe_topk_sum(x, w)
    assert out.shape == (3, 8) and torch.all(out == 0)

    empty = tinyops.moe_topk_sum(
        torch.empty(0, 4, 8, device=device), torch.empty(0, 4, device=device)
    )
    assert empty.shape == (0, 8)


def test_moe_topk_sum_rejects_bad_inputs():
    x = torch.randn(4, 3, 8)
    w = torch.rand(4, 3)
    with pytest.raises(RuntimeError, match="at least 2 dimensions"):
        tinyops.moe_topk_sum(x[0, 0], w[0])
    with pytest.raises(RuntimeError, match="weights must be float32"):
        tinyops.moe_topk_sum(x, w.half())
    with pytest.raises(RuntimeError, match="must match x shape without the last dim"):
        tinyops.moe_topk_sum(x, torch.rand(4, 4))
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.moe_topk_sum(torch.randn(3, 4, 8).transpose(0, 1), w)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.moe_topk_sum(x.int(), w)


# --------------------------------------------------------------------------- #
# End-to-end MoE layer pipeline
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("block_m", [4, 16], ids=str)
def test_moe_pipeline_end_to_end(device, dtype, block_m):
    torch.manual_seed(0)
    num_tokens, hidden, inter, num_experts, k = 17, 32, 24, 8, 3
    hidden_states = (torch.randn(num_tokens, hidden, device=device) * 0.5).to(dtype)
    router_w = (torch.randn(num_experts, hidden, device=device) * 0.5).to(dtype)
    w13 = (torch.randn(num_experts, 2 * inter, hidden, device=device) * 0.2).to(dtype)
    w2 = (torch.randn(num_experts, hidden, inter, device=device) * 0.2).to(dtype)

    logits = tinyops.linear(hidden_states, router_w)
    weights, ids = tinyops.topk_softmax(logits, k)
    sorted_ids, expert_ids, num_post = tinyops.moe_align_block_size(ids, num_experts, block_m)
    assert 0 < int(num_post.item()) <= sorted_ids.numel()
    assert sorted_ids.numel() == expert_ids.numel() * block_m
    xp = tinyops.moe_permute(hidden_states, sorted_ids, k)
    gate_up = tinyops.grouped_gemm(xp, w13, expert_ids, block_m, num_rows=num_post)
    gate = gate_up[:, :inter].contiguous()
    up = gate_up[:, inter:].contiguous()
    act = tinyops.silu_and_mul(gate, up)
    down = tinyops.grouped_gemm(act, w2, expert_ids, block_m, num_rows=num_post)
    out = tinyops.moe_sum_reduce(down, weights, sorted_ids, k, num_tokens)

    ref = _ref_moe_pipeline(hidden_states, router_w, w13, w2, k)
    assert out.shape == hidden_states.shape and out.dtype == dtype
    torch.testing.assert_close(out, ref, **MATMUL_TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_moe_layer_with_shared_expert(device, dtype):
    torch.manual_seed(1)
    num_tokens, hidden, inter, num_experts, k = 9, 64, 16, 4, 2
    hidden_states = (torch.randn(num_tokens, hidden, device=device) * 0.5).to(dtype)
    router_w = (torch.randn(num_experts, hidden, device=device) * 0.5).to(dtype)
    w13 = (torch.randn(num_experts, 2 * inter, hidden, device=device) * 0.2).to(dtype)
    w2 = (torch.randn(num_experts, hidden, inter, device=device) * 0.2).to(dtype)
    shared_w13 = (torch.randn(2 * inter, hidden, device=device) * 0.2).to(dtype)
    shared_w2 = (torch.randn(hidden, inter, device=device) * 0.2).to(dtype)
    shared_gate_w = (torch.randn(hidden, device=device) * 0.2).to(dtype)

    logits = tinyops.linear(hidden_states, router_w)
    weights, ids = tinyops.topk_softmax(logits, k)
    sorted_ids, expert_ids, num_post = tinyops.moe_align_block_size(ids, num_experts, 8)
    xp = tinyops.moe_permute(hidden_states, sorted_ids, k)
    gate_up = tinyops.grouped_gemm(xp, w13, expert_ids, 8, num_rows=num_post)
    act = tinyops.silu_and_mul(gate_up[:, :inter].contiguous(), gate_up[:, inter:].contiguous())
    down = tinyops.grouped_gemm(act, w2, expert_ids, 8, num_rows=num_post)
    routed = tinyops.moe_sum_reduce(down, weights, sorted_ids, k, num_tokens)

    shared_gu = tinyops.linear(hidden_states, shared_w13)
    shared_act = tinyops.silu_and_mul(
        shared_gu[:, :inter].contiguous(), shared_gu[:, inter:].contiguous()
    )
    shared_out = tinyops.linear(shared_act, shared_w2)
    total = routed + tinyops.shared_expert_gate(hidden_states, shared_gate_w, shared_out)

    ref = _ref_moe_pipeline(hidden_states, router_w, w13, w2, k)
    ref_gu = (hidden_states.float() @ shared_w13.float().T).to(dtype)
    ref_gate = ref_gu[:, :inter].float()
    ref_act = (torch.nn.functional.silu(ref_gate).to(dtype).float() * ref_gu[:, inter:].float()).to(dtype)
    ref_shared = (ref_act.float() @ shared_w2.float().T).to(dtype)
    ref_gate_val = torch.sigmoid(hidden_states.float() @ shared_gate_w.float())
    ref = ref + (ref_shared.float() * ref_gate_val.unsqueeze(-1)).to(dtype)
    torch.testing.assert_close(total, ref, **MATMUL_TOLERANCES[dtype])


# --------------------------------------------------------------------------- #
# CUDA Graph capture / replay and non-default stream
# --------------------------------------------------------------------------- #
@requires_cuda
def test_moe_ops_cuda_graph_capture_replay():
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    num_tokens, hidden, inter, num_experts, k, block_m = 16, 32, 16, 4, 2, 8
    static_logits = torch.randn(num_tokens, num_experts, device=device, dtype=torch.bfloat16)
    static_x = torch.randn(num_tokens, hidden, device=device, dtype=torch.bfloat16)
    static_w13 = torch.randn(num_experts, 2 * inter, hidden, device=device, dtype=torch.bfloat16) * 0.2
    static_w2 = torch.randn(num_experts, hidden, inter, device=device, dtype=torch.bfloat16) * 0.2
    static_gate_w = torch.randn(hidden, device=device, dtype=torch.bfloat16) * 0.2
    static_out = torch.randn(num_tokens, hidden, device=device, dtype=torch.bfloat16)

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.topk_softmax(static_logits, k)
            _ = tinyops.shared_expert_gate(static_x, static_gate_w, static_out)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids = tinyops.topk_softmax(static_logits, k)
        sorted_ids, expert_ids, num_post = tinyops.moe_align_block_size(ids, num_experts, block_m)
        xp = tinyops.moe_permute(static_x, sorted_ids, k)
        gate_up = tinyops.grouped_gemm(xp, static_w13, expert_ids, block_m, num_rows=num_post)
        act = tinyops.silu_and_mul(gate_up[:, :inter].contiguous(), gate_up[:, inter:].contiguous())
        down = tinyops.grouped_gemm(act, static_w2, expert_ids, block_m, num_rows=num_post)
        routed = tinyops.moe_sum_reduce(down, weights, sorted_ids, k, num_tokens)
        gated = tinyops.shared_expert_gate(static_x, static_gate_w, static_out)
        topk_sum = tinyops.moe_topk_sum(
            torch.stack([routed, gated], dim=1), torch.full((num_tokens, 2), 0.5, device=device)
        )

    for seed in (1, 2):
        torch.manual_seed(seed)
        static_logits.copy_(torch.randn_like(static_logits))
        static_x.copy_(torch.randn_like(static_x))
        static_out.copy_(torch.randn_like(static_out))
        graph.replay()
        ref_weights, ref_ids = _ref_topk_softmax(static_logits, k)
        assert torch.equal(ids, ref_ids)
        torch.testing.assert_close(weights, ref_weights, rtol=1e-4, atol=1e-5)
        ref_gate = _ref_shared_expert_gate(static_x, static_gate_w, static_out)
        ref_routed = torch.zeros(num_tokens, hidden, device=device, dtype=torch.bfloat16)
        for t in range(num_tokens):
            for j in range(k):
                e = int(ref_ids[t, j])
                gu = (static_x[t].float() @ static_w13[e].float().T).to(torch.bfloat16)
                a = (torch.nn.functional.silu(gu[:inter].float()).to(torch.bfloat16).float()
                     * gu[inter:].float()).to(torch.bfloat16)
                d = (a.float() @ static_w2[e].float().T).to(torch.bfloat16)
                ref_routed[t] += ref_weights[t, j] * d.float()
        ref_routed = ref_routed.to(torch.bfloat16)
        torch.testing.assert_close(routed, ref_routed, **MATMUL_TOLERANCES[torch.bfloat16])
        torch.testing.assert_close(gated, ref_gate, **TOLERANCES[torch.bfloat16])
        torch.testing.assert_close(
            topk_sum, 0.5 * routed + 0.5 * gated, **TOLERANCES[torch.bfloat16]
        )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_moe_ops_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(2)
    x = torch.randn(12, 16, device=device, dtype=dtype)
    weight = torch.randn(2, 8, 16, device=device, dtype=dtype) * 0.2
    ids = torch.tensor([0, 1, 1], dtype=torch.int32, device=device)
    logits = torch.randn(12, 2, device=device, dtype=dtype)
    gate_w = torch.randn(16, device=device, dtype=dtype) * 0.2
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.grouped_gemm(x, weight, ids, 4, stream=stream)
        w, topk_ids = tinyops.topk_softmax(logits, 1, stream=stream)
        g = tinyops.shared_expert_gate(x, gate_w, x, stream=stream)
    stream.synchronize()

    torch.testing.assert_close(
        y, _ref_grouped_gemm(x, weight, ids, 4), **MATMUL_TOLERANCES[dtype]
    )
    ref_w, ref_ids = _ref_topk_softmax(logits, 1)
    assert torch.equal(topk_ids, ref_ids)
    torch.testing.assert_close(w, ref_w, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(g, _ref_shared_expert_gate(x, gate_w, x), **TOLERANCES[dtype])
