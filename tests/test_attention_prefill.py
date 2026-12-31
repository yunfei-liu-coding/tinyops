"""Tests for tinyops.attention_prefill."""
from __future__ import annotations

import math

import pytest
import torch

import tinyops

DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOL = {
    torch.float32: dict(rtol=2e-4, atol=2e-4),
    torch.float16: dict(rtol=4e-3, atol=4e-3),
    torch.bfloat16: dict(rtol=4e-2, atol=2e-2),
}


def _ref_padded(q, k, v, is_causal, sm_scale=None, sink=None):
    """fp32 reference with bottom-right aligned causal mask (q/k lengths may differ)."""
    Hq, Hk = q.shape[1], k.shape[1]
    Sq, Sk = q.shape[2], k.shape[2]
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    group = Hq // Hk
    qf = q.float()
    kf = k.float().repeat_interleave(group, dim=1)
    vf = v.float().repeat_interleave(group, dim=1)
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * sm_scale
    if is_causal:
        i = torch.arange(Sq)[:, None]
        j = torch.arange(Sk)[None, :]
        scores = scores.masked_fill(j > i + (Sk - Sq), float("-inf"))
    if sink is not None:
        B = q.shape[0]
        sink_col = sink.float().view(1, Hq, 1, 1).expand(B, Hq, Sq, 1)
        scores = torch.cat([scores, sink_col], dim=-1)
        p = torch.softmax(scores, dim=-1)[..., :-1]
    else:
        p = torch.softmax(scores, dim=-1)
    return p.matmul(vf).to(q.dtype)


def _ref_ragged(q, k, v, is_causal, cu_q, cu_k=None, sm_scale=None, sink=None):
    ref = torch.empty_like(q)
    offq = cu_q.tolist()
    offk = cu_k.tolist() if cu_k is not None else offq
    for b in range(len(offq) - 1):
        qs, qe = offq[b], offq[b + 1]
        ks, ke = offk[b], offk[b + 1]
        if qe == qs:
            continue
        qb = q[qs:qe].transpose(0, 1).unsqueeze(0)
        kb = k[ks:ke].transpose(0, 1).unsqueeze(0)
        vb = v[ks:ke].transpose(0, 1).unsqueeze(0)
        ref[qs:qe] = _ref_padded(qb, kb, vb, is_causal, sm_scale, sink)[0].transpose(0, 1).to(
            q.dtype
        )
    return ref


def _devices():
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("head_dim", [32, 64, 72, 128, 256])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize(
    "B,Hq,Hk,S",
    [
        (1, 1, 1, 1),
        (1, 2, 1, 17),
        (2, 4, 2, 32),
        (2, 4, 2, 33),
        (1, 8, 2, 96),
    ],
)
def test_padded_matches_reference(device, dtype, head_dim, is_causal, B, Hq, Hk, S):
    torch.manual_seed(0)
    q = torch.randn(B, Hq, S, head_dim, device=device, dtype=torch.float32).to(dtype)
    k = torch.randn(B, Hk, S, head_dim, device=device, dtype=torch.float32).to(dtype)
    v = torch.randn(B, Hk, S, head_dim, device=device, dtype=torch.float32).to(dtype)
    out = tinyops.attention_prefill(q, k, v, is_causal=is_causal)
    ref = _ref_padded(q.cpu(), k.cpu(), v.cpu(), is_causal)
    assert out.shape == q.shape and out.dtype == dtype and out.device == q.device
    torch.testing.assert_close(out.cpu(), ref, **TOL[dtype])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_causal", [False, True])
def test_sm_scale_override(device, dtype, is_causal):
    torch.manual_seed(1)
    q = torch.randn(1, 4, 48, 64, device=device, dtype=torch.float32).to(dtype)
    k = torch.randn(1, 2, 48, 64, device=device, dtype=torch.float32).to(dtype)
    v = torch.randn(1, 2, 48, 64, device=device, dtype=torch.float32).to(dtype)
    scale = 0.5 / math.sqrt(64)
    out = tinyops.attention_prefill(q, k, v, is_causal=is_causal, sm_scale=scale)
    ref = _ref_padded(q.cpu(), k.cpu(), v.cpu(), is_causal, sm_scale=scale)
    torch.testing.assert_close(out.cpu(), ref, **TOL[dtype])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("head_dim", [32, 64, 72, 128, 256])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_ragged_matches_reference(device, dtype, head_dim, is_causal, idx_dtype):
    torch.manual_seed(2)
    lengths = [5, 0, 33, 64]
    cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=idx_dtype)
    T = int(cu[-1])
    q = torch.randn(T, 4, head_dim, device=device, dtype=torch.float32).to(dtype)
    k = torch.randn(T, 2, head_dim, device=device, dtype=torch.float32).to(dtype)
    v = torch.randn(T, 2, head_dim, device=device, dtype=torch.float32).to(dtype)
    cu_dev = cu.to(device)
    out = tinyops.attention_prefill(q, k, v, is_causal=is_causal, cu_seqlens_q=cu_dev)
    ref = _ref_ragged(q.cpu(), k.cpu(), v.cpu(), is_causal, cu)
    torch.testing.assert_close(out.cpu(), ref, **TOL[dtype])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("is_causal", [False, True])
def test_ragged_distinct_kv_lengths(device, dtype, is_causal):
    torch.manual_seed(3)
    cu_q = torch.tensor([0, 7, 20], dtype=torch.int32)
    cu_k = torch.tensor([0, 12, 30], dtype=torch.int32)
    q = torch.randn(20, 2, 64, device=device, dtype=torch.float32).to(dtype)
    k = torch.randn(30, 2, 64, device=device, dtype=torch.float32).to(dtype)
    v = torch.randn(30, 2, 64, device=device, dtype=torch.float32).to(dtype)
    out = tinyops.attention_prefill(
        q, k, v, is_causal=is_causal, cu_seqlens_q=cu_q.to(device), cu_seqlens_k=cu_k.to(device)
    )
    ref = _ref_ragged(q.cpu(), k.cpu(), v.cpu(), is_causal, cu_q, cu_k)
    torch.testing.assert_close(out.cpu(), ref, **TOL[dtype])


@pytest.mark.parametrize("device", _devices())
def test_padded_kv_length_differs(device):
    torch.manual_seed(4)
    q = torch.randn(1, 4, 20, 64, device=device)
    k = torch.randn(1, 2, 48, 64, device=device)
    v = torch.randn(1, 2, 48, 64, device=device)
    for is_causal in (False, True):
        out = tinyops.attention_prefill(q, k, v, is_causal=is_causal)
        ref = _ref_padded(q.cpu(), k.cpu(), v.cpu(), is_causal)
        torch.testing.assert_close(out.cpu(), ref, **TOL[torch.float32])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", DTYPES)
def test_vision_head_dim_72_block_diagonal(device, dtype):
    """Qwen3-VL vision tower: per-frame block-diagonal non-causal attention, D=72."""
    torch.manual_seed(8)
    lengths = [8, 16, 4]
    cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int32)
    T = int(cu[-1])
    q = torch.randn(T, 16, 72, device=device, dtype=torch.float32).to(dtype)
    k = torch.randn(T, 16, 72, device=device, dtype=torch.float32).to(dtype)
    v = torch.randn(T, 16, 72, device=device, dtype=torch.float32).to(dtype)
    out = tinyops.attention_prefill(q, k, v, is_causal=False, cu_seqlens_q=cu.to(device))
    ref = _ref_ragged(q.cpu(), k.cpu(), v.cpu(), False, cu)
    assert out.shape == q.shape and out.dtype == dtype and out.device == q.device
    torch.testing.assert_close(out.cpu(), ref, **TOL[dtype])


@pytest.mark.parametrize("device", _devices())
def test_torch_ops_namespace(device):
    torch.manual_seed(5)
    q = torch.randn(1, 2, 16, 32, device=device)
    k = torch.randn(1, 1, 16, 32, device=device)
    v = torch.randn(1, 1, 16, 32, device=device)
    out = torch.ops.tinyops.attention_prefill(q, k, v, True, 1.0 / math.sqrt(32), None, None)
    ref = _ref_padded(q.cpu(), k.cpu(), v.cpu(), True)
    torch.testing.assert_close(out.cpu(), ref, **TOL[torch.float32])


def test_validation_errors():
    q = torch.randn(1, 2, 8, 32)
    k = torch.randn(1, 1, 8, 32)
    v = torch.randn(1, 1, 8, 32)
    with pytest.raises(RuntimeError):
        tinyops.attention_prefill(q, k, v.half())
    with pytest.raises(RuntimeError):
        tinyops.attention_prefill(q, k, v, sm_scale=0.0)
    with pytest.raises(RuntimeError):
        tinyops.attention_prefill(
            torch.randn(1, 3, 8, 32), torch.randn(1, 2, 8, 32), torch.randn(1, 2, 8, 32)
        )  # Hq not a multiple of Hk
    with pytest.raises(RuntimeError):
        tinyops.attention_prefill(torch.randn(1, 2, 8, 48), torch.randn(1, 1, 8, 48),
                                  torch.randn(1, 1, 8, 48))  # unsupported head_dim
    with pytest.raises(RuntimeError):
        tinyops.attention_prefill(q.transpose(1, 2), k, v)  # non-contiguous
    with pytest.raises(RuntimeError):
        tinyops.attention_prefill(
            torch.randn(4, 2, 32), torch.randn(4, 1, 32), torch.randn(4, 1, 32)
        )  # ragged without cu_seqlens
    with pytest.raises(RuntimeError):
        tinyops.attention_prefill(q, k, v, cu_seqlens_q=torch.tensor([0, 8], dtype=torch.int32))
    with pytest.raises(RuntimeError):
        tinyops.attention_prefill(
            torch.randn(8, 2, 32),
            torch.randn(8, 1, 32),
            torch.randn(8, 1, 32),
            cu_seqlens_q=torch.tensor([0, 4, 8], dtype=torch.float32),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_graph():
    torch.manual_seed(6)
    q = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.float16)
    ref = tinyops.attention_prefill(q, k, v, is_causal=True)
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        out = tinyops.attention_prefill(q, k, v, is_causal=True)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, **TOL[torch.float16])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_non_default_stream():
    torch.manual_seed(7)
    q = torch.randn(1, 4, 64, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 2, 64, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 2, 64, 128, device="cuda", dtype=torch.bfloat16)
    ref = tinyops.attention_prefill(q, k, v, is_causal=True)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        out = tinyops.attention_prefill(q, k, v, is_causal=True)
    s.synchronize()
    torch.testing.assert_close(out, ref, **TOL[torch.bfloat16])


# --------------------------------------------------------------------------- #
# attention sink
# --------------------------------------------------------------------------- #
def _make_sink(hq, device, seed=9):
    torch.manual_seed(seed)
    return torch.randn(hq, device=device, dtype=torch.float32)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
def test_padded_sink(device, dtype, head_dim, is_causal):
    torch.manual_seed(10)
    B, Hq, Hk, S = 2, 4, 2, 33
    q = torch.randn(B, Hq, S, head_dim, device=device, dtype=torch.float32).to(dtype)
    k = torch.randn(B, Hk, S, head_dim, device=device, dtype=torch.float32).to(dtype)
    v = torch.randn(B, Hk, S, head_dim, device=device, dtype=torch.float32).to(dtype)
    sink = _make_sink(Hq, device)
    out = tinyops.attention_prefill(q, k, v, is_causal=is_causal, sink=sink)
    ref = _ref_padded(q.cpu(), k.cpu(), v.cpu(), is_causal, sink=sink.cpu())
    assert out.shape == q.shape and out.dtype == dtype
    torch.testing.assert_close(out.cpu(), ref, **TOL[dtype])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("is_causal", [False, True])
def test_ragged_sink(device, dtype, is_causal):
    torch.manual_seed(11)
    lengths = [5, 0, 33, 17]
    cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int32)
    T = int(cu[-1])
    q = torch.randn(T, 4, 64, device=device, dtype=torch.float32).to(dtype)
    k = torch.randn(T, 2, 64, device=device, dtype=torch.float32).to(dtype)
    v = torch.randn(T, 2, 64, device=device, dtype=torch.float32).to(dtype)
    sink = _make_sink(4, device, seed=12)
    out = tinyops.attention_prefill(
        q, k, v, is_causal=is_causal, cu_seqlens_q=cu.to(device), sink=sink
    )
    ref = _ref_ragged(q.cpu(), k.cpu(), v.cpu(), is_causal, cu, sink=sink.cpu())
    torch.testing.assert_close(out.cpu(), ref, **TOL[dtype])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", DTYPES)
def test_padded_sink_extremes(device, dtype):
    torch.manual_seed(13)
    B, Hq, Hk, S, D = 1, 4, 2, 24, 64
    q = torch.randn(B, Hq, S, D, device=device, dtype=torch.float32).to(dtype)
    k = torch.randn(B, Hk, S, D, device=device, dtype=torch.float32).to(dtype)
    v = torch.randn(B, Hk, S, D, device=device, dtype=torch.float32).to(dtype)
    sink_neg = torch.full((Hq,), -math.inf, device=device, dtype=torch.float32)
    out_neg = tinyops.attention_prefill(q, k, v, is_causal=True, sink=sink_neg)
    out_none = tinyops.attention_prefill(q, k, v, is_causal=True)
    torch.testing.assert_close(out_neg, out_none, **TOL[dtype])
    sink_big = torch.full((Hq,), 1e4, device=device, dtype=torch.float32)
    out_big = tinyops.attention_prefill(q, k, v, is_causal=True, sink=sink_big)
    assert torch.isfinite(out_big).all()
    torch.testing.assert_close(out_big, torch.zeros_like(out_big), **TOL[dtype])
    sink = torch.tensor([3.0, -2.0, 0.0, 8.0], device=device, dtype=torch.float32)
    out = tinyops.attention_prefill(q, k, v, is_causal=True, sink=sink)
    ref = _ref_padded(q.cpu(), k.cpu(), v.cpu(), True, sink=sink.cpu())
    torch.testing.assert_close(out.cpu(), ref, **TOL[dtype])


def test_sink_validation():
    q = torch.randn(1, 4, 8, 32)
    k = torch.randn(1, 2, 8, 32)
    v = torch.randn(1, 2, 8, 32)
    with pytest.raises(RuntimeError, match="sink must be 1-D"):
        tinyops.attention_prefill(q, k, v, sink=torch.zeros(2, 2))
    with pytest.raises(RuntimeError, match="sink must be 1-D"):
        tinyops.attention_prefill(q, k, v, sink=torch.zeros(3))
    with pytest.raises(RuntimeError, match="sink must be float32"):
        tinyops.attention_prefill(q, k, v, sink=torch.zeros(4, dtype=torch.float16))
    with pytest.raises(RuntimeError, match="sink must be contiguous"):
        tinyops.attention_prefill(q, k, v, sink=torch.zeros(8)[::2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sink_device_mismatch():
    q = torch.randn(1, 4, 8, 32)
    k = torch.randn(1, 2, 8, 32)
    v = torch.randn(1, 2, 8, 32)
    with pytest.raises(RuntimeError, match="sink must be on the same device"):
        tinyops.attention_prefill(
            q.cuda(), k.cuda(), v.cuda(), sink=torch.zeros(4)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", DTYPES)
def test_sink_cuda_graph(dtype):
    torch.manual_seed(14)
    q = torch.randn(1, 4, 64, 128, device="cuda", dtype=torch.float32).to(dtype)
    k = torch.randn(1, 2, 64, 128, device="cuda", dtype=torch.float32).to(dtype)
    v = torch.randn(1, 2, 64, 128, device="cuda", dtype=torch.float32).to(dtype)
    sink = _make_sink(4, "cuda", seed=15)
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        out = tinyops.attention_prefill(q, k, v, is_causal=True, sink=sink)
    q.copy_(torch.randn_like(q))
    k.copy_(torch.randn_like(k))
    v.copy_(torch.randn_like(v))
    sink.copy_(torch.randn_like(sink))
    g.replay()
    torch.cuda.synchronize()
    ref2 = tinyops.attention_prefill(q, k, v, is_causal=True, sink=sink)
    torch.testing.assert_close(out, ref2, **TOL[dtype])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("head_dim", [32, 64, 128, 256])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_paged_prefix_matches_gathered_reference(device, dtype, head_dim, idx_dtype):
    torch.manual_seed(4)
    block_size = 4
    # (prefix_len, suffix_len) per sequence: zero prefix, block-aligned and partial-block.
    specs = [(8, 5), (0, 3), (6, 4), (12, 1)]
    B = len(specs)
    Hq, Hk = 4, 2
    max_blocks = 8
    suffix_lens = torch.tensor([s for _, s in specs])
    cu_q = torch.tensor([0] + suffix_lens.cumsum(0).tolist(), dtype=torch.int32)
    Tq = int(cu_q[-1])
    q = torch.randn(Tq, Hq, head_dim, device=device, dtype=torch.float32).to(dtype)
    k_suf = torch.randn(Tq, Hk, head_dim, device=device, dtype=torch.float32).to(dtype)
    v_suf = torch.randn(Tq, Hk, head_dim, device=device, dtype=torch.float32).to(dtype)
    num_blocks = 16
    k_cache = torch.randn(
        num_blocks, Hk, block_size, head_dim, device=device, dtype=torch.float32
    ).to(dtype)
    v_cache = torch.randn(
        num_blocks, Hk, block_size, head_dim, device=device, dtype=torch.float32
    ).to(dtype)
    perm = torch.randperm(num_blocks)
    block_tables = torch.full((B, max_blocks), -1, dtype=torch.int32)
    prefix_lens = []
    next_block = 0
    for b, (plen, _) in enumerate(specs):
        prefix_lens.append(plen)
        for bi in range((plen + block_size - 1) // block_size):
            block_tables[b, bi] = int(perm[next_block])
            next_block += 1
    out = tinyops.attention_prefill(
        q,
        k_suf,
        v_suf,
        is_causal=True,
        cu_seqlens_q=cu_q.to(device),
        k_cache=k_cache,
        v_cache=v_cache,
        block_tables=block_tables.to(device=device, dtype=idx_dtype),
        prefix_lens=torch.tensor(prefix_lens, dtype=idx_dtype, device=device),
    )
    # Reference: gather the cached prefix KV into contiguous ragged tensors.
    k_parts, v_parts, cu_k = [], [], [0]
    offq = cu_q.tolist()
    for b, (plen, _) in enumerate(specs):
        if plen > 0:
            positions = torch.arange(plen)
            block_ids = block_tables[b, positions // block_size].to(torch.int64).to(device)
            offsets = (positions % block_size).to(device)
            k_parts.append(k_cache[block_ids, :, offsets, :])
            v_parts.append(v_cache[block_ids, :, offsets, :])
        k_parts.append(k_suf[offq[b] : offq[b + 1]])
        v_parts.append(v_suf[offq[b] : offq[b + 1]])
        cu_k.append(cu_k[-1] + plen + offq[b + 1] - offq[b])
    ref = tinyops.attention_prefill(
        q,
        torch.cat(k_parts, dim=0),
        torch.cat(v_parts, dim=0),
        is_causal=True,
        cu_seqlens_q=cu_q.to(device),
        cu_seqlens_k=torch.tensor(cu_k, dtype=torch.int32, device=device),
    )
    assert out.shape == q.shape and out.dtype == dtype
    torch.testing.assert_close(out.cpu(), ref.cpu(), **TOL[dtype])


def _check_paged_prefix_split(device, dtype, head_dim, kv_splits, specs):
    torch.manual_seed(11)
    block_size = 4
    B = len(specs)
    Hq, Hk = 4, 2
    max_blocks = 70
    suffix_lens = torch.tensor([s for _, s in specs])
    cu_q = torch.tensor([0] + suffix_lens.cumsum(0).tolist(), dtype=torch.int32)
    Tq = int(cu_q[-1])
    q = torch.randn(Tq, Hq, head_dim, device=device, dtype=torch.float32).to(dtype)
    k_suf = torch.randn(Tq, Hk, head_dim, device=device, dtype=torch.float32).to(dtype)
    v_suf = torch.randn(Tq, Hk, head_dim, device=device, dtype=torch.float32).to(dtype)
    num_blocks = 160
    k_cache = torch.randn(
        num_blocks, Hk, block_size, head_dim, device=device, dtype=torch.float32
    ).to(dtype)
    v_cache = torch.randn(
        num_blocks, Hk, block_size, head_dim, device=device, dtype=torch.float32
    ).to(dtype)
    sink = torch.randn(Hq, device=device, dtype=torch.float32)
    perm = torch.randperm(num_blocks)
    block_tables = torch.full((B, max_blocks), -1, dtype=torch.int32)
    prefix_lens = []
    next_block = 0
    for b, (plen, _) in enumerate(specs):
        prefix_lens.append(plen)
        for bi in range((plen + block_size - 1) // block_size):
            block_tables[b, bi] = int(perm[next_block])
            next_block += 1
    out = tinyops.attention_prefill(
        q,
        k_suf,
        v_suf,
        is_causal=True,
        cu_seqlens_q=cu_q.to(device),
        sink=sink,
        k_cache=k_cache,
        v_cache=v_cache,
        block_tables=block_tables.to(device=device, dtype=torch.int32),
        prefix_lens=torch.tensor(prefix_lens, dtype=torch.int32, device=device),
        kv_splits=kv_splits,
    )
    k_parts, v_parts, cu_k = [], [], [0]
    offq = cu_q.tolist()
    for b, (plen, _) in enumerate(specs):
        if plen > 0:
            positions = torch.arange(plen)
            block_ids = block_tables[b, positions // block_size].to(torch.int64).to(device)
            offsets = (positions % block_size).to(device)
            k_parts.append(k_cache[block_ids, :, offsets, :])
            v_parts.append(v_cache[block_ids, :, offsets, :])
        k_parts.append(k_suf[offq[b] : offq[b + 1]])
        v_parts.append(v_suf[offq[b] : offq[b + 1]])
        cu_k.append(cu_k[-1] + plen + offq[b + 1] - offq[b])
    ref = tinyops.attention_prefill(
        q,
        torch.cat(k_parts, dim=0),
        torch.cat(v_parts, dim=0),
        is_causal=True,
        cu_seqlens_q=cu_q.to(device),
        cu_seqlens_k=torch.tensor(cu_k, dtype=torch.int32, device=device),
        sink=sink,
    )
    assert out.shape == q.shape and out.dtype == dtype
    torch.testing.assert_close(out.cpu(), ref.cpu(), **TOL[dtype])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("head_dim", [32, 64, 128, 256])
@pytest.mark.parametrize("kv_splits", [2, 4, 8])
def test_paged_prefix_split_k(device, dtype, head_dim, kv_splits):
    specs = [(160, 5), (0, 3), (72, 4), (256, 2), (40, 20)]
    _check_paged_prefix_split(device, dtype, head_dim, kv_splits, specs)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("head_dim", [32, 64, 128, 256])
@pytest.mark.parametrize("kv_splits", [2, 8])
def test_paged_prefix_split_k_small_suffix(device, dtype, head_dim, kv_splits):
    specs = [(160, 3), (0, 2), (72, 2)]
    _check_paged_prefix_split(device, dtype, head_dim, kv_splits, specs)


def test_paged_validation():
    q = torch.randn(6, 4, 32)
    k = torch.randn(6, 2, 32)
    v = torch.randn(6, 2, 32)
    cu = torch.tensor([0, 3, 6], dtype=torch.int32)
    kc = torch.randn(4, 2, 4, 32)
    vc = torch.randn(4, 2, 4, 32)
    bt = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    pl = torch.tensor([4, 0], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="requires k_cache, v_cache, block_tables"):
        tinyops.attention_prefill(q, k, v, cu_seqlens_q=cu, k_cache=kc, v_cache=vc)
    with pytest.raises(RuntimeError, match="requires ragged 3-D inputs"):
        tinyops.attention_prefill(
            torch.randn(2, 4, 3, 32),
            torch.randn(2, 2, 3, 32),
            torch.randn(2, 2, 3, 32),
            k_cache=kc,
            v_cache=vc,
            block_tables=bt,
            prefix_lens=pl,
        )
    with pytest.raises(RuntimeError, match="cu_seqlens_k must be None with paged"):
        tinyops.attention_prefill(
            q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, k_cache=kc, v_cache=vc,
            block_tables=bt, prefix_lens=pl,
        )
    with pytest.raises(RuntimeError, match="k_cache and v_cache must have the same shape"):
        tinyops.attention_prefill(
            q, k, v, cu_seqlens_q=cu, k_cache=kc.transpose(1, 2), v_cache=vc,
            block_tables=bt, prefix_lens=pl,
        )
    with pytest.raises(RuntimeError, match="k_cache/v_cache must be contiguous"):
        tinyops.attention_prefill(
            q, k, v, cu_seqlens_q=cu,
            k_cache=torch.randn(4, 2, 32, 4).transpose(2, 3), v_cache=vc,
            block_tables=bt, prefix_lens=pl,
        )
    with pytest.raises(RuntimeError, match="block_tables must have shape"):
        tinyops.attention_prefill(
            q, k, v, cu_seqlens_q=cu, k_cache=kc, v_cache=vc,
            block_tables=bt[:1], prefix_lens=pl,
        )
    with pytest.raises(RuntimeError, match="kv_splits > 1 requires paged prefix KV"):
        tinyops.attention_prefill(q, k, v, cu_seqlens_q=cu, kv_splits=4)
    with pytest.raises(RuntimeError, match="kv_splits must be in"):
        tinyops.attention_prefill(
            q, k, v, cu_seqlens_q=cu, k_cache=kc, v_cache=vc,
            block_tables=bt, prefix_lens=pl, kv_splits=65,
        )
