"""Tests for QSA MQA logits, block top-k, expansion, gather and KV packing."""
from __future__ import annotations

import math

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _ref_mqa(q, k, starts, ends, scale):
    inv = scale if scale > 0 else 1.0 / math.sqrt(q.shape[-1])
    dots = torch.einsum("rhd,kd->rhk", q.float(), k[:, 0].float())
    score = torch.relu(dots).sum(dim=1) * inv
    keys = k.shape[0]
    n = torch.arange(keys, device=q.device)
    mask = (n[None, :] >= starts[:, None].long()) & (n[None, :] < ends[:, None].long())
    return torch.where(mask, score, torch.tensor(-math.inf, device=q.device))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES + ["fp8"], ids=str)
@pytest.mark.parametrize("scale", [-1.0, 0.5])
def test_qsa_mqa_logits(device, dtype, scale):
    torch.manual_seed(0)
    rows, keys, heads, dim = 4, 24, 4, 32
    q = torch.randn(rows, heads, dim, device=device)
    k = torch.randn(keys, 1, dim, device=device)
    if dtype == "fp8":
        q = q.to(torch.float8_e4m3fn)
        k = k.to(torch.float8_e4m3fn)
    else:
        q = q.to(dtype)
        k = k.to(dtype)
    starts = torch.tensor([0, 5, 12, 20], device=device, dtype=torch.int32)
    ends = torch.tensor([5, 12, 18, 24], device=device, dtype=torch.int32)

    out = tinyops.qsa_mqa_logits(q, k, starts, ends, scale)
    ref = _ref_mqa(q, k, starts, ends, scale)
    assert out.shape == (rows, keys) and out.dtype == torch.float32
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4, equal_nan=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_qsa_mqa_logits_relative(device, dtype):
    torch.manual_seed(1)
    rows, keys, heads, dim = 3, 20, 4, 32
    q = torch.randn(rows, heads, dim, device=device, dtype=dtype)
    k = torch.randn(keys, 1, dim, device=device, dtype=dtype)
    starts = torch.tensor([0, 4, 9], device=device, dtype=torch.int64)
    ends = torch.tensor([4, 10, 20], device=device, dtype=torch.int64)
    width = 7
    out = tinyops.qsa_mqa_logits_relative(q, k, starts, ends, width, -1.0)
    full = _ref_mqa(q, k, starts, ends, -1.0)
    ref = torch.full((rows, width), -math.inf, device=device)
    for r in range(rows):
        length = int(ends[r] - starts[r])
        for j in range(min(length, width)):
            ref[r, j] = full[r, int(starts[r]) + j]
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4, equal_nan=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_qsa_mqa_logits_decode(device, dtype):
    torch.manual_seed(2)
    batch, heads, dim, page_size, pages = 3, 4, 32, 4, 5
    max_len = 20
    q = torch.randn(batch, heads, dim, device=device, dtype=dtype)
    k_cache = torch.randn(pages, page_size, 1, dim, device=device, dtype=dtype)
    page_table = torch.randint(0, pages, (batch, 5), device=device, dtype=torch.int32)
    context_lens = torch.tensor([7, 2, 19], device=device, dtype=torch.int32)

    out = tinyops.qsa_mqa_logits_decode(q, k_cache, page_table, context_lens, max_len, -1.0)
    ref = torch.full((batch, max_len), -math.inf, device=device)
    inv = 1.0 / math.sqrt(dim)
    for b in range(batch):
        for n in range(min(int(context_lens[b]), max_len)):
            page = int(page_table[b, n // page_size])
            off = n % page_size
            kv = k_cache[page, off, 0].float()
            dot = torch.relu((q[b].float() * kv[None]).sum(-1)).sum() * inv
            ref[b, n] = dot
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4, equal_nan=True)


@pytest.mark.parametrize("device", DEVICES)
def test_qsa_topk(device):
    torch.manual_seed(3)
    rows, width, topk = 4, 20, 5
    logits = torch.randn(rows, width, device=device)
    starts = torch.tensor([0, 3, 8, 0], device=device, dtype=torch.int32)
    ends = torch.tensor([4, 8, 12, 20], device=device, dtype=torch.int32)
    out = tinyops.qsa_topk(logits, starts, ends, topk)
    ref = torch.full((rows, topk), -1, dtype=torch.int32)
    for r in range(rows):
        s, e = int(starts[r]), int(ends[r])
        vals = logits[r, s:e].cpu()
        order = torch.argsort(vals, descending=True, stable=True)[: min(topk, e - s)]
        ref[r, : order.numel()] = order.to(torch.int32)
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_qsa_topk_ties_and_short_rows(device):
    # All-equal logits: deterministic tie-break by smaller index.
    logits = torch.ones(2, 8, device=device)
    starts = torch.tensor([0, 2], device=device, dtype=torch.int32)
    ends = torch.tensor([8, 4], device=device, dtype=torch.int32)
    out = tinyops.qsa_topk(logits, starts, ends, 5)
    assert out[0].tolist() == [0, 1, 2, 3, 4]
    assert out[1].tolist() == [0, 1, -1, -1, -1]
    # topk > length pads with -1.
    logits = torch.randn(1, 4, device=device)
    out = tinyops.qsa_topk(logits, torch.tensor([0], device=device),
                           torch.tensor([4], device=device), 6)
    assert out.shape == (1, 6)
    assert (out[0, 4:] == -1).all()
    # topk == 0 returns empty.
    out = tinyops.qsa_topk(logits, torch.tensor([0], device=device),
                           torch.tensor([4], device=device), 0)
    assert out.shape == (1, 0)


def _ref_expand(block_indices, qpos, seqlen, ratio, token_topk):
    rows = block_indices.shape[0]
    final = token_topk + ratio - 1
    out = torch.full((rows, final), -1, dtype=torch.int32)
    for r in range(rows):
        blocks = block_indices[r].long()
        expanded = (blocks[:, None] * ratio + torch.arange(ratio)[None, :]).reshape(-1)
        expanded = expanded[:token_topk]
        expanded = expanded[(expanded >= 0) & (expanded < int(seqlen[r]))]
        visible = int(qpos[r]) + 1
        tail_start = (visible // ratio) * ratio
        tail_count = visible - tail_start
        tail = []
        for o in range(ratio - 1):
            t = tail_start + o
            if o < tail_count and t < int(seqlen[r]):
                tail.append(t)
        vals = torch.cat([expanded, torch.tensor(tail, dtype=torch.int64)])
        vals = vals[:final]
        if vals.numel():
            out[r, : vals.numel()] = vals.to(torch.int32)
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ratio,token_topk", [(4, 16), (2, 10), (4, 0), (1, 5)])
def test_expand_qsa_block_indices(device, ratio, token_topk):
    torch.manual_seed(4)
    rows = 5
    block_topk = (token_topk + ratio - 1) // ratio
    blocks = torch.randint(-1, 8, (rows, block_topk), device=device, dtype=torch.int32)
    qpos = torch.tensor([0, 3, 7, 15, 20], device=device, dtype=torch.int32)
    seqlen = torch.tensor([5, 8, 12, 16, 25], device=device, dtype=torch.int32)
    out = tinyops.expand_qsa_block_indices(blocks, qpos, seqlen, ratio, token_topk)
    ref = _ref_expand(blocks.cpu(), qpos.cpu(), seqlen.cpu(), ratio, token_topk)
    assert out.shape == ref.shape
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_gather_qsa_compressed_keys(device):
    torch.manual_seed(5)
    slots, heads, dim, seqs, max_tokens, ratio = 16, 2, 8, 3, 12, 4
    compressed = torch.randn(slots, heads, dim, device=device, dtype=torch.bfloat16)
    tst = torch.randint(0, slots, (seqs, max_tokens), device=device, dtype=torch.int32)
    cu = torch.tensor([0, 2, 5, 6], device=device, dtype=torch.int32)
    out = tinyops.gather_qsa_compressed_keys(compressed, tst, cu, 6, 3, ratio)
    ref = torch.zeros(6, heads, dim, dtype=torch.bfloat16)
    for s in range(seqs):
        start, end = int(cu[s]), int(cu[s + 1])
        for j in range(min(end - start, 3)):
            slot = int(tst[s, j * ratio])
            ref[start + j] = compressed[slot // ratio].cpu()
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_pack_qsa_prefill_kv(device, dtype):
    torch.manual_seed(6)
    slots, heads, dim, max_reqs, max_tokens = 32, 2, 8, 4, 6
    k = torch.randn(slots, heads, dim, device=device, dtype=dtype)
    v = torch.randn(slots, heads, dim, device=device, dtype=dtype)
    r2t = torch.randint(0, slots, (max_reqs, max_tokens), device=device, dtype=torch.int32)
    req_indices = torch.tensor([0, 2, 1], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, 3, 5, 6], device=device, dtype=torch.int32)
    pk, pv = tinyops.pack_qsa_prefill_kv(k, v, r2t, req_indices, cu_k, 6, 4)
    ref_k = torch.empty_like(pk)
    ref_v = torch.empty_like(pv)
    for b in range(3):
        start, end = int(cu_k[b]), int(cu_k[b + 1])
        req = int(req_indices[b])
        for t in range(end - start):
            slot = int(r2t[req, t])
            ref_k[start + t] = k[slot]
            ref_v[start + t] = v[slot]
    torch.testing.assert_close(pk, ref_k, rtol=0, atol=0)
    torch.testing.assert_close(pv, ref_v, rtol=0, atol=0)
    # Cast output dtype.
    pk32, pv32 = tinyops.pack_qsa_prefill_kv(k, v, r2t, req_indices, cu_k, 6, 4,
                                             out_dtype=torch.float32)
    assert pk32.dtype == torch.float32
    torch.testing.assert_close(pk32, ref_k.float(), rtol=1e-3, atol=1e-3)


def test_qsa_mqa_validation():
    q = torch.randn(2, 4, 16)
    k = torch.randn(8, 1, 16)
    rs = torch.tensor([0, 2], dtype=torch.int32)
    re = torch.tensor([4, 8], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="tinyops.qsa_mqa_logits"):
        tinyops.qsa_mqa_logits(q, torch.randn(8, 2, 16), rs, re)
    with pytest.raises(RuntimeError, match="tinyops.qsa_mqa_logits"):
        tinyops.qsa_mqa_logits(q, torch.randn(8, 1, 8), rs, re)
    with pytest.raises(RuntimeError, match="tinyops.qsa_mqa_logits"):
        tinyops.qsa_mqa_logits(q, k, torch.tensor([0], dtype=torch.int32), re)
    with pytest.raises(RuntimeError, match="tinyops.qsa_mqa_logits_relative"):
        tinyops.qsa_mqa_logits_relative(q, k, rs, re, -1)
    with pytest.raises(RuntimeError, match="tinyops.qsa_mqa_logits_decode"):
        tinyops.qsa_mqa_logits_decode(q, torch.randn(4, 4, 1, 16), rs, re, 4)
    with pytest.raises(RuntimeError, match="tinyops.qsa_topk"):
        tinyops.qsa_topk(torch.randn(2, 8), rs, re, -1)
    with pytest.raises(RuntimeError, match="tinyops.qsa_topk"):
        tinyops.qsa_topk(torch.randn(2, 8), rs, re[:1], 2)
    with pytest.raises(RuntimeError, match="tinyops.expand_qsa_block_indices"):
        tinyops.expand_qsa_block_indices(torch.zeros(2, 2, dtype=torch.int32),
                                         torch.zeros(2, dtype=torch.int32),
                                         torch.zeros(2, dtype=torch.int32), 4, 16)
    with pytest.raises(RuntimeError, match="tinyops.expand_qsa_block_indices"):
        tinyops.expand_qsa_block_indices(torch.zeros(2, 4, dtype=torch.int32),
                                         torch.zeros(2, dtype=torch.int32),
                                         torch.zeros(2, dtype=torch.int32), 0, 16)
    with pytest.raises(RuntimeError, match="tinyops.gather_qsa_compressed_keys"):
        tinyops.gather_qsa_compressed_keys(torch.randn(4, 2, 8),
                                           torch.zeros(2, 4, dtype=torch.int32),
                                           torch.zeros(2, dtype=torch.int32), 1, 1, 0)
    with pytest.raises(RuntimeError, match="tinyops.gather_qsa_compressed_keys"):
        tinyops.gather_qsa_compressed_keys(torch.randn(4, 2, 8),
                                           torch.zeros(4, dtype=torch.int32),
                                           torch.zeros(2, dtype=torch.int32), 1, 1, 1)
    with pytest.raises(RuntimeError, match="tinyops.pack_qsa_prefill_kv"):
        tinyops.pack_qsa_prefill_kv(torch.randn(8, 2, 8), torch.randn(8, 2, 8, dtype=torch.float16),
                                    torch.zeros(2, 4, dtype=torch.int32),
                                    torch.zeros(1, dtype=torch.int32),
                                    torch.zeros(2, dtype=torch.int32), 2, 2)


@requires_cuda
def test_qsa_mqa_cuda_graph():
    device = "cuda:0"
    torch.manual_seed(7)
    q = torch.randn(2, 4, 32, device=device)
    k = torch.randn(12, 1, 32, device=device)
    rs = torch.tensor([0, 4], device=device, dtype=torch.int32)
    re = torch.tensor([4, 12], device=device, dtype=torch.int32)
    logits = tinyops.qsa_mqa_logits(q, k, rs, re)
    tinyops.qsa_topk(logits, rs, re, 4)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        logits = tinyops.qsa_mqa_logits(q, k, rs, re)
        idx = tinyops.qsa_topk(logits, rs, re, 4)
    q.copy_(torch.randn_like(q))
    g.replay()
    ref_logits = tinyops.qsa_mqa_logits(q, k, rs, re)
    ref_idx = tinyops.qsa_topk(ref_logits, rs, re, 4)
    torch.testing.assert_close(logits, ref_logits, rtol=0, atol=0)
    torch.testing.assert_close(idx, ref_idx, rtol=0, atol=0)


@requires_cuda
def test_qsa_mqa_non_default_stream():
    device = "cuda:0"
    torch.manual_seed(8)
    q = torch.randn(3, 4, 32, device=device)
    k = torch.randn(16, 1, 32, device=device)
    rs = torch.tensor([0, 4, 8], device=device, dtype=torch.int32)
    re = torch.tensor([4, 10, 16], device=device, dtype=torch.int32)
    ref = tinyops.qsa_mqa_logits(q, k, rs, re)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        out = tinyops.qsa_mqa_logits(q, k, rs, re)
    s.synchronize()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
