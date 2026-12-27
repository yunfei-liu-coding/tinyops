"""Tests for tinyops.sparse_gqa_prefill and tinyops.sparse_gqa_decode."""
from __future__ import annotations

import math

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: dict(rtol=1e-4, atol=1e-4),
    torch.float16: dict(rtol=3e-3, atol=3e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=2e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _ref_prefill(q, k, v, indices, cu, scale):
    inv = scale if scale > 0 else 1.0 / math.sqrt(q.shape[-1])
    hq, hk = q.shape[1], k.shape[1]
    group = hq // hk
    out = torch.zeros_like(q)
    batch = cu.numel() - 1
    topk = indices.shape[-1]
    for b in range(batch):
        start, end = int(cu[b]), int(cu[b + 1])
        length = end - start
        for qi in range(length):
            row = start + qi
            eff = min(topk, qi + 1)
            for h in range(hq):
                g = h // group
                idx = indices[row, g] if indices.dim() == 3 else indices[row]
                toks = [int(t) for t in idx[:eff] if 0 <= int(t) < length]
                if not toks:
                    continue
                toks_t = torch.tensor(toks, device=q.device)
                kk = k[start + toks_t, g].float()
                vv = v[start + toks_t, g].float()
                scores = (q[row, h].float() @ kk.T) * inv
                probs = torch.softmax(scores, 0)
                out[row, h] = (probs @ vv).to(q.dtype)
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("hq,hk,dim", [(4, 2, 32), (2, 1, 64), (8, 2, 128)])
@pytest.mark.parametrize("idx_3d", [False, True])
def test_sparse_gqa_prefill(device, dtype, hq, hk, dim, idx_3d):
    torch.manual_seed(0)
    lens = [3, 0, 2, 4]
    total = sum(lens)
    topk = 3
    q = torch.randn(total, hq, dim, device=device, dtype=dtype)
    k = torch.randn(total, hk, dim, device=device, dtype=dtype)
    v = torch.randn(total, hk, dim, device=device, dtype=dtype)
    cu = torch.tensor([0, 3, 3, 5, 9], device=device, dtype=torch.int32)
    shape = (total, hk, topk) if idx_3d else (total, topk)
    indices = torch.randint(-1, 5, shape, device=device, dtype=torch.int32)
    out = tinyops.sparse_gqa_prefill(q, k, v, indices, cu, -1.0)
    ref = _ref_prefill(q, k, v, indices, cu, -1.0)
    torch.testing.assert_close(out, ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_gqa_prefill_edge_cases(device):
    # topk == 0 returns zeros.
    q = torch.randn(2, 2, 16, device=device)
    k = torch.randn(2, 1, 16, device=device)
    v = torch.randn(2, 1, 16, device=device)
    cu = torch.tensor([0, 2], device=device, dtype=torch.int32)
    out = tinyops.sparse_gqa_prefill(q, k, v, torch.zeros(2, 0, dtype=torch.int32,
                                                          device=device), cu)
    assert torch.count_nonzero(out) == 0
    # All-invalid indices return zeros.
    idx = torch.full((2, 2), -1, dtype=torch.int32, device=device)
    out = tinyops.sparse_gqa_prefill(q, k, v, idx, cu)
    assert torch.count_nonzero(out) == 0
    # Explicit scale matches reference.
    idx = torch.zeros(2, 2, dtype=torch.int32, device=device)
    out = tinyops.sparse_gqa_prefill(q, k, v, idx, cu, 0.25)
    ref = _ref_prefill(q, k, v, idx, cu, 0.25)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def _ref_decode(q, kc, vc, r2t, row_req, indices, seq_lens, scale):
    inv = scale if scale > 0 else 1.0 / math.sqrt(q.shape[-1])
    hq, hk = q.shape[1], kc.shape[1]
    group = hq // hk
    out = torch.zeros_like(q)
    max_tokens = r2t.shape[1]
    slots_n = kc.shape[0]
    for r in range(q.shape[0]):
        req = int(row_req[r])
        sl = int(seq_lens[r])
        slots = []
        for pos in indices[r].tolist():
            if 0 <= pos < sl and pos < max_tokens:
                slot = int(r2t[req, pos])
                if 0 <= slot < slots_n:
                    slots.append(slot)
        if not slots:
            continue
        slots_t = torch.tensor(slots, device=q.device)
        for h in range(hq):
            g = h // group
            kk = kc[slots_t, g].float()
            vv = vc[slots_t, g].float()
            scores = (q[r, h].float() @ kk.T) * inv
            probs = torch.softmax(scores, 0)
            out[r, h] = (probs @ vv).to(q.dtype)
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("num_splits", [0, 1, 2, 3])
def test_sparse_gqa_decode(device, dtype, num_splits):
    torch.manual_seed(1)
    rows, hq, hk, dim, topk = 4, 4, 2, 32, 7
    slots, max_tokens = 40, 10
    q = torch.randn(rows, hq, dim, device=device, dtype=dtype)
    kc = torch.randn(slots, hk, dim, device=device, dtype=dtype)
    vc = torch.randn(slots, hk, dim, device=device, dtype=dtype)
    r2t = torch.randint(0, slots, (3, max_tokens), device=device, dtype=torch.int32)
    row_req = torch.tensor([0, 2, 1, 2], device=device, dtype=torch.int32)
    indices = torch.randint(-1, max_tokens + 2, (rows, topk), device=device, dtype=torch.int32)
    seq_lens = torch.tensor([5, 2, 8, 0], device=device, dtype=torch.int32)
    out = tinyops.sparse_gqa_decode(q, kc, vc, r2t, row_req, indices, seq_lens, -1.0,
                                    num_splits)
    ref = _ref_decode(q, kc, vc, r2t, row_req, indices, seq_lens, -1.0)
    torch.testing.assert_close(out, ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_sparse_gqa_decode_mtp_verify(device, dtype):
    # MTP verify: multiple draft rows per request share the request's KV history.
    torch.manual_seed(2)
    batch, width, hq, hk, dim, topk = 2, 3, 4, 2, 64, 9
    rows = batch * width
    slots, max_tokens = 64, 16
    q = torch.randn(rows, hq, dim, device=device, dtype=dtype)
    kc = torch.randn(slots, hk, dim, device=device, dtype=dtype)
    vc = torch.randn(slots, hk, dim, device=device, dtype=dtype)
    r2t = torch.randint(0, slots, (batch, max_tokens), device=device, dtype=torch.int32)
    row_req = torch.tensor([0, 0, 0, 1, 1, 1], device=device, dtype=torch.int32)
    seq_lens = torch.tensor([3, 4, 5, 2, 3, 4], device=device, dtype=torch.int32)
    indices = torch.randint(-1, max_tokens + 1, (rows, topk), device=device, dtype=torch.int32)
    out = tinyops.sparse_gqa_decode(q, kc, vc, r2t, row_req, indices, seq_lens, -1.0)
    ref = _ref_decode(q, kc, vc, r2t, row_req, indices, seq_lens, -1.0)
    torch.testing.assert_close(out, ref, **TOLERANCES[dtype])


def test_sparse_gqa_validation():
    q = torch.randn(2, 4, 16)
    k = torch.randn(2, 2, 16)
    v = torch.randn(2, 2, 16)
    cu = torch.tensor([0, 2], dtype=torch.int32)
    idx = torch.zeros(2, 2, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="tinyops.sparse_gqa_prefill"):
        tinyops.sparse_gqa_prefill(q, torch.randn(2, 3, 16), v, idx, cu)
    with pytest.raises(RuntimeError, match="tinyops.sparse_gqa_prefill"):
        tinyops.sparse_gqa_prefill(q, k, v, torch.zeros(2, 2, dtype=torch.float32), cu)
    with pytest.raises(RuntimeError, match="tinyops.sparse_gqa_prefill"):
        tinyops.sparse_gqa_prefill(q, k, v, torch.zeros(3, 2, dtype=torch.int32), cu)
    with pytest.raises(RuntimeError, match="tinyops.sparse_gqa_decode"):
        tinyops.sparse_gqa_decode(q, torch.randn(8, 2, 16), torch.randn(8, 2, 16),
                                  torch.zeros(2, 4, dtype=torch.int32),
                                  torch.zeros(2, dtype=torch.int32), idx,
                                  torch.zeros(2, dtype=torch.int32), -1.0, -1)
    with pytest.raises(RuntimeError, match="tinyops.sparse_gqa_decode"):
        tinyops.sparse_gqa_decode(q, torch.randn(8, 2, 16), torch.randn(8, 2, 16),
                                  torch.zeros(2, 4, dtype=torch.int32),
                                  torch.zeros(3, dtype=torch.int32), idx,
                                  torch.zeros(2, dtype=torch.int32))


@requires_cuda
def test_sparse_gqa_cuda_graph():
    device = "cuda:0"
    torch.manual_seed(3)
    rows, hq, hk, dim, topk = 3, 4, 2, 32, 5
    slots, max_tokens = 32, 8
    q = torch.randn(rows, hq, dim, device=device, dtype=torch.bfloat16)
    kc = torch.randn(slots, hk, dim, device=device, dtype=torch.bfloat16)
    vc = torch.randn(slots, hk, dim, device=device, dtype=torch.bfloat16)
    r2t = torch.randint(0, slots, (2, max_tokens), device=device, dtype=torch.int32)
    row_req = torch.tensor([0, 1, 1], device=device, dtype=torch.int32)
    indices = torch.randint(-1, max_tokens, (rows, topk), device=device, dtype=torch.int32)
    seq_lens = torch.tensor([4, 6, 6], device=device, dtype=torch.int32)
    tinyops.sparse_gqa_decode(q, kc, vc, r2t, row_req, indices, seq_lens)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = tinyops.sparse_gqa_decode(q, kc, vc, r2t, row_req, indices, seq_lens)
    q.copy_(torch.randn_like(q))
    g.replay()
    ref = tinyops.sparse_gqa_decode(q, kc, vc, r2t, row_req, indices, seq_lens)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@requires_cuda
def test_sparse_gqa_non_default_stream():
    device = "cuda:0"
    torch.manual_seed(4)
    hq, hk, dim = 4, 2, 32
    q = torch.randn(3, hq, dim, device=device)
    k = torch.randn(3, hk, dim, device=device)
    v = torch.randn(3, hk, dim, device=device)
    cu = torch.tensor([0, 3], device=device, dtype=torch.int32)
    idx = torch.tensor([[0, -1], [0, 1], [2, 0]], device=device, dtype=torch.int32)
    ref = tinyops.sparse_gqa_prefill(q, k, v, idx, cu)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        out = tinyops.sparse_gqa_prefill(q, k, v, idx, cu)
    s.synchronize()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
