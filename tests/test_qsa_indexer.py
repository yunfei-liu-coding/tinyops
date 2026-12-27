"""Tests for tinyops.qsa_index_q_norm_rope_store / qsa_index_k_compress_store."""
from __future__ import annotations

import math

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
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _round(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return x if dtype == torch.float32 else x.to(dtype).float()


def _ref_q(qk, positions, cos_sin_cache, axis_map, weight, cache_loc, nq, rot, eps, neox,
           padded, out_dtype):
    tokens = qk.shape[0]
    dim = weight.shape[0]
    dtype = qk.dtype
    half = rot // 2
    num_axes = positions.shape[0] if positions.dim() == 2 else 1
    pos = torch.zeros(3, tokens, dtype=torch.int64, device=qk.device)
    for a in range(3):
        if positions.dim() == 2:
            pos[a] = positions[min(a, num_axes - 1)]
        else:
            pos[a] = positions
    q = torch.zeros(tokens, padded, dim, dtype=out_dtype or dtype, device=qk.device)
    qk3 = qk.view(tokens, nq + 1, dim)
    key_state = qk3[:, nq, :].clone()
    rope_pos = pos.T.clone()
    qf = qk3.float()
    wf = weight.float()
    amap = axis_map.long()
    for t in range(tokens):
        for h in range(min(nq, padded)):
            x = qf[t, h]
            nf = torch.rsqrt((x * x).mean() + eps)
            normed = _round(x * nf * (1.0 + wf), dtype)
            out = normed.clone()
            if neox:
                for d in range(half):
                    axis = int(amap[d])
                    c = _round(cos_sin_cache[pos[axis, t], d], dtype)
                    s = _round(cos_sin_cache[pos[axis, t], half + d], dtype)
                    x1, x2 = normed[d], normed[d + half]
                    out[d] = _round(_round(x1 * c, dtype) - _round(x2 * s, dtype), dtype)
                    out[d + half] = _round(_round(x2 * c, dtype) + _round(x1 * s, dtype), dtype)
            else:
                for d in range(0, rot, 2):
                    p = d // 2
                    axis = int(amap[p])
                    c = _round(cos_sin_cache[pos[axis, t], p], dtype)
                    s = _round(cos_sin_cache[pos[axis, t], half + p], dtype)
                    x1, x2 = normed[d], normed[d + 1]
                    out[d] = _round(_round(x1 * c, dtype) - _round(x2 * s, dtype), dtype)
                    out[d + 1] = _round(_round(x1 * s, dtype) + _round(x2 * c, dtype), dtype)
            q[t, h] = out.to(out_dtype or dtype)
    key_state_buf = torch.zeros(qk.shape[0] + 8, dim, dtype=dtype, device=qk.device)
    key_state_buf[cache_loc] = key_state
    rope_buf = torch.zeros(qk.shape[0] + 8, 3, dtype=torch.int64, device=qk.device)
    rope_buf[cache_loc] = rope_pos
    return q, key_state_buf, rope_buf


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("neox", [True, False])
@pytest.mark.parametrize("pos_2d", [False, True])
@pytest.mark.parametrize("out_fp8", [False, True])
def test_qsa_index_q_norm_rope_store(device, dtype, neox, pos_2d, out_fp8):
    torch.manual_seed(0)
    tokens, nq, padded, dim, rot, cap = 5, 4, 6, 32, 16, 64
    qk = torch.randn(tokens, (nq + 1) * dim, device=device, dtype=dtype)
    if pos_2d:
        positions = torch.randint(0, 8, (3, tokens), device=device, dtype=torch.int64)
    else:
        positions = torch.randint(0, 8, (tokens,), device=device, dtype=torch.int64)
    cos_sin_cache = torch.randn(cap, rot, device=device, dtype=torch.float32)
    axis_map = torch.tensor([0, 1, 2, 1, 0, 2, 0, 1], device=device, dtype=torch.int32)[: rot // 2]
    weight = torch.randn(dim, device=device, dtype=dtype)
    cache_loc = torch.randperm(tokens + 8, device=device, dtype=torch.int64)[:tokens]
    key_state = torch.zeros(tokens + 8, dim, device=device, dtype=dtype)
    rope_pos = torch.zeros(tokens + 8, 3, device=device, dtype=torch.int64)
    out_dtype = torch.float8_e4m3fn if out_fp8 else None

    q_out = tinyops.qsa_index_q_norm_rope_store(
        qk, positions, cos_sin_cache, axis_map, weight, cache_loc, key_state, rope_pos,
        nq, rot, 1e-6, neox, padded, out_dtype,
    )
    ref_q, ref_ks, ref_pos = _ref_q(
        qk, positions, cos_sin_cache, axis_map, weight, cache_loc, nq, rot, 1e-6, neox,
        padded, out_dtype,
    )
    assert q_out.shape == (tokens, padded, dim)
    assert q_out.dtype == (out_dtype or dtype)
    if out_fp8:
        torch.testing.assert_close(q_out.float(), ref_q.float(), rtol=0, atol=0)
    else:
        torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(key_state, ref_ks, rtol=0, atol=0)
    torch.testing.assert_close(rope_pos, ref_pos, rtol=0, atol=0)
    # Padded heads are exactly zero.
    if padded > nq:
        assert torch.count_nonzero(q_out[:, nq:].float()) == 0


def _ref_k(ks, group_locs, rope_pos, cos_sin_cache, axis_map, weight, write_locs, ratio, rot,
           eps, neox, out_dtype):
    dtype = ks.dtype
    half = rot // 2
    dim = ks.shape[1]
    wf = weight.float()
    amap = axis_map.long()
    out = torch.zeros(8, dim, dtype=out_dtype, device=ks.device)
    for g in range(group_locs.shape[0]):
        locs = group_locs[g]
        acc = torch.zeros(dim, dtype=torch.float32, device=ks.device)
        for r in range(ratio):
            acc = ks[locs[r]].float() if r == 0 else acc + ks[locs[r]].float()
        m = _round(acc / ratio, dtype)
        nf = torch.rsqrt((m * m).mean() + eps)
        normed = _round(m * nf * (1.0 + wf), dtype)
        pos = rope_pos[locs[0]]
        o = normed.clone()
        if neox:
            for d in range(half):
                axis = int(amap[d])
                c = _round(cos_sin_cache[pos[axis], d], dtype)
                s = _round(cos_sin_cache[pos[axis], half + d], dtype)
                x1, x2 = normed[d], normed[d + half]
                o[d] = _round(_round(x1 * c, dtype) - _round(x2 * s, dtype), dtype)
                o[d + half] = _round(_round(x2 * c, dtype) + _round(x1 * s, dtype), dtype)
        else:
            for d in range(0, rot, 2):
                p = d // 2
                axis = int(amap[p])
                c = _round(cos_sin_cache[pos[axis], p], dtype)
                s = _round(cos_sin_cache[pos[axis], half + p], dtype)
                x1, x2 = normed[d], normed[d + 1]
                o[d] = _round(_round(x1 * c, dtype) - _round(x2 * s, dtype), dtype)
                o[d + 1] = _round(_round(x1 * s, dtype) + _round(x2 * c, dtype), dtype)
        out[write_locs[g]] = o.to(out_dtype)
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("neox", [True, False])
@pytest.mark.parametrize("out_fp8", [False, True])
def test_qsa_index_k_compress_store(device, dtype, neox, out_fp8):
    torch.manual_seed(1)
    slots, dim, rot, ratio, groups = 24, 32, 16, 4, 3
    ks = torch.randn(slots, dim, device=device, dtype=dtype)
    group_locs = torch.randperm(slots, device=device, dtype=torch.int64)[: groups * ratio]
    group_locs = group_locs.reshape(groups, ratio)
    rope_pos = torch.randint(0, 8, (slots, 3), device=device, dtype=torch.int64)
    cos_sin_cache = torch.randn(32, rot, device=device, dtype=torch.float32)
    axis_map = torch.tensor([0, 1, 2, 1, 0, 2, 0, 1], device=device, dtype=torch.int32)[: rot // 2]
    weight = torch.randn(dim, device=device, dtype=dtype)
    write_locs = torch.tensor([5, 1, 3], device=device, dtype=torch.int64)
    out_dtype = torch.float8_e4m3fn if out_fp8 else dtype
    comp = torch.zeros(8, dim, device=device, dtype=out_dtype)
    before = comp.clone()

    tinyops.qsa_index_k_compress_store(
        ks, group_locs, rope_pos, cos_sin_cache, axis_map, weight, write_locs, comp,
        ratio, rot, 1e-6, neox,
    )
    ref = _ref_k(ks, group_locs, rope_pos, cos_sin_cache, axis_map, weight, write_locs, ratio,
                 rot, 1e-6, neox, out_dtype)
    if out_fp8:
        torch.testing.assert_close(comp.float(), ref.float(), rtol=0, atol=0)
    else:
        torch.testing.assert_close(comp, ref, **TOLERANCES[dtype])
    # Untouched slots keep their previous value.
    untouched = [i for i in range(8) if i not in write_locs.tolist()]
    torch.testing.assert_close(comp[untouched], before[untouched], rtol=0, atol=0)


def test_qsa_indexer_validation():
    device = "cpu"
    dim, nq, rot = 16, 2, 8
    qk = torch.randn(3, (nq + 1) * dim)
    pos = torch.arange(3, dtype=torch.int64)
    cs = torch.randn(8, rot)
    axis = torch.zeros(rot // 2, dtype=torch.int32)
    w = torch.randn(dim)
    loc = torch.arange(3, dtype=torch.int64)
    ks = torch.zeros(8, dim)
    rp = torch.zeros(8, 3, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="tinyops.qsa_index_q_norm_rope_store"):
        tinyops.qsa_index_q_norm_rope_store(qk, pos, cs, axis, w, loc, ks, rp, nq, rot + 1)
    with pytest.raises(RuntimeError, match="tinyops.qsa_index_q_norm_rope_store"):
        tinyops.qsa_index_q_norm_rope_store(qk.double(), pos, cs, axis, w.double(), loc,
                                            ks.double(), rp, nq, rot)
    with pytest.raises(RuntimeError, match="tinyops.qsa_index_q_norm_rope_store"):
        tinyops.qsa_index_q_norm_rope_store(qk, pos, cs, axis, w, loc, ks, rp, nq, rot,
                                            out_dtype=torch.int32)
    with pytest.raises(RuntimeError, match="tinyops.qsa_index_k_compress_store"):
        tinyops.qsa_index_k_compress_store(ks, torch.zeros(2, 3, dtype=torch.int64),
                                           rp, cs, axis, w, torch.zeros(2, dtype=torch.int64),
                                           torch.zeros(2, dim), 4, rot)
    with pytest.raises(RuntimeError, match="tinyops.qsa_index_k_compress_store"):
        tinyops.qsa_index_k_compress_store(ks, torch.zeros(2, 4, dtype=torch.int64),
                                           rp, cs, axis, w, torch.zeros(2, dtype=torch.int64),
                                           torch.zeros(2, dim, dtype=torch.float16), 4, rot)


@requires_cuda
def test_qsa_indexer_cuda_graph():
    device = "cuda:0"
    torch.manual_seed(2)
    tokens, nq, dim, rot = 4, 4, 32, 16
    qk = torch.randn(tokens, (nq + 1) * dim, device=device, dtype=torch.bfloat16)
    pos = torch.arange(tokens, device=device, dtype=torch.int64)
    cs = torch.randn(32, rot, device=device)
    axis = torch.zeros(rot // 2, device=device, dtype=torch.int32)
    w = torch.randn(dim, device=device, dtype=torch.bfloat16)
    loc = torch.arange(tokens, device=device, dtype=torch.int64)
    ks = torch.zeros(16, dim, device=device, dtype=torch.bfloat16)
    rp = torch.zeros(16, 3, device=device, dtype=torch.int64)
    # Warm up outside capture.
    tinyops.qsa_index_q_norm_rope_store(qk, pos, cs, axis, w, loc, ks, rp, nq, rot)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = tinyops.qsa_index_q_norm_rope_store(qk, pos, cs, axis, w, loc, ks, rp, nq, rot)
    qk.copy_(torch.randn_like(qk))
    g.replay()
    ref = tinyops.qsa_index_q_norm_rope_store(qk, pos, cs, axis, w, loc, ks, rp, nq, rot)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@requires_cuda
def test_qsa_indexer_non_default_stream():
    device = "cuda:0"
    torch.manual_seed(3)
    tokens, nq, dim, rot = 4, 4, 32, 16
    qk = torch.randn(tokens, (nq + 1) * dim, device=device, dtype=torch.bfloat16)
    pos = torch.arange(tokens, device=device, dtype=torch.int64)
    cs = torch.randn(32, rot, device=device)
    axis = torch.zeros(rot // 2, device=device, dtype=torch.int32)
    w = torch.randn(dim, device=device, dtype=torch.bfloat16)
    loc = torch.arange(tokens, device=device, dtype=torch.int64)
    ks = torch.zeros(16, dim, device=device, dtype=torch.bfloat16)
    rp = torch.zeros(16, 3, device=device, dtype=torch.int64)
    ref = tinyops.qsa_index_q_norm_rope_store(qk, pos, cs, axis, w, loc, ks, rp, nq, rot)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        out = tinyops.qsa_index_q_norm_rope_store(qk, pos, cs, axis, w, loc, ks, rp, nq, rot)
    s.synchronize()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
