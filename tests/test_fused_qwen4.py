"""Tests for the Qwen4 fused operators in tinyops.fused_qwen4."""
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


def _round(x, dtype):
    return x if dtype == torch.float32 else x.to(dtype).float()


def _ref_fused_qk(q_gate, k, qw, kw, cs, positions, eps, nq, nk, dim, rot, has_gate, axis_map):
    dtype = q_gate.dtype
    tokens = q_gate.shape[0]
    half = rot // 2
    q_stride = (2 if has_gate else 1) * dim
    amap = axis_map.long() if axis_map is not None else torch.zeros(half, dtype=torch.long)
    pos = torch.zeros(3, tokens, dtype=torch.long, device=q_gate.device)
    if positions.dim() == 2:
        for a in range(3):
            pos[a] = positions[min(a, positions.shape[0] - 1)]
    else:
        for a in range(3):
            pos[a] = positions

    def norm_rope(x, w, t):
        xf = x.float()
        wf = w.float()
        nf = torch.rsqrt((xf * xf).mean() + eps)
        normed = _round(xf * nf * (1.0 + wf), dtype)
        out = normed.clone()
        for j in range(half):
            axis = int(amap[j])
            c = cs[pos[axis, t], j]
            s = cs[pos[axis, t], half + j]
            x1, x2 = normed[j], normed[j + half]
            out[j] = (x1 * c - x2 * s).to(dtype).float()
            out[j + half] = (x2 * c + x1 * s).to(dtype).float()
        return out.to(dtype)

    q_out = torch.empty(tokens, nq * dim, dtype=dtype, device=q_gate.device)
    k_out = torch.empty(tokens, nk * dim, dtype=dtype, device=q_gate.device)
    gate_out = torch.empty(tokens, nq, dim, dtype=dtype, device=q_gate.device) if has_gate else None
    for t in range(tokens):
        for h in range(nq):
            x = q_gate[t, h * q_stride : h * q_stride + dim]
            q_out[t, h * dim : (h + 1) * dim] = norm_rope(x, qw, t)
            if has_gate:
                gate_out[t, h] = q_gate[t, h * q_stride + dim : (h + 1) * q_stride]
        for h in range(nk):
            x = k[t, h * dim : (h + 1) * dim]
            k_out[t, h * dim : (h + 1) * dim] = norm_rope(x, kw, t)
    return q_out, k_out, gate_out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("has_gate", [True, False])
@pytest.mark.parametrize("mrope", [False, True])
def test_fused_qk_gemma_rmsnorm_rope_gate(device, dtype, has_gate, mrope):
    torch.manual_seed(0)
    tokens, nq, nk, dim, rot, cap = 4, 4, 2, 32, 16, 32
    q_stride = (2 if has_gate else 1) * dim
    q_gate = torch.randn(tokens, nq * q_stride, device=device, dtype=dtype)
    k = torch.randn(tokens, nk * dim, device=device, dtype=dtype)
    qw = torch.randn(dim, device=device, dtype=dtype)
    kw = torch.randn(dim, device=device, dtype=dtype)
    cs = torch.randn(cap, rot, device=device)
    if mrope:
        positions = torch.randint(0, 12, (3, tokens), device=device, dtype=torch.int64)
        axis_map = torch.tensor([0, 1, 2, 1, 0, 2, 0, 1], device=device, dtype=torch.int32)[: rot // 2]
    else:
        positions = torch.randint(0, 12, (tokens,), device=device, dtype=torch.int64)
        axis_map = None
    q_out, k_out, gate_out = tinyops.fused_qk_gemma_rmsnorm_rope_gate(
        q_gate, k, qw, kw, cs, positions, 1e-6, nq, nk, dim, rot, has_gate, axis_map,
    )
    ref_q, ref_k, ref_gate = _ref_fused_qk(
        q_gate, k, qw, kw, cs, positions, 1e-6, nq, nk, dim, rot, has_gate, axis_map,
    )
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(k_out, ref_k, **TOLERANCES[dtype])
    if has_gate:
        torch.testing.assert_close(gate_out, ref_gate, rtol=0, atol=0)
    else:
        assert gate_out is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_fused_qk_gemma_rmsnorm_rope_gate_strided(device, dtype):
    """Merged-qkv slices (non-contiguous rows) must match contiguous inputs."""
    torch.manual_seed(7)
    tokens, nq, nk, dim, rot, cap = 3, 4, 2, 32, 16, 32
    qkv = torch.randn(tokens, (2 * nq + 2 * nk) * dim, device=device, dtype=dtype)
    q_gate = qkv[:, : 2 * nq * dim]
    k = qkv[:, 2 * nq * dim : (2 * nq + nk) * dim]
    qw = torch.randn(dim, device=device, dtype=dtype)
    kw = torch.randn(dim, device=device, dtype=dtype)
    cs = torch.randn(cap, rot, device=device)
    positions = torch.randint(0, 12, (tokens,), device=device, dtype=torch.int64)
    out = tinyops.fused_qk_gemma_rmsnorm_rope_gate(
        q_gate, k, qw, kw, cs, positions, 1e-6, nq, nk, dim, rot, True
    )
    ref = tinyops.fused_qk_gemma_rmsnorm_rope_gate(
        q_gate.contiguous(), k.contiguous(), qw, kw, cs, positions, 1e-6, nq, nk, dim, rot, True
    )
    for a, b in zip(out, ref):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def _ref_grouped_gemma(x, w, group_size, eps):
    dtype = x.dtype
    xf = x.float()
    g = xf.reshape(*x.shape[:-1], -1, group_size)
    inv = torch.rsqrt(g.pow(2).mean(dim=-1, keepdim=True) + eps)
    wf = w.float().reshape(-1, group_size)
    y = (g * inv * (1.0 + wf)).reshape(x.shape)
    return y.to(dtype)


def _ref_hc_mix(x, w_down, w_up, hc):
    dtype = x.dtype
    hs = x.shape[-1] // hc
    a = (x.float() @ w_down.float().T) / hc
    t = torch.nn.functional.silu(a).to(dtype)
    g = torch.sigmoid(t.float() @ w_up.float().T).reshape(*x.shape[:-1], hc, hs)
    y = (g * x.float().reshape(*x.shape[:-1], hc, hs)).mean(dim=-2)
    return y.to(dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("rows,hc,hs,lowrank", [(3, 4, 16, 8), (1, 2, 32, 16)])
def test_fused_hc_mix(device, dtype, rows, hc, hs, lowrank):
    torch.manual_seed(1)
    x = torch.randn(rows, hc * hs, device=device, dtype=dtype)
    nw = torch.randn(hc * hs, device=device, dtype=dtype)
    wd = torch.randn(lowrank, hc * hs, device=device, dtype=dtype) * 0.2
    wu = torch.randn(hc * hs, lowrank, device=device, dtype=dtype) * 0.2
    normed, mixed = tinyops.fused_hc_mix(x, nw, wd, wu, hc, 1e-6)
    ref_normed = _ref_grouped_gemma(x, nw, hs, 1e-6)
    ref_mixed = _ref_hc_mix(ref_normed, wd, wu, hc)
    torch.testing.assert_close(normed, ref_normed, **TOLERANCES[dtype])
    torch.testing.assert_close(mixed, ref_mixed, **TOLERANCES[dtype])
    # Equivalent to the two standalone operators.
    n2 = tinyops.grouped_gemma_rmsnorm(x, nw, hs, 1e-6)
    m2 = tinyops.hc_mix(n2, wd, wu, hc)
    torch.testing.assert_close(normed, n2, rtol=0, atol=0)
    torch.testing.assert_close(mixed, m2, rtol=0, atol=0)


def _ref_rope_norm_store(q, k, v, cos, sin, qw, kw, eps, policy):
    dtype = q.dtype
    rot = cos.shape[-1]
    half = rot // 2
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)

    def rope(x):
        xf = x.float()
        out = xf.clone()
        out[..., :half] = xf[..., :half] * c[..., :half] - xf[..., half:rot] * s[..., :half]
        out[..., half:rot] = xf[..., half:rot] * c[..., half:rot] + xf[..., :half] * s[..., half:rot]
        return out.to(dtype)

    def norm(x, w):
        xf = x.float()
        nf = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        wf = w.float() if w is not None else 1.0
        return (xf * nf * wf).to(dtype)

    def proc(x, w):
        if policy == 0:
            return rope(x)
        if policy == 1:
            return norm(rope(x), w)
        return rope(norm(x, w))

    return proc(q, qw), proc(k, kw)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("policy", [0, 1, 2])
@pytest.mark.parametrize("cache_dtype", ["float32", "bfloat16", "fp8"])
def test_rope_norm_store_kv(device, dtype, policy, cache_dtype):
    torch.manual_seed(2)
    tokens, hq, hk, dim, rot = 5, 4, 2, 32, 16
    nb, bs = 4, 8
    q = torch.randn(tokens, hq, dim, device=device, dtype=dtype)
    k = torch.randn(tokens, hk, dim, device=device, dtype=dtype)
    v = torch.randn(tokens, hk, dim, device=device, dtype=dtype)
    ang = torch.randn(tokens, rot // 2, device=device)
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1)
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1)
    cdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16,
              "fp8": torch.float8_e4m3fn}[cache_dtype]
    k_cache = torch.zeros(nb, hk, bs, dim, device=device, dtype=cdtype)
    v_cache = torch.zeros(nb, hk, bs, dim, device=device, dtype=cdtype)
    block_ids = torch.randint(0, nb, (tokens,), device=device, dtype=torch.int32)
    offsets = torch.randint(0, bs, (tokens,), device=device, dtype=torch.int32)
    qw = torch.randn(dim, device=device, dtype=dtype) if policy else None
    kw = torch.randn(dim, device=device, dtype=dtype) if policy else None
    k_scale, v_scale = 0.75, 1.25

    q_out, k_out = tinyops.rope_norm_store_kv(
        q, k, v, cos, sin, k_cache, v_cache, block_ids, offsets, qw, kw, 1e-6, policy,
        k_scale, v_scale,
    )
    ref_q, ref_k = _ref_rope_norm_store(q, k, v, cos, sin, qw, kw, 1e-6, policy)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(k_out, ref_k, **TOLERANCES[dtype])
    for t in range(tokens):
        b, o = int(block_ids[t]), int(offsets[t])
        ref_kc = (k_out[t].float() * k_scale).to(cdtype)
        ref_vc = (v[t].float() * v_scale).to(cdtype)
        if cache_dtype == "fp8":
            torch.testing.assert_close(k_cache[b, :, o].float(), ref_kc.float(), rtol=0, atol=0)
            torch.testing.assert_close(v_cache[b, :, o].float(), ref_vc.float(), rtol=0, atol=0)
        else:
            torch.testing.assert_close(k_cache[b, :, o], ref_kc, rtol=0, atol=0)
            torch.testing.assert_close(v_cache[b, :, o], ref_vc, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_fused_qkvzba_split_reshape_cat(device, dtype):
    torch.manual_seed(3)
    tokens, hqk, hv, dqk, dv = 4, 2, 4, 8, 4
    vpg = hv // hqk
    qkvz_dim = 2 * dqk + 2 * vpg * dv
    ba_dim = 2 * vpg
    mixed_qkvz = torch.randn(tokens, hqk * qkvz_dim, device=device, dtype=dtype)
    mixed_ba = torch.randn(tokens, hqk * ba_dim, device=device, dtype=dtype)
    mixed_qkv, z, b, a = tinyops.fused_qkvzba_split_reshape_cat(
        mixed_qkvz, mixed_ba, hqk, hv, dqk, dv)
    qz = mixed_qkvz.view(tokens, hqk, qkvz_dim)
    baz = mixed_ba.view(tokens, hqk, ba_dim)
    ref_qkv = torch.cat([
        qz[..., :dqk].reshape(tokens, hqk * dqk),
        qz[..., dqk : 2 * dqk].reshape(tokens, hqk * dqk),
        qz[..., 2 * dqk : 2 * dqk + vpg * dv].reshape(tokens, hv * dv),
    ], dim=-1)
    ref_z = qz[..., 2 * dqk + vpg * dv :].reshape(tokens, hv, dv)
    ref_b = baz[..., :vpg].reshape(tokens, hv)
    ref_a = baz[..., vpg:].reshape(tokens, hv)
    torch.testing.assert_close(mixed_qkv, ref_qkv, rtol=0, atol=0)
    torch.testing.assert_close(z, ref_z, rtol=0, atol=0)
    torch.testing.assert_close(b, ref_b, rtol=0, atol=0)
    torch.testing.assert_close(a, ref_a, rtol=0, atol=0)


def _pick_best(vals, idxs):
    order = sorted(range(len(vals)), key=lambda i: (-float(vals[i]), int(idxs[i])))
    return int(idxs[order[0]])


def _ref_sampler(logits, penalty_mask, rep, temp, topk, topp, gumbel):
    b, v = logits.shape
    score = logits.float()
    if rep > 0:
        mask = penalty_mask
        bits = torch.stack(
            [(mask >> bit) & 1 for bit in range(8)], dim=-1).reshape(b, -1)[:, :v].bool()
        score = torch.where(bits, torch.where(score > 0, score / rep, score * rep), score)
    if temp > 0:
        score = score / temp
    if temp <= 0:
        return score.argmax(dim=-1, keepdim=True).to(torch.int32)
    out = []
    for row in range(b):
        s = score[row]
        if topk > 0 and topk < v:
            order = torch.argsort(s, descending=True, stable=True)[:topk]
            surv = s[order]
            if topp > 0 and topp < 1:
                probs = torch.softmax(surv, dim=0)
                cum = probs.cumsum(0)
                hits = (cum >= topp).nonzero()
                cutoff = int(hits[0]) + 1 if hits.numel() else len(surv)
            else:
                cutoff = len(surv)
            cand_idx = order[:cutoff]
            vals = s[cand_idx] + gumbel[row, cand_idx]
            out.append(_pick_best(vals, cand_idx))
        elif topp > 0 and topp < 1:
            probs = torch.softmax(s, dim=0)
            order = torch.argsort(s, descending=True, stable=True)
            cum = probs[order].cumsum(0)
            hits = (cum >= topp).nonzero()
            cutoff = int(hits[0]) + 1 if hits.numel() else len(order)
            cand_idx = order[:cutoff]
            vals = s[cand_idx] + gumbel[row, cand_idx]
            out.append(_pick_best(vals, cand_idx))
        else:
            vals = s + gumbel[row]
            out.append(_pick_best(vals, torch.arange(v)))
    return torch.tensor(out, dtype=torch.int32).unsqueeze(-1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("topk,topp", [(0, 0.0), (5, 0.0), (0, 0.8), (5, 0.8)])
def test_fused_sampler_gumbel(device, topk, topp):
    torch.manual_seed(4)
    b, v = 3, 16
    logits = torch.randn(b, v, device=device) * 2.0
    gumbel = torch.randn(b, v, device=device)
    out = tinyops.fused_sampler(logits, None, 0.0, 1.0, topk, topp, gumbel, 0)
    ref = _ref_sampler(logits.cpu(), None, 0.0, 1.0, topk, topp, gumbel.cpu())
    assert out.dtype == torch.int32 and out.shape == (b, 1)
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_fused_sampler_penalty_temperature_argmax(device):
    torch.manual_seed(5)
    b, v = 3, 32
    logits = torch.randn(b, v, device=device)
    # Set history bits for tokens 0..5 in row 0, tokens 10..12 in row 1.
    mask = torch.zeros(b, (v + 7) // 8, dtype=torch.uint8, device=device)
    for t in range(6):
        mask[0, t // 8] |= 1 << (t % 8)
    for t in range(10, 13):
        mask[1, t // 8] |= 1 << (t % 8)
    gumbel = torch.randn(b, v, device=device)
    out = tinyops.fused_sampler(logits, mask, 1.5, 0.8, 0, 0.0, gumbel, 0)
    ref = _ref_sampler(logits.cpu(), mask.cpu(), 1.5, 0.8, 0, 0.0, gumbel.cpu())
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)
    # temperature == 0 -> deterministic argmax after penalty.
    out0 = tinyops.fused_sampler(logits, mask, 1.5, 0.0, 0, 0.0, None, 0)
    ref0 = _ref_sampler(logits.cpu(), mask.cpu(), 1.5, 0.0, 0, 0.0, torch.zeros(b, v))
    torch.testing.assert_close(out0.cpu(), ref0, rtol=0, atol=0)


def test_fused_sampler_hash_noise_deterministic():
    torch.manual_seed(6)
    logits = torch.randn(4, 64)
    a = tinyops.fused_sampler(logits, None, 0.0, 1.0, 8, 0.0, None, 123)
    b = tinyops.fused_sampler(logits, None, 0.0, 1.0, 8, 0.0, None, 123)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    # Sampled tokens must lie in the top-8 of each row.
    top8 = torch.topk(logits, 8, dim=-1).indices
    for row in range(4):
        assert int(a[row]) in top8[row].tolist()


def test_fused_qwen4_validation():
    q = torch.randn(2, 4, 16)
    k = torch.randn(2, 2, 16)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_gemma_rmsnorm_rope_gate"):
        tinyops.fused_qk_gemma_rmsnorm_rope_gate(
            q, k, torch.randn(16), torch.randn(16), torch.randn(8, 8),
            torch.zeros(2, dtype=torch.long), 1e-6, 4, 2, 16, 8)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_gemma_rmsnorm_rope_gate"):
        tinyops.fused_qk_gemma_rmsnorm_rope_gate(
            q, k, torch.randn(16), torch.randn(16), torch.randn(8, 8),
            torch.zeros(2, 2, dtype=torch.long), 1e-6, 4, 2, 16, 8)
    with pytest.raises(RuntimeError, match="tinyops.fused_hc_mix"):
        tinyops.fused_hc_mix(torch.randn(2, 10), torch.randn(10), torch.randn(2, 10),
                             torch.randn(10, 2), 4)
    with pytest.raises(RuntimeError, match="tinyops.rope_norm_store_kv"):
        tinyops.rope_norm_store_kv(
            torch.randn(2, 4, 16), torch.randn(2, 2, 16), torch.randn(2, 2, 16),
            torch.randn(2, 8), torch.randn(2, 8),
            torch.zeros(2, 2, 4, 16), torch.zeros(2, 2, 4, 16),
            torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long),
            None, None, 1e-6, 1)
    with pytest.raises(RuntimeError, match="tinyops.rope_norm_store_kv"):
        tinyops.rope_norm_store_kv(
            torch.randn(2, 4, 16), torch.randn(2, 2, 16), torch.randn(2, 2, 16),
            torch.randn(2, 7), torch.randn(2, 7),
            torch.zeros(2, 2, 4, 16), torch.zeros(2, 2, 4, 16),
            torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long))
    with pytest.raises(RuntimeError, match="tinyops.fused_qkvzba_split_reshape_cat"):
        tinyops.fused_qkvzba_split_reshape_cat(
            torch.randn(2, 10), torch.randn(2, 2), 2, 3, 4, 2)
    with pytest.raises(RuntimeError, match="tinyops.fused_sampler"):
        tinyops.fused_sampler(torch.randn(2, 16), None, 1.0, 1.0, 0, 0.0, None, 0)
    with pytest.raises(RuntimeError, match="tinyops.fused_sampler"):
        tinyops.fused_sampler(torch.randn(2, 16), None, 0.0, 1.0, 2000, 0.0, None, 0)
    with pytest.raises(RuntimeError, match="tinyops.fused_sampler"):
        tinyops.fused_sampler(torch.randn(2, 16), None, 0.0, 1.0, 0, 1.5, None, 0)
    with pytest.raises(RuntimeError, match="tinyops.fused_sampler"):
        tinyops.fused_sampler(torch.randn(2, 16), None, 0.0, 0.0, 0, 0.5, None, 0)
    with pytest.raises(RuntimeError, match="tinyops.fused_sampler"):
        tinyops.fused_sampler(torch.randn(2, 16), torch.zeros(2, 1, dtype=torch.uint8),
                              1.5, 1.0, 0, 0.0, None, 0)


@requires_cuda
def test_fused_qwen4_cuda_graph():
    device = "cuda:0"
    torch.manual_seed(7)
    tokens, nq, nk, dim, rot = 4, 4, 2, 32, 16
    q_gate = torch.randn(tokens, nq * 2 * dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(tokens, nk * dim, device=device, dtype=torch.bfloat16)
    qw = torch.randn(dim, device=device, dtype=torch.bfloat16)
    kw = torch.randn(dim, device=device, dtype=torch.bfloat16)
    cs = torch.randn(32, rot, device=device)
    pos = torch.randint(0, 16, (tokens,), device=device, dtype=torch.int64)
    tinyops.fused_qk_gemma_rmsnorm_rope_gate(q_gate, k, qw, kw, cs, pos, 1e-6, nq, nk, dim, rot)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        q_out, k_out, gate_out = tinyops.fused_qk_gemma_rmsnorm_rope_gate(
            q_gate, k, qw, kw, cs, pos, 1e-6, nq, nk, dim, rot)
    q_gate.copy_(torch.randn_like(q_gate))
    g.replay()
    rq, rk, rg = tinyops.fused_qk_gemma_rmsnorm_rope_gate(
        q_gate, k, qw, kw, cs, pos, 1e-6, nq, nk, dim, rot)
    torch.testing.assert_close(q_out, rq, rtol=0, atol=0)
    torch.testing.assert_close(k_out, rk, rtol=0, atol=0)
    torch.testing.assert_close(gate_out, rg, rtol=0, atol=0)


@requires_cuda
def test_fused_qwen4_non_default_stream():
    device = "cuda:0"
    torch.manual_seed(8)
    logits = torch.randn(3, 32, device=device)
    gumbel = torch.randn(3, 32, device=device)
    ref = tinyops.fused_sampler(logits, None, 0.0, 1.0, 4, 0.0, gumbel, 0)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        out = tinyops.fused_sampler(logits, None, 0.0, 1.0, 4, 0.0, gumbel, 0)
    s.synchronize()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
