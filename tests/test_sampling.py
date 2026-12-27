from __future__ import annotations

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


def _rows(x):
    return x.reshape(-1, x.shape[-1])


def _sorted_order(row):
    return sorted(range(row.numel()), key=lambda i: (-float(row[i]), i))


def _ref_top_k(x, k):
    xf = _rows(x.float().cpu())
    vals, idxs = [], []
    for row in xf:
        order = _sorted_order(row)[:k]
        vals.append([float(row[i]) for i in order])
        idxs.append(order)
    return (
        torch.tensor(vals, dtype=torch.float32).reshape(*x.shape[:-1], k),
        torch.tensor(idxs, dtype=torch.int32).reshape(*x.shape[:-1], k),
    )


def _ref_top_k_renorm(probs, topk):
    xf = _rows(probs.float().cpu())
    out = torch.zeros_like(xf)
    if topk >= xf.shape[-1]:
        return probs.clone()
    for r, row in enumerate(xf):
        sel = _sorted_order(row)[:topk]
        s = sum(float(row[i]) for i in sel)
        if s > 0:
            for i in sel:
                out[r, i] = float(row[i]) / s
    return out.reshape(probs.shape).to(probs.dtype)


def _ref_top_p_renorm(probs, topp):
    if topp <= 0.0 or topp >= 1.0:
        return probs.clone()
    xf = _rows(probs.float().cpu())
    out = torch.zeros_like(xf)
    for r, row in enumerate(xf):
        p = row.clamp_min(0.0)
        total = float(p.sum())
        if total <= 0:
            continue
        order = _sorted_order(p)
        target = topp * total
        cum = 0.0
        sel = []
        for i in order:
            sel.append(i)
            cum += float(p[i])
            if cum >= target:
                break
        s = sum(float(p[i]) for i in sel)
        if s > 0:
            for i in sel:
                out[r, i] = float(p[i]) / s
    return out.reshape(probs.shape).to(probs.dtype)


def _ref_min_p_renorm(probs, min_p):
    if min_p <= 0.0:
        return probs.clone()
    xf = _rows(probs.float().cpu())
    out = torch.zeros_like(xf)
    for r, row in enumerate(xf):
        p = row.clamp_min(0.0)
        threshold = min_p * float(p.max())
        keep = p >= threshold
        s = float(p[keep].sum())
        if s > 0:
            out[r][keep] = p[keep] / s
    return out.reshape(probs.shape).to(probs.dtype)


def _ref_sampling_from_probs(probs, uniforms):
    xf = _rows(probs.float().cpu())
    out = []
    for r, row in enumerate(xf):
        total = float(row.sum())
        u = min(max(float(uniforms[r]), 0.0), 1.0)
        target = u * total
        chosen = -1
        if total > 0:
            acc = 0.0
            for d in range(row.numel()):
                acc += float(row[d])
                if acc > target:
                    chosen = d
                    break
        if chosen < 0:
            chosen = 0
            for d in range(row.numel()):
                if float(row[d]) > 0.0:
                    chosen = d
        out.append([chosen])
    return torch.tensor(out, dtype=torch.int32)


# --------------------------------------------------------------------------- #
# softmax / log_softmax
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(8,), (4, 32), (2, 3, 17)])
def test_softmax(device, dtype, shape):
    torch.manual_seed(0)
    x = torch.randn(*shape, device=device, dtype=dtype)
    out = tinyops.softmax(x)
    ref = torch.softmax(x.float(), dim=-1)
    assert out.dtype == torch.float32 and out.shape == x.shape
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out.sum(dim=-1), torch.ones(shape[:-1], device=device))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(8,), (4, 32), (2, 3, 17)])
def test_log_softmax(device, dtype, shape):
    torch.manual_seed(1)
    x = torch.randn(*shape, device=device, dtype=dtype)
    out = tinyops.log_softmax(x)
    ref = torch.log_softmax(x.float(), dim=-1)
    assert out.dtype == torch.float32 and out.shape == x.shape
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


# --------------------------------------------------------------------------- #
# argmax
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_argmax(device, dtype):
    torch.manual_seed(2)
    x = torch.randn(4, 33, device=device, dtype=dtype)
    out = tinyops.argmax(x)
    ref = torch.argmax(x.float().cpu(), dim=-1).to(torch.int32)
    assert out.dtype == torch.int32 and out.shape == (4,)
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_argmax_ties_smaller_index(device):
    x = torch.tensor([[1.0, 3.0, 3.0, 2.0], [5.0, 5.0, 5.0, 5.0], [-1.0, -2.0, -3.0, -4.0]], device=device)
    out = tinyops.argmax(x)
    torch.testing.assert_close(out.cpu(), torch.tensor([1, 0, 0], dtype=torch.int32), rtol=0, atol=0)


# --------------------------------------------------------------------------- #
# top_k
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(4, 32), (2, 3, 17)])
@pytest.mark.parametrize("k", [1, 5])
def test_top_k(device, dtype, shape, k):
    torch.manual_seed(3)
    x = torch.randn(*shape, device=device, dtype=dtype)
    vals, idx = tinyops.top_k(x, k)
    ref_v, ref_i = _ref_top_k(x, k)
    assert vals.dtype == torch.float32 and idx.dtype == torch.int32
    assert vals.shape == (*shape[:-1], k) and idx.shape == (*shape[:-1], k)
    torch.testing.assert_close(vals.cpu(), ref_v, rtol=0, atol=0)
    torch.testing.assert_close(idx.cpu(), ref_i, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_top_k_ties_and_k_equals_vocab(device):
    x = torch.tensor([[1.0, 3.0, 3.0, 2.0, 3.0], [0.5, 0.5, 0.5, 0.5, 0.5]], device=device)
    vals, idx = tinyops.top_k(x, 3)
    ref_v, ref_i = _ref_top_k(x, 3)
    torch.testing.assert_close(vals.cpu(), ref_v, rtol=0, atol=0)
    torch.testing.assert_close(idx.cpu(), ref_i, rtol=0, atol=0)
    vals_all, idx_all = tinyops.top_k(x, 5)
    ref_v_all, ref_i_all = _ref_top_k(x, 5)
    torch.testing.assert_close(vals_all.cpu(), ref_v_all, rtol=0, atol=0)
    torch.testing.assert_close(idx_all.cpu(), ref_i_all, rtol=0, atol=0)


# --------------------------------------------------------------------------- #
# renorm probs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("topk", [1, 5, 32])
def test_top_k_renorm_probs(device, dtype, topk):
    torch.manual_seed(4)
    probs = torch.softmax(torch.randn(3, 17, device=device), dim=-1).to(dtype)
    out = tinyops.top_k_renorm_probs(probs, topk)
    ref = _ref_top_k_renorm(probs, topk).cpu()
    assert out.dtype == dtype and out.shape == probs.shape
    torch.testing.assert_close(out.cpu(), ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("topp", [0.0, 0.3, 0.6, 0.9, 1.0])
def test_top_p_renorm_probs(device, dtype, topp):
    torch.manual_seed(5)
    probs = torch.softmax(torch.randn(3, 32, device=device) * 2.0, dim=-1).to(dtype)
    out = tinyops.top_p_renorm_probs(probs, topp)
    ref = _ref_top_p_renorm(probs, topp).cpu()
    assert out.dtype == dtype and out.shape == probs.shape
    torch.testing.assert_close(out.cpu(), ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
def test_top_p_renorm_ties_and_zero_rows(device):
    probs = torch.tensor(
        [[0.25, 0.25, 0.25, 0.25], [0.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]], device=device
    )
    out = tinyops.top_p_renorm_probs(probs, 0.5)
    ref = _ref_top_p_renorm(probs, 0.5).cpu()
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-5, atol=1e-5)
    expected = torch.tensor(
        [[0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
    )
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("min_p", [0.0, 0.1, 0.5, 1.0])
def test_min_p_renorm_prob(device, dtype, min_p):
    torch.manual_seed(6)
    probs = torch.softmax(torch.randn(3, 24, device=device) * 2.0, dim=-1).to(dtype)
    out = tinyops.min_p_renorm_prob(probs, min_p)
    ref = _ref_min_p_renorm(probs, min_p).cpu()
    assert out.dtype == dtype and out.shape == probs.shape
    torch.testing.assert_close(out.cpu(), ref, **TOLERANCES[dtype])


# --------------------------------------------------------------------------- #
# sampling_from_probs / sampling_from_logits
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_sampling_from_probs(device, dtype):
    probs = torch.tensor(
        [[0.2, 0.3, 0.5], [0.0, 1.0, 0.0], [0.7, 0.2, 0.1]], device=device, dtype=dtype
    )
    uniforms = torch.tensor([0.1, 0.25, 0.45, 0.55, 0.9, 0.0, 1.0], device=device)
    expected = torch.tensor(
        [[0], [1], [0], [2], [2], [0], [2]], dtype=torch.int32
    )
    out = tinyops.sampling_from_probs(probs, uniforms[:3])
    ref = _ref_sampling_from_probs(probs, uniforms[:3])
    assert out.dtype == torch.int32 and out.shape == (3, 1)
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)

    # Row 0 over all uniforms: 0.1 -> 0, 0.25 -> 1, 0.45 -> 1, 0.55 -> 2,
    # 0.9 -> 2, 0.0 -> 0, 1.0 -> last positive (2).
    p0 = probs[0:1].expand(7, -1).contiguous()
    out0 = tinyops.sampling_from_probs(p0, uniforms)
    exp0 = torch.tensor([[0], [1], [1], [2], [2], [0], [2]], dtype=torch.int32)
    torch.testing.assert_close(out0.cpu(), exp0, rtol=0, atol=0)
    assert expected.shape == (7, 1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_sampling_from_logits(device, dtype):
    logits = torch.tensor(
        [[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [-1.0, 0.0, 1.0]], device=device, dtype=dtype
    )
    uniforms = torch.tensor([0.1, 0.5, 0.9], device=device)
    out = tinyops.sampling_from_logits(logits, uniforms, 1.0)
    ref = _ref_sampling_from_probs(torch.softmax(logits.float().cpu(), dim=-1), uniforms.cpu())
    assert out.dtype == torch.int32 and out.shape == (3, 1)
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_sampling_from_logits_temperature_and_argmax(device):
    torch.manual_seed(7)
    logits = torch.randn(4, 32, device=device)
    uniforms = torch.tensor([0.1, 0.4, 0.6, 0.9], device=device)
    out_cold = tinyops.sampling_from_logits(logits, uniforms, 0.0)
    arg = tinyops.argmax(logits)
    assert out_cold.dtype == torch.int32 and out_cold.shape == (4, 1)
    torch.testing.assert_close(out_cold.squeeze(-1), arg, rtol=0, atol=0)
    out_neg = tinyops.sampling_from_logits(logits, uniforms, -1.0)
    torch.testing.assert_close(out_neg.squeeze(-1), arg, rtol=0, atol=0)

    for temp in (0.5, 1.0, 2.0):
        out = tinyops.sampling_from_logits(logits, uniforms, temp)
        probs = torch.softmax(logits / temp, dim=-1)
        ref = tinyops.sampling_from_probs(probs, uniforms)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)


# --------------------------------------------------------------------------- #
# empty rows / validation
# --------------------------------------------------------------------------- #
def test_sampling_empty_rows():
    x = torch.empty(0, 8)
    assert tinyops.softmax(x).shape == (0, 8)
    assert tinyops.log_softmax(x).shape == (0, 8)
    assert tinyops.argmax(x).shape == (0,)
    vals, idx = tinyops.top_k(x, 3)
    assert vals.shape == (0, 3) and idx.shape == (0, 3)
    assert tinyops.top_k_renorm_probs(x, 3).shape == (0, 8)
    assert tinyops.top_p_renorm_probs(x, 0.5).shape == (0, 8)
    assert tinyops.min_p_renorm_prob(x, 0.5).shape == (0, 8)
    u = torch.empty(0)
    assert tinyops.sampling_from_probs(x, u).shape == (0, 1)
    assert tinyops.sampling_from_logits(x, u).shape == (0, 1)


def test_sampling_validation():
    x = torch.randn(2, 8)
    with pytest.raises(RuntimeError, match="tinyops.softmax"):
        tinyops.softmax(x.int())
    with pytest.raises(RuntimeError, match="tinyops.softmax"):
        tinyops.softmax(x.t())
    with pytest.raises(RuntimeError, match="tinyops.softmax"):
        tinyops.softmax(torch.tensor(1.0))
    with pytest.raises(RuntimeError, match="tinyops.argmax"):
        tinyops.argmax(x.half().t())
    with pytest.raises(RuntimeError, match="tinyops.top_k"):
        tinyops.top_k(x, 0)
    with pytest.raises(RuntimeError, match="tinyops.top_k"):
        tinyops.top_k(x, 9)
    with pytest.raises(RuntimeError, match="tinyops.top_k_renorm_probs"):
        tinyops.top_k_renorm_probs(x, 0)
    with pytest.raises(RuntimeError, match="tinyops.min_p_renorm_prob"):
        tinyops.min_p_renorm_prob(x, -0.1)
    with pytest.raises(RuntimeError, match="tinyops.min_p_renorm_prob"):
        tinyops.min_p_renorm_prob(x, 1.5)
    u = torch.zeros(2)
    with pytest.raises(RuntimeError, match="tinyops.sampling_from_probs"):
        tinyops.sampling_from_probs(x, u[:1])
    with pytest.raises(RuntimeError, match="tinyops.sampling_from_probs"):
        tinyops.sampling_from_probs(x, u.double())
    with pytest.raises(RuntimeError, match="tinyops.sampling_from_probs"):
        tinyops.sampling_from_probs(x, torch.zeros(4)[::2])
    with pytest.raises(RuntimeError, match="tinyops.sampling_from_logits"):
        tinyops.sampling_from_logits(x, u[:1], 1.0)


# --------------------------------------------------------------------------- #
# CUDA graph / non-default stream
# --------------------------------------------------------------------------- #
@requires_cuda
def test_sampling_cuda_graph():
    device = "cuda:0"
    torch.manual_seed(8)
    x = torch.randn(3, 32, device=device)
    u = torch.tensor([0.1, 0.5, 0.9], device=device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sm = tinyops.softmax(x)
        vals, idx = tinyops.top_k(x, 4)
        tp = tinyops.top_p_renorm_probs(sm, 0.7)
        samp = tinyops.sampling_from_logits(x, u, 0.8)
    x.copy_(torch.randn_like(x))
    g.replay()
    rsm = tinyops.softmax(x)
    rvals, ridx = tinyops.top_k(x, 4)
    rtp = tinyops.top_p_renorm_probs(rsm, 0.7)
    rsamp = tinyops.sampling_from_logits(x, u, 0.8)
    torch.testing.assert_close(sm, rsm, rtol=0, atol=0)
    torch.testing.assert_close(vals, rvals, rtol=0, atol=0)
    torch.testing.assert_close(idx, ridx, rtol=0, atol=0)
    torch.testing.assert_close(tp, rtp, rtol=0, atol=0)
    torch.testing.assert_close(samp, rsamp, rtol=0, atol=0)


@requires_cuda
def test_sampling_non_default_stream():
    device = "cuda:0"
    torch.manual_seed(9)
    x = torch.randn(3, 32, device=device, dtype=torch.bfloat16)
    u = torch.tensor([0.1, 0.5, 0.9], device=device)
    ref_sm = tinyops.softmax(x)
    ref_lsm = tinyops.log_softmax(x)
    ref_arg = tinyops.argmax(x)
    ref_v, ref_i = tinyops.top_k(x, 4)
    ref_tk = tinyops.top_k_renorm_probs(ref_sm, 4)
    ref_tp = tinyops.top_p_renorm_probs(ref_sm, 0.7)
    ref_mp = tinyops.min_p_renorm_prob(ref_sm, 0.1)
    ref_sp = tinyops.sampling_from_probs(ref_sm, u)
    ref_sl = tinyops.sampling_from_logits(x, u, 0.8)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        sm = tinyops.softmax(x, stream=s)
        lsm = tinyops.log_softmax(x, stream=s)
        arg = tinyops.argmax(x, stream=s)
        vals, idx = tinyops.top_k(x, 4, stream=s)
        tk = tinyops.top_k_renorm_probs(ref_sm, 4, stream=s)
        tp = tinyops.top_p_renorm_probs(ref_sm, 0.7, stream=s)
        mp = tinyops.min_p_renorm_prob(ref_sm, 0.1, stream=s)
        sp = tinyops.sampling_from_probs(ref_sm, u, stream=s)
        sl = tinyops.sampling_from_logits(x, u, 0.8, stream=s)
    torch.cuda.synchronize()
    torch.testing.assert_close(sm, ref_sm, rtol=0, atol=0)
    torch.testing.assert_close(lsm, ref_lsm, rtol=0, atol=0)
    torch.testing.assert_close(arg, ref_arg, rtol=0, atol=0)
    torch.testing.assert_close(vals, ref_v, rtol=0, atol=0)
    torch.testing.assert_close(idx, ref_i, rtol=0, atol=0)
    torch.testing.assert_close(tk, ref_tk, rtol=0, atol=0)
    torch.testing.assert_close(tp, ref_tp, rtol=0, atol=0)
    torch.testing.assert_close(mp, ref_mp, rtol=0, atol=0)
    torch.testing.assert_close(sp, ref_sp, rtol=0, atol=0)
    torch.testing.assert_close(sl, ref_sl, rtol=0, atol=0)
