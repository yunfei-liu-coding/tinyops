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


def _ref_add_rmsnorm(x, residual, weight, eps):
    dtype = x.dtype
    s = x.float() + residual.float()
    res_out = s.to(dtype)
    inv = torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = (s * inv * weight.float()).to(dtype)
    return normed, res_out


def _ref_qk_norm_rope(q, k, qw, kw, cs, positions, eps, neox, rot):
    dtype = q.dtype
    tokens, hq, dim = q.shape
    hk = k.shape[1]
    half = rot // 2
    cs_pos = cs[positions.long()]  # (T, rot)
    cs_pair = cs_pos[:, None, :]  # broadcast over heads

    def norm_rope(x, w):
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = (xf * inv * w.float()).to(dtype).float()
        out = normed.clone()
        if neox:
            n1 = normed[..., :half]
            n2 = normed[..., half:rot]
            out[..., :half] = n1 * cs_pair[..., :half] - n2 * cs_pair[..., half:rot]
            out[..., half:rot] = n2 * cs_pair[..., :half] + n1 * cs_pair[..., half:rot]
        else:
            n1 = normed[..., 0:rot:2]
            n2 = normed[..., 1:rot:2]
            out[..., 0:rot:2] = n1 * cs_pair[..., :half] - n2 * cs_pair[..., half:rot]
            out[..., 1:rot:2] = n2 * cs_pair[..., :half] + n1 * cs_pair[..., half:rot]
        return out.to(dtype)

    q_out = norm_rope(q, qw)
    k_out = norm_rope(k, kw)
    assert q_out.shape == (tokens, hq, dim)
    assert k_out.shape == (tokens, hk, dim)
    return q_out, k_out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(4, 32), (2, 3, 64), (7, 17)])
def test_fused_add_rmsnorm(device, dtype, shape):
    torch.manual_seed(0)
    x = torch.randn(*shape, device=device, dtype=dtype)
    r = torch.randn(*shape, device=device, dtype=dtype)
    w = torch.randn(shape[-1], device=device, dtype=dtype)
    normed, res_out = tinyops.fused_add_rmsnorm(x, r, w, 1e-6)
    ref_normed, ref_res = _ref_add_rmsnorm(x, r, w, 1e-6)
    assert normed.shape == x.shape and normed.dtype == dtype
    assert res_out.shape == x.shape and res_out.dtype == dtype
    torch.testing.assert_close(res_out, ref_res, **TOLERANCES[dtype])
    torch.testing.assert_close(normed, ref_normed, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("neox", [True, False])
@pytest.mark.parametrize("rot", [16, 32])
def test_fused_qk_norm_rope(device, dtype, neox, rot):
    torch.manual_seed(1)
    tokens, hq, hk, dim, cap = 5, 4, 2, 32, 16
    q = torch.randn(tokens, hq, dim, device=device, dtype=dtype)
    k = torch.randn(tokens, hk, dim, device=device, dtype=dtype)
    qw = torch.randn(dim, device=device, dtype=dtype)
    kw = torch.randn(dim, device=device, dtype=dtype)
    cs = torch.randn(cap, rot, device=device)
    positions = torch.randint(0, cap, (tokens,), device=device, dtype=torch.int64)
    q_out, k_out = tinyops.fused_qk_norm_rope(
        q, k, qw, kw, cs, positions, 1e-6, neox, rot
    )
    ref_q, ref_k = _ref_qk_norm_rope(q, k, qw, kw, cs, positions, 1e-6, neox, rot)
    assert q_out.dtype == dtype and k_out.dtype == dtype
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(k_out, ref_k, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
def test_fused_qk_norm_rope_default_rotary_dim(device, pos_dtype):
    torch.manual_seed(2)
    tokens, hq, hk, dim = 3, 2, 1, 32
    q = torch.randn(tokens, hq, dim, device=device, dtype=torch.float32)
    k = torch.randn(tokens, hk, dim, device=device, dtype=torch.float32)
    qw = torch.randn(dim, device=device, dtype=torch.float32)
    kw = torch.randn(dim, device=device, dtype=torch.float32)
    cs = torch.randn(8, dim, device=device)
    positions = torch.randint(0, 8, (tokens,), device=device, dtype=pos_dtype)
    q_out, k_out = tinyops.fused_qk_norm_rope(q, k, qw, kw, cs, positions, 1e-6)
    ref_q, ref_k = _ref_qk_norm_rope(q, k, qw, kw, cs, positions, 1e-6, True, dim)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[torch.float32])
    torch.testing.assert_close(k_out, ref_k, **TOLERANCES[torch.float32])


def test_fused_add_rmsnorm_double_cpu():
    torch.manual_seed(3)
    x = torch.randn(4, 16, dtype=torch.float64)
    r = torch.randn(4, 16, dtype=torch.float64)
    w = torch.randn(16, dtype=torch.float64)
    normed, res_out = tinyops.fused_add_rmsnorm(x, r, w, 1e-6)
    ref_normed, ref_res = _ref_add_rmsnorm(x, r, w, 1e-6)
    # The CPU path accumulates in fp32 even for float64 inputs (matching the
    # fp32 CUDA intermediate), so only fp32-level accuracy is expected here.
    torch.testing.assert_close(res_out, ref_res, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(normed, ref_normed, rtol=1e-6, atol=1e-6)


def test_fused_norm_empty():
    x = torch.empty(0, 16)
    r = torch.empty(0, 16)
    w = torch.randn(16)
    normed, res_out = tinyops.fused_add_rmsnorm(x, r, w, 1e-6)
    assert normed.shape == (0, 16) and res_out.shape == (0, 16)
    q = torch.empty(0, 2, 16)
    k = torch.empty(0, 1, 16)
    qw = torch.randn(16)
    kw = torch.randn(16)
    cs = torch.randn(4, 8)
    pos = torch.empty(0, dtype=torch.int64)
    qo, ko = tinyops.fused_qk_norm_rope(q, k, qw, kw, cs, pos, 1e-6, True, 8)
    assert qo.shape == q.shape and ko.shape == k.shape


def test_fused_norm_validation():
    x = torch.randn(2, 8)
    r = torch.randn(2, 8)
    w = torch.randn(8)
    with pytest.raises(RuntimeError, match="tinyops.fused_add_rmsnorm"):
        tinyops.fused_add_rmsnorm(x, r[:, :4], w, 1e-6)
    with pytest.raises(RuntimeError, match="tinyops.fused_add_rmsnorm"):
        tinyops.fused_add_rmsnorm(x, r.half(), w, 1e-6)
    with pytest.raises(RuntimeError, match="tinyops.fused_add_rmsnorm"):
        tinyops.fused_add_rmsnorm(x, r, w[:4], 1e-6)
    with pytest.raises(RuntimeError, match="tinyops.fused_add_rmsnorm"):
        tinyops.fused_add_rmsnorm(x, r, w, -1e-6)
    with pytest.raises(RuntimeError, match="tinyops.fused_add_rmsnorm"):
        tinyops.fused_add_rmsnorm(x.t(), r.t(), w, 1e-6)

    q = torch.randn(3, 2, 16)
    k = torch.randn(3, 1, 16)
    qw = torch.randn(16)
    kw = torch.randn(16)
    cs = torch.randn(8, 8)
    pos = torch.zeros(3, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope"):
        tinyops.fused_qk_norm_rope(q, k[:, :, :8], qw, kw, cs, pos, 1e-6, True, 8)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope"):
        tinyops.fused_qk_norm_rope(q, k, qw, kw, cs, pos, 1e-6, True, 6)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope"):
        tinyops.fused_qk_norm_rope(q, k, qw, kw, cs, pos, 1e-6, True, 32)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope"):
        tinyops.fused_qk_norm_rope(q, k, qw, kw, cs, pos[:2], 1e-6, True, 8)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope"):
        tinyops.fused_qk_norm_rope(q, k, qw, kw, cs, pos.float(), 1e-6, True, 8)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope"):
        tinyops.fused_qk_norm_rope(q, k, qw, kw, cs, pos, 1e-6, True, 16)


@requires_cuda
def test_fused_norm_cuda_graph():
    device = "cuda:0"
    torch.manual_seed(4)
    x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
    r = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
    w = torch.randn(32, device=device, dtype=torch.bfloat16)
    q = torch.randn(4, 2, 32, device=device, dtype=torch.bfloat16)
    k = torch.randn(4, 1, 32, device=device, dtype=torch.bfloat16)
    qw = torch.randn(32, device=device, dtype=torch.bfloat16)
    kw = torch.randn(32, device=device, dtype=torch.bfloat16)
    cs = torch.randn(16, 32, device=device)
    pos = torch.randint(0, 16, (4,), device=device, dtype=torch.int64)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        normed, res_out = tinyops.fused_add_rmsnorm(x, r, w, 1e-6)
        q_out, k_out = tinyops.fused_qk_norm_rope(q, k, qw, kw, cs, pos, 1e-6)
    x.copy_(torch.randn_like(x))
    r.copy_(torch.randn_like(r))
    q.copy_(torch.randn_like(q))
    k.copy_(torch.randn_like(k))
    pos.copy_(torch.randint(0, 16, (4,), device=device, dtype=torch.int64))
    g.replay()
    rn, rr = tinyops.fused_add_rmsnorm(x, r, w, 1e-6)
    rq, rk = tinyops.fused_qk_norm_rope(q, k, qw, kw, cs, pos, 1e-6)
    torch.testing.assert_close(normed, rn, rtol=0, atol=0)
    torch.testing.assert_close(res_out, rr, rtol=0, atol=0)
    torch.testing.assert_close(q_out, rq, rtol=0, atol=0)
    torch.testing.assert_close(k_out, rk, rtol=0, atol=0)


@requires_cuda
def test_fused_norm_non_default_stream():
    device = "cuda:0"
    torch.manual_seed(5)
    x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
    r = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
    w = torch.randn(32, device=device, dtype=torch.bfloat16)
    q = torch.randn(4, 2, 32, device=device, dtype=torch.bfloat16)
    k = torch.randn(4, 1, 32, device=device, dtype=torch.bfloat16)
    qw = torch.randn(32, device=device, dtype=torch.bfloat16)
    kw = torch.randn(32, device=device, dtype=torch.bfloat16)
    cs = torch.randn(16, 32, device=device)
    pos = torch.randint(0, 16, (4,), device=device, dtype=torch.int64)
    ref_n, ref_r = tinyops.fused_add_rmsnorm(x, r, w, 1e-6)
    ref_q, ref_k = tinyops.fused_qk_norm_rope(q, k, qw, kw, cs, pos, 1e-6)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        n, ro = tinyops.fused_add_rmsnorm(x, r, w, 1e-6, stream=s)
        qo, ko = tinyops.fused_qk_norm_rope(q, k, qw, kw, cs, pos, 1e-6, stream=s)
    torch.cuda.synchronize()
    torch.testing.assert_close(n, ref_n, rtol=0, atol=0)
    torch.testing.assert_close(ro, ref_r, rtol=0, atol=0)
    torch.testing.assert_close(qo, ref_q, rtol=0, atol=0)
    torch.testing.assert_close(ko, ref_k, rtol=0, atol=0)


# --------------------------------------------------------------------------- #
# fused_rmsnorm_silu / rmsnorm_sigmoid_gate / gated_residual_rmsnorm
# --------------------------------------------------------------------------- #
def _ref_fused_rmsnorm_silu(x, weight, eps):
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = xf * inv * weight.float()
    return (normed * torch.sigmoid(normed)).to(x.dtype)


def _ref_rmsnorm_sigmoid_gate(x, gate, eps):
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * torch.sigmoid(gate.float())).to(x.dtype)


def _ref_gated_residual_rmsnorm(branch, residual, weight, alpha, beta, eps, gain_center):
    v = branch.float()
    if weight is not None:
        v = v * (weight.float() + gain_center)
    inv = torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (alpha * residual.float() + beta * (v * inv)).to(residual.dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(4, 32), (2, 3, 64), (7, 17)])
def test_fused_rmsnorm_silu(device, dtype, shape):
    torch.manual_seed(20)
    x = torch.randn(*shape, device=device, dtype=dtype)
    w = torch.randn(shape[-1], device=device, dtype=dtype)
    y = tinyops.fused_rmsnorm_silu(x, w, 1e-6)
    ref = _ref_fused_rmsnorm_silu(x, w, 1e-6)
    assert y.shape == x.shape and y.dtype == dtype and y.device == x.device
    torch.testing.assert_close(y, ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(4, 32), (2, 3, 64), (7, 17)])
def test_rmsnorm_sigmoid_gate(device, dtype, shape):
    torch.manual_seed(21)
    x = torch.randn(*shape, device=device, dtype=dtype)
    gate = torch.randn(*shape, device=device, dtype=dtype)
    y = tinyops.rmsnorm_sigmoid_gate(x, gate, 1e-5)
    ref = _ref_rmsnorm_sigmoid_gate(x, gate, 1e-5)
    assert y.shape == x.shape and y.dtype == dtype and y.device == x.device
    torch.testing.assert_close(y, ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "branch_dtype,residual_dtype",
    [
        (torch.float32, torch.float32),
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("shape", [(4, 32), (2, 3, 64)])
def test_gated_residual_rmsnorm(device, branch_dtype, residual_dtype, shape):
    torch.manual_seed(22)
    branch = torch.randn(*shape, device=device, dtype=branch_dtype)
    residual = torch.randn(*shape, device=device, dtype=residual_dtype)
    weight = torch.randn(shape[-1], device=device, dtype=branch_dtype)
    alpha = torch.randn(shape[-1], device=device, dtype=torch.float32)
    beta = torch.randn(shape[-1], device=device, dtype=torch.float32)
    for w, gc in [(None, 0.0), (weight, 1.0), (weight, 0.0)]:
        y = tinyops.gated_residual_rmsnorm(branch, residual, w, alpha, beta, 1e-6, gc)
        ref = _ref_gated_residual_rmsnorm(branch, residual, w, alpha, beta, 1e-6, gc)
        assert y.shape == branch.shape and y.dtype == residual_dtype and y.device == branch.device
        tol = TOLERANCES[torch.float32 if residual_dtype == torch.float32 else residual_dtype]
        torch.testing.assert_close(y, ref, **tol)


def test_fused_norm_ext_double_and_empty():
    torch.manual_seed(23)
    x = torch.randn(3, 16, dtype=torch.float64)
    w = torch.randn(16, dtype=torch.float64)
    y = tinyops.fused_rmsnorm_silu(x, w, 1e-6)
    ref = _ref_fused_rmsnorm_silu(x, w, 1e-6)
    torch.testing.assert_close(y, ref, rtol=1e-6, atol=1e-6)
    g = torch.randn(3, 16, dtype=torch.float64)
    y2 = tinyops.rmsnorm_sigmoid_gate(x, g, 1e-5)
    ref2 = _ref_rmsnorm_sigmoid_gate(x, g, 1e-5)
    torch.testing.assert_close(y2, ref2, rtol=1e-6, atol=1e-6)

    ex = torch.empty(0, 16)
    ew = torch.randn(16)
    assert tinyops.fused_rmsnorm_silu(ex, ew).shape == (0, 16)
    assert tinyops.rmsnorm_sigmoid_gate(ex, ex).shape == (0, 16)
    alpha = torch.randn(16)
    beta = torch.randn(16)
    assert tinyops.gated_residual_rmsnorm(ex, ex, None, alpha, beta).shape == (0, 16)


def test_fused_norm_ext_validation():
    x = torch.randn(2, 8)
    w = torch.randn(8)
    with pytest.raises(RuntimeError, match="tinyops.fused_rmsnorm_silu"):
        tinyops.fused_rmsnorm_silu(x, w[:4], 1e-6)
    with pytest.raises(RuntimeError, match="tinyops.fused_rmsnorm_silu"):
        tinyops.fused_rmsnorm_silu(x.t(), w, 1e-6)
    with pytest.raises(RuntimeError, match="tinyops.fused_rmsnorm_silu"):
        tinyops.fused_rmsnorm_silu(x, w, -1.0)
    with pytest.raises(RuntimeError, match="tinyops.rmsnorm_sigmoid_gate"):
        tinyops.rmsnorm_sigmoid_gate(x, torch.randn(2, 4), 1e-5)
    with pytest.raises(RuntimeError, match="tinyops.rmsnorm_sigmoid_gate"):
        tinyops.rmsnorm_sigmoid_gate(x, x.half(), 1e-5)

    alpha = torch.randn(8)
    beta = torch.randn(8)
    with pytest.raises(RuntimeError, match="tinyops.gated_residual_rmsnorm"):
        tinyops.gated_residual_rmsnorm(x, x[:, :4], None, alpha, beta)
    with pytest.raises(RuntimeError, match="tinyops.gated_residual_rmsnorm"):
        tinyops.gated_residual_rmsnorm(x, x, w, alpha.half(), beta)
    with pytest.raises(RuntimeError, match="tinyops.gated_residual_rmsnorm"):
        tinyops.gated_residual_rmsnorm(x, x, w, alpha, beta[:4])
    with pytest.raises(RuntimeError, match="tinyops.gated_residual_rmsnorm"):
        tinyops.gated_residual_rmsnorm(x, x, w.half(), alpha, beta)


@requires_cuda
def test_fused_norm_ext_cuda_graph_and_stream():
    device = "cuda:0"
    torch.manual_seed(24)
    x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
    w = torch.randn(32, device=device, dtype=torch.bfloat16)
    gate = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
    branch = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
    residual = torch.randn(4, 32, device=device, dtype=torch.float32)
    alpha = torch.randn(32, device=device)
    beta = torch.randn(32, device=device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y1 = tinyops.fused_rmsnorm_silu(x, w, 1e-6)
        y2 = tinyops.rmsnorm_sigmoid_gate(x, gate, 1e-5)
        y3 = tinyops.gated_residual_rmsnorm(branch, residual, w, alpha, beta, 1e-6, 1.0)
    x.copy_(torch.randn_like(x))
    branch.copy_(torch.randn_like(branch))
    residual.copy_(torch.randn_like(residual))
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y1, tinyops.fused_rmsnorm_silu(x, w, 1e-6), rtol=0, atol=0)
    torch.testing.assert_close(y2, tinyops.rmsnorm_sigmoid_gate(x, gate, 1e-5), rtol=0, atol=0)
    torch.testing.assert_close(
        y3, tinyops.gated_residual_rmsnorm(branch, residual, w, alpha, beta, 1e-6, 1.0),
        rtol=0, atol=0,
    )
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        s1 = tinyops.fused_rmsnorm_silu(x, w, 1e-6, stream=s)
        s2 = tinyops.rmsnorm_sigmoid_gate(x, gate, 1e-5, stream=s)
        s3 = tinyops.gated_residual_rmsnorm(branch, residual, w, alpha, beta, 1e-6, 1.0, stream=s)
    torch.cuda.synchronize()
    torch.testing.assert_close(s1, y1, rtol=0, atol=0)
    torch.testing.assert_close(s2, y2, rtol=0, atol=0)
    torch.testing.assert_close(s3, y3, rtol=0, atol=0)
