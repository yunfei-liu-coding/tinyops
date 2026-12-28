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


def _make_inputs(device, dtype, layout="NHD", T=12, Hq=4, Hk=2, D=32, R=32,
                 page_size=4, batch=3, pos_offset=0, seed=0):
    torch.manual_seed(seed)
    counts = [T // batch + (1 if i < T % batch else 0) for i in range(batch)]
    pages_per_req = [max(1, (pos_offset + c + page_size - 1) // page_size) for c in counts]
    num_pages = sum(pages_per_req) + 3
    kv_indptr_list = [0]
    for p in pages_per_req:
        kv_indptr_list.append(kv_indptr_list[-1] + p)
    used = kv_indptr_list[-1]
    kv_indices = torch.randperm(num_pages, device=device)[:used].to(torch.int32)
    kv_indptr = torch.tensor(kv_indptr_list, device=device, dtype=torch.int32)
    kv_last = torch.tensor(
        [pos_offset + c - (p - 1) * page_size for c, p in zip(counts, pages_per_req)],
        device=device, dtype=torch.int32,
    )
    batch_list, pos_list = [], []
    for b, c in enumerate(counts):
        for j in range(c):
            batch_list.append(b)
            pos_list.append(pos_offset + j)
    batch_indices = torch.tensor(batch_list, device=device, dtype=torch.int32)
    positions = torch.tensor(pos_list, device=device, dtype=torch.int32)
    cap = pos_offset + max(counts) + 2
    q = torch.randn(T, Hq, D, device=device, dtype=dtype)
    k = torch.randn(T, Hk, D, device=device, dtype=dtype)
    v = torch.randn(T, Hk, D, device=device, dtype=dtype)
    qw = torch.randn(D, device=device, dtype=dtype)
    kw = torch.randn(D, device=device, dtype=dtype)
    cs = torch.rand(cap, R, device=device, dtype=torch.float32) * 2.0 - 1.0
    if layout == "NHD":
        cache_shape = (num_pages, page_size, Hk, D)
    else:
        cache_shape = (num_pages, Hk, page_size, D)
    k_cache = torch.randn(*cache_shape, device=device, dtype=dtype)
    v_cache = torch.randn(*cache_shape, device=device, dtype=dtype)
    return (q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache,
            kv_indices, kv_indptr, kv_last)


def _ref(q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache,
         kv_indices, kv_indptr, layout, eps=1e-6, neox=True, rotary_dim=None):
    dtype = q.dtype
    D = q.shape[-1]
    R = rotary_dim if rotary_dim is not None else D
    half = R // 2
    kc = k_cache.clone()
    vc = v_cache.clone()
    page_size = kc.shape[1] if layout == "NHD" else kc.shape[2]
    cs_pos = cs[positions.long()][:, None, :]

    def norm_rope(x, w):
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = (xf * inv * w.float()).to(dtype).float()
        out = normed.clone()
        if neox:
            n1 = normed[..., :half]
            n2 = normed[..., half:R]
            out[..., :half] = n1 * cs_pos[..., :half] - n2 * cs_pos[..., half:R]
            out[..., half:R] = n2 * cs_pos[..., :half] + n1 * cs_pos[..., half:R]
        else:
            n1 = normed[..., 0:R:2]
            n2 = normed[..., 1:R:2]
            out[..., 0:R:2] = n1 * cs_pos[..., :half] - n2 * cs_pos[..., half:R]
            out[..., 1:R:2] = n2 * cs_pos[..., :half] + n1 * cs_pos[..., half:R]
        return out.to(dtype)

    q_out = norm_rope(q, qw)
    k_rot = norm_rope(k, kw)
    for i in range(q.shape[0]):
        b = int(batch_indices[i])
        pos = int(positions[i])
        phys = int(kv_indices[int(kv_indptr[b]) + pos // page_size])
        entry = pos % page_size
        if layout == "NHD":
            kc[phys, entry] = k_rot[i]
            vc[phys, entry] = v[i]
        else:
            kc[phys, :, entry] = k_rot[i]
            vc[phys, :, entry] = v[i]
    return q_out, kc, vc


def _call(inp, eps=1e-6, neox=True, rotary_dim=None, layout="NHD", stream=None):
    q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache, kv_indices, kv_indptr, kv_last = inp
    return tinyops.fused_qk_norm_rope_append_paged_kv_cache(
        q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache,
        kv_indices, kv_indptr, kv_last, eps, neox, rotary_dim, layout, stream=stream,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("neox", [True, False])
def test_fused_qk_rope_append_basic(device, dtype, layout, neox):
    inp = _make_inputs(device, dtype, layout=layout)
    ref_q, ref_kc, ref_vc = _ref(
        *inp[:8], inp[8], inp[9], inp[10], inp[11], layout, 1e-6, neox
    )
    q_out = _call(inp, 1e-6, neox, None, layout)
    assert q_out.shape == inp[0].shape and q_out.dtype == dtype and q_out.device == inp[0].device
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(inp[8], ref_kc, **TOLERANCES[dtype])
    torch.testing.assert_close(inp[9], ref_vc, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("rot", [16, 32])
def test_fused_qk_rope_append_partial_rotary(device, dtype, rot):
    inp = _make_inputs(device, dtype, R=rot, seed=1)
    ref_q, ref_kc, ref_vc = _ref(
        *inp[:8], inp[8], inp[9], inp[10], inp[11], "NHD", 1e-6, True, rot
    )
    q_out = _call(inp, 1e-6, True, rot, "NHD")
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(inp[8], ref_kc, **TOLERANCES[dtype])
    torch.testing.assert_close(inp[9], ref_vc, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_fused_qk_rope_append_pos_offset(device, dtype):
    inp = _make_inputs(device, dtype, pos_offset=3, seed=2)
    ref_q, ref_kc, ref_vc = _ref(
        *inp[:8], inp[8], inp[9], inp[10], inp[11], "NHD", 1e-6, True
    )
    q_out = _call(inp)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(inp[8], ref_kc, **TOLERANCES[dtype])
    torch.testing.assert_close(inp[9], ref_vc, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_fused_qk_rope_append_index_dtypes(device, dtype, idx_dtype):
    inp = list(_make_inputs(device, dtype, seed=3))
    for i in (6, 7, 10, 11, 12):
        inp[i] = inp[i].to(idx_dtype)
    inp = tuple(inp)
    ref_q, ref_kc, ref_vc = _ref(
        *inp[:8], inp[8], inp[9], inp[10], inp[11], "NHD", 1e-6, True
    )
    q_out = _call(inp)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(inp[8], ref_kc, **TOLERANCES[dtype])
    torch.testing.assert_close(inp[9], ref_vc, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("layout_int", [0, 1])
def test_fused_qk_rope_append_layout_int(device, dtype, layout_int):
    layout = "NHD" if layout_int == 0 else "HND"
    inp = _make_inputs(device, dtype, layout=layout, seed=4)
    ref_q, ref_kc, ref_vc = _ref(
        *inp[:8], inp[8], inp[9], inp[10], inp[11], layout, 1e-6, True
    )
    q_out = _call(inp, layout=layout_int)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(inp[8], ref_kc, **TOLERANCES[dtype])
    torch.testing.assert_close(inp[9], ref_vc, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("dim,rot", [(6, 6), (10, 4)])
def test_fused_qk_rope_append_unaligned_head_dim(device, dtype, dim, rot):
    inp = _make_inputs(device, dtype, D=dim, R=rot, seed=5)
    ref_q, ref_kc, ref_vc = _ref(
        *inp[:8], inp[8], inp[9], inp[10], inp[11], "NHD", 1e-6, True, rot
    )
    q_out = _call(inp, 1e-6, True, rot)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(inp[8], ref_kc, **TOLERANCES[dtype])
    torch.testing.assert_close(inp[9], ref_vc, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("hq,hk", [(8, 1), (4, 4)])
def test_fused_qk_rope_append_head_configs(device, dtype, hq, hk):
    inp = _make_inputs(device, dtype, Hq=hq, Hk=hk, seed=6)
    ref_q, ref_kc, ref_vc = _ref(
        *inp[:8], inp[8], inp[9], inp[10], inp[11], "NHD", 1e-6, True
    )
    q_out = _call(inp)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(inp[8], ref_kc, **TOLERANCES[dtype])
    torch.testing.assert_close(inp[9], ref_vc, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_fused_qk_rope_append_default_rotary_dim(device, dtype):
    inp = _make_inputs(device, dtype, seed=7)
    ref_q, ref_kc, ref_vc = _ref(
        *inp[:8], inp[8], inp[9], inp[10], inp[11], "NHD", 1e-6, True
    )
    q_out = _call(inp, rotary_dim=None)
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(inp[8], ref_kc, **TOLERANCES[dtype])
    torch.testing.assert_close(inp[9], ref_vc, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_fused_qk_rope_append_empty(device, dtype):
    T, Hq, Hk, D, page_size = 0, 2, 1, 8, 4
    q = torch.empty(T, Hq, D, device=device, dtype=dtype)
    k = torch.empty(T, Hk, D, device=device, dtype=dtype)
    v = torch.empty(T, Hk, D, device=device, dtype=dtype)
    qw = torch.randn(D, device=device, dtype=dtype)
    kw = torch.randn(D, device=device, dtype=dtype)
    cs = torch.rand(4, D, device=device, dtype=torch.float32)
    positions = torch.empty(0, device=device, dtype=torch.int32)
    batch_indices = torch.empty(0, device=device, dtype=torch.int32)
    k_cache = torch.randn(3, page_size, Hk, D, device=device, dtype=dtype)
    v_cache = torch.randn(3, page_size, Hk, D, device=device, dtype=dtype)
    init_k, init_v = k_cache.clone(), v_cache.clone()
    kv_indices = torch.tensor([2, 0], device=device, dtype=torch.int32)
    kv_indptr = torch.tensor([0, 1, 2], device=device, dtype=torch.int32)
    kv_last = torch.zeros(2, device=device, dtype=torch.int32)
    q_out = tinyops.fused_qk_norm_rope_append_paged_kv_cache(
        q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache,
        kv_indices, kv_indptr, kv_last,
    )
    assert q_out.shape == q.shape and q_out.dtype == dtype
    torch.testing.assert_close(k_cache, init_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, init_v, rtol=0, atol=0)


def test_fused_qk_rope_append_double_cpu():
    inp = _make_inputs("cpu", torch.float64, seed=8)
    ref_q, ref_kc, ref_vc = _ref(
        *inp[:8], inp[8], inp[9], inp[10], inp[11], "NHD", 1e-6, True
    )
    q_out = _call(inp)
    assert q_out.dtype == torch.float64
    torch.testing.assert_close(q_out, ref_q, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(inp[8], ref_kc, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(inp[9], ref_vc, rtol=0, atol=0)


def test_fused_qk_rope_append_validation():
    inp = _make_inputs("cpu", torch.float32, seed=9)
    q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache, kv_indices, kv_indptr, kv_last = inp

    def call(q=q, k=k, v=v, qw=qw, kw=kw, cs=cs, pos=positions, b=batch_indices,
             kc=k_cache, vc=v_cache, ki=kv_indices, kp=kv_indptr, kl=kv_last,
             eps=1e-6, neox=True, rot=32, layout="NHD"):
        tinyops.fused_qk_norm_rope_append_paged_kv_cache(
            q, k, v, qw, kw, cs, pos, b, kc, vc, ki, kp, kl, eps, neox, rot, layout
        )

    with pytest.raises(ValueError, match="kv_layout"):
        call(layout="XYZ")
    with pytest.raises(TypeError, match="kv_layout"):
        call(layout=1.5)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(layout=2)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(k=k.half())
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(v=v.half())
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(kc=k_cache.half())
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(vc=v_cache.half())
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(q=q.transpose(0, 1))
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(q=q[0])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(v=v[:, :1])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(k=k[:, :, :8], v=v[:, :, :8])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(qw=qw[:8])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(kw=kw.half())
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(cs=cs.half())
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(cs=cs[0])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(rot=6)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(rot=64)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(cs=cs[:, :16], rot=32)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(eps=-1e-6)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(pos=positions[:5])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(pos=positions.float())
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(b=batch_indices[:5])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(b=batch_indices.float())
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(ki=kv_indices.float())
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(kp=kv_indptr[:2])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(kc=k_cache[..., ::2], vc=v_cache[..., ::2])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(kc=k_cache, vc=torch.randn(k_cache.shape[0] + 1, *k_cache.shape[1:]))
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(kc=k_cache[:, :, :1], vc=v_cache[:, :, :1])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_norm_rope_append_paged_kv_cache"):
        call(kc=k_cache.transpose(1, 2), vc=v_cache.transpose(1, 2))


def test_fused_qk_rope_append_cpu_bounds():
    inp = _make_inputs("cpu", torch.float32, seed=10)
    q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache, kv_indices, kv_indptr, kv_last = inp

    def call(pos=positions, b=batch_indices, ki=kv_indices):
        tinyops.fused_qk_norm_rope_append_paged_kv_cache(
            q, k, v, qw, kw, cs, pos, b, k_cache, v_cache, ki, kv_indptr, kv_last
        )

    bad_b = batch_indices.clone()
    bad_b[0] = 5
    with pytest.raises(RuntimeError, match="batch index"):
        call(b=bad_b)
    bad_pos = positions.clone()
    bad_pos[0] = 100
    with pytest.raises(RuntimeError, match="page iterator"):
        call(pos=bad_pos)
    bad_ki = kv_indices.clone()
    bad_ki[0] = 99
    with pytest.raises(RuntimeError, match="physical page"):
        call(ki=bad_ki)


@requires_cuda
def test_fused_qk_rope_append_device_mismatch():
    inp = _make_inputs("cpu", torch.float32, seed=11)
    q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache, kv_indices, kv_indptr, kv_last = inp
    with pytest.raises(RuntimeError, match="same device"):
        tinyops.fused_qk_norm_rope_append_paged_kv_cache(
            q.cuda(), k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache,
            kv_indices, kv_indptr, kv_last,
        )
    with pytest.raises(RuntimeError, match="float64"):
        tinyops.fused_qk_norm_rope_append_paged_kv_cache(
            q.cuda().double(), k.cuda().double(), v.cuda().double(), qw.cuda().double(),
            kw.cuda().double(), cs.cuda(), positions.cuda(), batch_indices.cuda(),
            k_cache.cuda().double(), v_cache.cuda().double(), kv_indices.cuda(),
            kv_indptr.cuda(), kv_last.cuda(),
        )


@requires_cuda
def test_fused_qk_rope_append_cuda_graph():
    device = "cuda:0"
    inp = list(_make_inputs(device, torch.bfloat16, seed=12))
    q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache, kv_indices, kv_indptr, kv_last = inp
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        q_out = tinyops.fused_qk_norm_rope_append_paged_kv_cache(
            q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache,
            kv_indices, kv_indptr, kv_last,
        )
    torch.manual_seed(13)
    q.copy_(torch.randn_like(q))
    k.copy_(torch.randn_like(k))
    v.copy_(torch.randn_like(v))
    ref_q, ref_kc, ref_vc = _ref(
        q, k, v, qw, kw, cs, positions, batch_indices,
        k_cache.clone(), v_cache.clone(), kv_indices, kv_indptr, "NHD",
    )
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[torch.bfloat16])
    torch.testing.assert_close(k_cache, ref_kc, **TOLERANCES[torch.bfloat16])
    torch.testing.assert_close(v_cache, ref_vc, rtol=0, atol=0)


@requires_cuda
def test_fused_qk_rope_append_non_default_stream():
    device = "cuda:0"
    inp = _make_inputs(device, torch.bfloat16, seed=14)
    q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache, kv_indices, kv_indptr, kv_last = inp
    init_k, init_v = k_cache.clone(), v_cache.clone()
    ref_q, ref_kc, ref_vc = _ref(
        q, k, v, qw, kw, cs, positions, batch_indices, init_k, init_v,
        kv_indices, kv_indptr, "NHD",
    )
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        q_out = tinyops.fused_qk_norm_rope_append_paged_kv_cache(
            q, k, v, qw, kw, cs, positions, batch_indices, k_cache, v_cache,
            kv_indices, kv_indptr, kv_last, stream=s,
        )
    torch.cuda.synchronize()
    torch.testing.assert_close(q_out, ref_q, rtol=0, atol=0)
    torch.testing.assert_close(k_cache, ref_kc, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, ref_vc, rtol=0, atol=0)
