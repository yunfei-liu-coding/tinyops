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


def _make_inputs(device, dtype, T=8, Hq=4, Hk=2, D=32, R=32, cache_size=16, cap=32, seed=0):
    torch.manual_seed(seed)
    q = torch.randn(T, Hq, D, device=device, dtype=dtype)
    k = torch.randn(T, Hk, D, device=device, dtype=dtype)
    v = torch.randn(T, Hk, D, device=device, dtype=dtype)
    cs = torch.rand(cap, R, device=device, dtype=torch.float32) * 2.0 - 1.0
    positions = torch.randint(0, cap, (T,), device=device, dtype=torch.int64)
    out_loc = torch.randperm(cache_size, device=device)[:T].to(torch.int64)
    k_cache = torch.randn(cache_size, Hk * D, device=device, dtype=dtype)
    v_cache = torch.randn(cache_size, Hk * D, device=device, dtype=dtype)
    return q, k, v, k_cache, v_cache, cs, positions, out_loc


def _ref(q, k, v, k_cache, v_cache, cs, positions, out_loc, neox=True, rope_dim=None):
    dtype = q.dtype
    D = q.shape[-1]
    R = rope_dim if rope_dim is not None else D
    half = R // 2
    cs_pos = cs[positions.long()][:, None, :]
    kc = k_cache.clone()
    vc = v_cache.clone()

    def rotate(x):
        xf = x.float()
        out = xf.clone()
        if neox:
            n1 = xf[..., :half]
            n2 = xf[..., half:R]
            out[..., :half] = n1 * cs_pos[..., :half] - n2 * cs_pos[..., half:R]
            out[..., half:R] = n2 * cs_pos[..., :half] + n1 * cs_pos[..., half:R]
        else:
            n1 = xf[..., 0:R:2]
            n2 = xf[..., 1:R:2]
            out[..., 0:R:2] = n1 * cs_pos[..., :half] - n2 * cs_pos[..., half:R]
            out[..., 1:R:2] = n2 * cs_pos[..., :half] + n1 * cs_pos[..., half:R]
        return out.to(dtype)

    q_ref = rotate(q)
    k_ref = rotate(k)
    kc[out_loc] = k_ref.reshape(k_ref.shape[0], -1)
    vc[out_loc] = v.reshape(v.shape[0], -1)
    return q_ref, k_ref, kc, vc


def _call(inp, neox=True, rope_dim=None, stream=None):
    q, k, v, k_cache, v_cache, cs, positions, out_loc = inp
    tinyops.apply_rope_inplace_with_kvcache(
        q, k, v, k_cache, v_cache, cs, positions, out_loc, neox, rope_dim, stream=stream
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("neox", [True, False])
@pytest.mark.parametrize("T", [1, 8])
def test_rope_kvcache_basic(device, dtype, neox, T):
    inp = _make_inputs(device, dtype, T=T, seed=0)
    ref_q, ref_k, ref_kc, ref_vc = _ref(*inp, neox)
    _call(inp, neox, None)
    q, k, v, k_cache, v_cache, cs, positions, out_loc = inp
    assert q.dtype == dtype and q.shape == ref_q.shape
    torch.testing.assert_close(q, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(k, ref_k, **TOLERANCES[dtype])
    torch.testing.assert_close(k_cache, ref_kc, **TOLERANCES[dtype])
    torch.testing.assert_close(v_cache, ref_vc, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("rot", [16, 24])
def test_rope_kvcache_partial_rotary(device, dtype, rot):
    inp = _make_inputs(device, dtype, D=32, R=rot, seed=1)
    ref_q, ref_k, ref_kc, ref_vc = _ref(*inp, True, rot)
    _call(inp, True, rot)
    q, k, v, k_cache, v_cache, cs, positions, out_loc = inp
    torch.testing.assert_close(q, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(k, ref_k, **TOLERANCES[dtype])
    torch.testing.assert_close(k_cache, ref_kc, **TOLERANCES[dtype])
    torch.testing.assert_close(v_cache, ref_vc, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("hq,hk", [(8, 1), (4, 4)])
def test_rope_kvcache_head_configs(device, dtype, hq, hk):
    inp = _make_inputs(device, dtype, Hq=hq, Hk=hk, seed=2)
    ref_q, ref_k, ref_kc, ref_vc = _ref(*inp, True, None)
    _call(inp)
    q, k, v, k_cache, v_cache, cs, positions, out_loc = inp
    torch.testing.assert_close(q, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(k, ref_k, **TOLERANCES[dtype])
    torch.testing.assert_close(k_cache, ref_kc, **TOLERANCES[dtype])
    torch.testing.assert_close(v_cache, ref_vc, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_rope_kvcache_index_dtypes(device, dtype, idx_dtype):
    inp = list(_make_inputs(device, dtype, seed=3))
    inp[6] = inp[6].to(idx_dtype)
    inp[7] = inp[7].to(idx_dtype)
    inp = tuple(inp)
    ref_q, ref_k, ref_kc, ref_vc = _ref(*inp, True, None)
    _call(inp)
    q, k, v, k_cache, v_cache, cs, positions, out_loc = inp
    torch.testing.assert_close(q, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(k, ref_k, **TOLERANCES[dtype])
    torch.testing.assert_close(k_cache, ref_kc, **TOLERANCES[dtype])
    torch.testing.assert_close(v_cache, ref_vc, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("dim,rot", [(6, 6), (10, 4)])
def test_rope_kvcache_unaligned_head_dim(device, dtype, dim, rot):
    inp = _make_inputs(device, dtype, D=dim, R=rot, seed=4)
    ref_q, ref_k, ref_kc, ref_vc = _ref(*inp, True, rot)
    _call(inp, True, rot)
    q, k, v, k_cache, v_cache, cs, positions, out_loc = inp
    torch.testing.assert_close(q, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(k, ref_k, **TOLERANCES[dtype])
    torch.testing.assert_close(k_cache, ref_kc, **TOLERANCES[dtype])
    torch.testing.assert_close(v_cache, ref_vc, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_rope_kvcache_default_rope_dim(device, dtype):
    inp = _make_inputs(device, dtype, seed=5)
    ref_q, ref_k, ref_kc, ref_vc = _ref(*inp, True, None)
    _call(inp, True, None)
    q, k, v, k_cache, v_cache, cs, positions, out_loc = inp
    torch.testing.assert_close(q, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(k, ref_k, **TOLERANCES[dtype])
    torch.testing.assert_close(k_cache, ref_kc, **TOLERANCES[dtype])
    torch.testing.assert_close(v_cache, ref_vc, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_rope_kvcache_empty(device, dtype):
    T, Hq, Hk, D, cache_size, cap = 0, 2, 1, 8, 4, 8
    q = torch.empty(T, Hq, D, device=device, dtype=dtype)
    k = torch.empty(T, Hk, D, device=device, dtype=dtype)
    v = torch.empty(T, Hk, D, device=device, dtype=dtype)
    k_cache = torch.randn(cache_size, Hk * D, device=device, dtype=dtype)
    v_cache = torch.randn(cache_size, Hk * D, device=device, dtype=dtype)
    init_k, init_v = k_cache.clone(), v_cache.clone()
    cs = torch.rand(cap, D, device=device, dtype=torch.float32)
    positions = torch.empty(0, device=device, dtype=torch.int64)
    out_loc = torch.empty(0, device=device, dtype=torch.int64)
    tinyops.apply_rope_inplace_with_kvcache(
        q, k, v, k_cache, v_cache, cs, positions, out_loc
    )
    torch.testing.assert_close(k_cache, init_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, init_v, rtol=0, atol=0)


def test_rope_kvcache_double_cpu():
    inp = _make_inputs("cpu", torch.float64, seed=6)
    ref_q, ref_k, ref_kc, ref_vc = _ref(*inp, True, None)
    _call(inp)
    q, k, v, k_cache, v_cache, cs, positions, out_loc = inp
    assert q.dtype == torch.float64
    torch.testing.assert_close(q, ref_q, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k, ref_k, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k_cache, ref_kc, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v_cache, ref_vc, rtol=0, atol=0)


def test_rope_kvcache_validation():
    inp = _make_inputs("cpu", torch.float32, seed=7)
    q, k, v, k_cache, v_cache, cs, positions, out_loc = inp

    def call(q=q, k=k, v=v, kc=k_cache, vc=v_cache, cs=cs, pos=positions,
             loc=out_loc, neox=True, rot=32):
        tinyops.apply_rope_inplace_with_kvcache(
            q, k, v, kc, vc, cs, pos, loc, neox, rot
        )

    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(k=k.half())
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(v=v.half())
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(q=q.transpose(0, 1))
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(q=q[0])
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(v=v[:, :1])
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(k=k[:, :, :8], v=v[:, :, :8])
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(cs=cs.half())
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(cs=cs[0])
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(cs=cs[:, :16], rot=32)
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(rot=6)
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(rot=64)
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(pos=positions[:3])
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(pos=positions.float())
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(loc=out_loc[:3])
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(loc=out_loc.float())
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(kc=k_cache.half(), vc=v_cache.half())
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(kc=k_cache[0], vc=v_cache[0])
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(kc=k_cache[:, :8], vc=v_cache[:, :8])
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(kc=torch.randn(16, k_cache.shape[1] + 1), vc=torch.randn(16, k_cache.shape[1] + 1))
    with pytest.raises(RuntimeError, match="tinyops.apply_rope_inplace_with_kvcache"):
        call(kc=k_cache, vc=torch.randn(8, k_cache.shape[1]))


def test_rope_kvcache_cpu_bounds():
    inp = _make_inputs("cpu", torch.float32, seed=8)
    q, k, v, k_cache, v_cache, cs, positions, out_loc = inp

    def call(pos=positions, loc=out_loc):
        tinyops.apply_rope_inplace_with_kvcache(
            q, k, v, k_cache, v_cache, cs, pos, loc
        )

    bad_pos = positions.clone()
    bad_pos[0] = 100
    with pytest.raises(RuntimeError, match="position"):
        call(pos=bad_pos)
    bad_loc = out_loc.clone()
    bad_loc[0] = 99
    with pytest.raises(RuntimeError, match="out_loc"):
        call(loc=bad_loc)


@requires_cuda
def test_rope_kvcache_device_mismatch():
    inp = _make_inputs("cpu", torch.float32, seed=9)
    q, k, v, k_cache, v_cache, cs, positions, out_loc = inp
    with pytest.raises(RuntimeError, match="same device"):
        tinyops.apply_rope_inplace_with_kvcache(
            q.cuda(), k, v, k_cache, v_cache, cs, positions, out_loc
        )
    with pytest.raises(RuntimeError, match="float64"):
        tinyops.apply_rope_inplace_with_kvcache(
            q.cuda().double(), k.cuda().double(), v.cuda().double(),
            k_cache.cuda().double(), v_cache.cuda().double(), cs.cuda(),
            positions.cuda(), out_loc.cuda(),
        )


@requires_cuda
def test_rope_kvcache_cuda_graph():
    device = "cuda:0"
    inp = _make_inputs(device, torch.bfloat16, seed=10)
    q, k, v, k_cache, v_cache, cs, positions, out_loc = inp
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        tinyops.apply_rope_inplace_with_kvcache(
            q, k, v, k_cache, v_cache, cs, positions, out_loc
        )
    torch.manual_seed(11)
    q.copy_(torch.randn_like(q))
    k.copy_(torch.randn_like(k))
    v.copy_(torch.randn_like(v))
    positions.copy_(torch.randint(0, 32, positions.shape, device=device, dtype=torch.int64))
    ref_q, ref_k, ref_kc, ref_vc = _ref(
        q, k, v, k_cache.clone(), v_cache.clone(), cs, positions, out_loc
    )
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(q, ref_q, **TOLERANCES[torch.bfloat16])
    torch.testing.assert_close(k, ref_k, **TOLERANCES[torch.bfloat16])
    torch.testing.assert_close(k_cache, ref_kc, **TOLERANCES[torch.bfloat16])
    torch.testing.assert_close(v_cache, ref_vc, rtol=0, atol=0)


@requires_cuda
def test_rope_kvcache_non_default_stream():
    device = "cuda:0"
    inp = _make_inputs(device, torch.bfloat16, seed=12)
    q, k, v, k_cache, v_cache, cs, positions, out_loc = inp
    init_k, init_v = k_cache.clone(), v_cache.clone()
    ref_q, ref_k, ref_kc, ref_vc = _ref(
        q.clone(), k.clone(), v, init_k, init_v, cs, positions, out_loc
    )
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        tinyops.apply_rope_inplace_with_kvcache(
            q, k, v, k_cache, v_cache, cs, positions, out_loc, stream=s
        )
    torch.cuda.synchronize()
    torch.testing.assert_close(q, ref_q, rtol=0, atol=0)
    torch.testing.assert_close(k, ref_k, rtol=0, atol=0)
    torch.testing.assert_close(k_cache, ref_kc, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, ref_vc, rtol=0, atol=0)
