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
FP8_TOL = dict(rtol=0.125, atol=0.125)
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _make_inputs(device, dtype, cache_dtype=None, flash_layout=True, shuffle_value=False,
                 x=2, T=8, Hq=4, Hk=2, D=32, R=32, full_cos=False, block_size=4,
                 num_blocks=16, cap=32, seed=0, neg_slots=False, with_offs=False,
                 idx_dtype=torch.int64):
    torch.manual_seed(seed)
    if cache_dtype is None:
        cache_dtype = dtype
    cols = 2 * R if full_cos else R
    q = torch.randn(T, Hq, D, device=device, dtype=dtype)
    k = torch.randn(T, Hk, D, device=device, dtype=dtype)
    v = torch.randn(T, Hk, D, device=device, dtype=dtype)
    cs = torch.rand(cap, cols, device=device, dtype=torch.float32) * 2.0 - 1.0
    positions = torch.randint(0, cap, (T,), device=device, dtype=idx_dtype)
    offs = (torch.randint(0, 4, (T,), device=device, dtype=idx_dtype) if with_offs else None)
    if with_offs:
        positions = torch.randint(0, cap - 4, (T,), device=device, dtype=idx_dtype)
    num_slots = num_blocks * block_size
    perm = torch.randperm(num_slots, device=device)[:T].to(idx_dtype)
    if neg_slots and T >= 3:
        perm[0] = -1
        perm[2] = -7
    if flash_layout:
        k_shape = (num_blocks, block_size, Hk, D)
        v_shape = k_shape
    else:
        k_shape = (num_blocks, Hk, D // x, block_size, x)
        if shuffle_value:
            v_shape = (num_blocks, Hk, block_size // x, D, x)
        else:
            v_shape = (num_blocks, Hk, D, block_size)
    k_cache = torch.randn(*k_shape, device=device, dtype=torch.float32).to(cache_dtype)
    v_cache = torch.randn(*v_shape, device=device, dtype=torch.float32).to(cache_dtype)
    return (q, k, v, k_cache, v_cache, perm, positions, cs, offs)


def _ref(q, k, v, k_cache, v_cache, slot_mapping, positions, cos_sin, offs, k_scale=1.0,
         v_scale=1.0, neox=True, flash_layout=True, rotary_dim=None):
    dtype = q.dtype
    cache_dtype = k_cache.dtype
    D = q.shape[-1]
    R = rotary_dim if rotary_dim is not None else D
    half = R // 2
    cols = cos_sin.shape[-1]
    compact = cols == R
    pos = positions.long() + (offs.long() if offs is not None else 0)
    cs_pos = cos_sin[pos][:, None, :]

    def rotate(x):
        xf = x.float()
        out = xf.clone()
        if compact:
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
        else:
            c = cs_pos[..., :R]
            s = cs_pos[..., R:2 * R]
            idx1 = torch.arange(half, device=x.device) if neox else torch.arange(
                0, R, 2, device=x.device)
            idx2 = idx1 + half if neox else idx1 + 1
            x1 = xf[..., idx1]
            x2 = xf[..., idx2]
            out[..., idx1] = x1 * c[..., idx1] - x2 * s[..., idx1]
            out[..., idx2] = x2 * c[..., idx2] + x1 * s[..., idx2]
        return out.to(dtype)

    q_out = rotate(q)
    k_out = rotate(k)
    kc = k_cache.clone()
    vc = v_cache.clone()
    if k_scale == 1.0 and cache_dtype == dtype:
        k_store = k_out
    else:
        k_store = (k_out.float() / k_scale).to(cache_dtype)
    if v_scale == 1.0 and cache_dtype == dtype:
        v_store = v
    else:
        v_store = (v.float() / v_scale).to(cache_dtype)
    Hk = k.shape[1]
    T = q.shape[0]
    block_size = kc.shape[1] if flash_layout else kc.shape[3]
    for t in range(T):
        slot = int(slot_mapping[t])
        if slot < 0:
            continue
        block = slot // block_size
        entry = slot % block_size
        if flash_layout:
            kc[block, entry] = k_store[t]
            vc[block, entry] = v_store[t]
        else:
            x = kc.shape[4]
            kc[block, :, :, entry, :] = k_store[t].reshape(Hk, kc.shape[2], x)
            if vc.dim() == 4:
                vc[block, :, :, entry] = v_store[t]
            else:
                vc[block, :, entry // x, :, entry % x] = v_store[t]
    return q_out, k_out, kc, vc


def _call(inp, k_scale=1.0, v_scale=1.0, neox=True, flash_layout=True, rotary_dim=None,
          stream=None):
    q, k, v, k_cache, v_cache, slot, positions, cs, offs = inp
    return tinyops.fused_qk_rope_reshape_and_cache(
        q, k, v, k_cache, v_cache, slot, positions, cs, k_scale, v_scale, neox,
        flash_layout, rotary_dim, offs, stream=stream,
    )


def _check(inp, out, ref, dtype, cache_dtype, scale_v=1.0):
    q_out, k_out = out
    ref_q, ref_k, ref_kc, ref_vc = ref
    q, k, v, k_cache, v_cache, slot, positions, cs, offs = inp
    assert q_out.shape == q.shape and q_out.dtype == dtype
    assert k_out.shape == k.shape and k_out.dtype == dtype
    torch.testing.assert_close(q_out, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(k_out, ref_k, **TOLERANCES[dtype])
    cache_tol = FP8_TOL if cache_dtype == torch.float8_e4m3fn else TOLERANCES[dtype]
    torch.testing.assert_close(k_cache.float(), ref_kc.float(), **cache_tol)
    if scale_v == 1.0 and cache_dtype == dtype:
        torch.testing.assert_close(v_cache, ref_vc, rtol=0, atol=0)
    else:
        torch.testing.assert_close(v_cache.float(), ref_vc.float(), **cache_tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("neox", [True, False])
@pytest.mark.parametrize("T", [1, 8])
def test_rope_cache_basic_flash(device, dtype, neox, T):
    inp = _make_inputs(device, dtype, T=T, seed=0)
    ref = _ref(*inp, neox=neox)
    out = _call(inp, neox=neox)
    _check(inp, out, ref, dtype, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("neox", [True, False])
def test_rope_cache_nonflash_value4d(device, dtype, neox):
    inp = _make_inputs(device, dtype, flash_layout=False, shuffle_value=False, seed=1)
    ref = _ref(*inp, neox=neox, flash_layout=False)
    out = _call(inp, neox=neox, flash_layout=False)
    _check(inp, out, ref, dtype, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("neox", [True, False])
def test_rope_cache_nonflash_value_shuffle(device, dtype, neox):
    inp = _make_inputs(device, dtype, flash_layout=False, shuffle_value=True, seed=2)
    ref = _ref(*inp, neox=neox, flash_layout=False)
    out = _call(inp, neox=neox, flash_layout=False)
    _check(inp, out, ref, dtype, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("rot", [16, 24])
def test_rope_cache_partial_rotary(device, dtype, rot):
    inp = _make_inputs(device, dtype, R=rot, seed=3)
    ref = _ref(*inp, rotary_dim=rot)
    out = _call(inp, rotary_dim=rot)
    _check(inp, out, ref, dtype, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("neox", [True, False])
def test_rope_cache_full_cos_sin(device, dtype, neox):
    inp = _make_inputs(device, dtype, full_cos=True, seed=4)
    ref = _ref(*inp, neox=neox)
    out = _call(inp, neox=neox)
    _check(inp, out, ref, dtype, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("k_scale,v_scale", [(2.0, 0.5), (0.5, 2.0)])
def test_rope_cache_scales(device, dtype, k_scale, v_scale):
    inp = _make_inputs(device, dtype, seed=5)
    ref = _ref(*inp, k_scale=k_scale, v_scale=v_scale)
    out = _call(inp, k_scale=k_scale, v_scale=v_scale)
    _check(inp, out, ref, dtype, dtype, scale_v=v_scale)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("flash_layout", [True, False])
def test_rope_cache_fp8_cache(device, dtype, flash_layout):
    inp = _make_inputs(device, dtype, cache_dtype=torch.float8_e4m3fn,
                       flash_layout=flash_layout, seed=6)
    ref = _ref(*inp, k_scale=2.0, v_scale=0.5, flash_layout=flash_layout)
    out = _call(inp, k_scale=2.0, v_scale=0.5, flash_layout=flash_layout)
    _check(inp, out, ref, dtype, torch.float8_e4m3fn, scale_v=0.5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_rope_cache_negative_slots(device, dtype):
    inp = _make_inputs(device, dtype, neg_slots=True, seed=7)
    ref = _ref(*inp)
    out = _call(inp)
    _check(inp, out, ref, dtype, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_rope_cache_offs(device, dtype):
    inp = _make_inputs(device, dtype, with_offs=True, seed=8)
    ref = _ref(*inp)
    out = _call(inp)
    _check(inp, out, ref, dtype, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_rope_cache_index_dtypes(device, dtype, idx_dtype):
    inp = _make_inputs(device, dtype, with_offs=True, idx_dtype=idx_dtype, seed=9)
    ref = _ref(*inp)
    out = _call(inp)
    _check(inp, out, ref, dtype, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("hq,hk", [(8, 1), (4, 4)])
def test_rope_cache_head_configs(device, dtype, hq, hk):
    inp = _make_inputs(device, dtype, Hq=hq, Hk=hk, seed=10)
    ref = _ref(*inp)
    out = _call(inp)
    _check(inp, out, ref, dtype, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("dim,rot", [(6, 6), (10, 4)])
def test_rope_cache_unaligned_head_dim(device, dtype, dim, rot):
    inp = _make_inputs(device, dtype, D=dim, R=rot, seed=11)
    ref = _ref(*inp, rotary_dim=rot)
    out = _call(inp, rotary_dim=rot)
    _check(inp, out, ref, dtype, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_rope_cache_default_rotary_dim(device, dtype):
    inp = _make_inputs(device, dtype, seed=12)
    ref = _ref(*inp)
    out = _call(inp, rotary_dim=None)
    _check(inp, out, ref, dtype, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_rope_cache_empty(device, dtype):
    T, Hq, Hk, D, block_size, num_blocks, cap = 0, 2, 1, 8, 4, 3, 8
    q = torch.empty(T, Hq, D, device=device, dtype=dtype)
    k = torch.empty(T, Hk, D, device=device, dtype=dtype)
    v = torch.empty(T, Hk, D, device=device, dtype=dtype)
    k_cache = torch.randn(num_blocks, block_size, Hk, D, device=device, dtype=dtype)
    v_cache = torch.randn(num_blocks, block_size, Hk, D, device=device, dtype=dtype)
    init_k, init_v = k_cache.clone(), v_cache.clone()
    cs = torch.rand(cap, D, device=device, dtype=torch.float32)
    slot = torch.empty(0, device=device, dtype=torch.int64)
    positions = torch.empty(0, device=device, dtype=torch.int64)
    q_out, k_out = tinyops.fused_qk_rope_reshape_and_cache(
        q, k, v, k_cache, v_cache, slot, positions, cs
    )
    assert q_out.shape == q.shape and k_out.shape == k.shape
    torch.testing.assert_close(k_cache, init_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, init_v, rtol=0, atol=0)


def test_rope_cache_double_cpu():
    inp = _make_inputs("cpu", torch.float64, seed=13)
    ref = _ref(*inp)
    out = _call(inp)
    q_out, k_out = out
    ref_q, ref_k, ref_kc, ref_vc = ref
    assert q_out.dtype == torch.float64 and k_out.dtype == torch.float64
    torch.testing.assert_close(q_out, ref_q, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k_out, ref_k, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(inp[3], ref_kc, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(inp[4], ref_vc, rtol=0, atol=0)


def test_rope_cache_validation():
    inp = _make_inputs("cpu", torch.float32, seed=14)
    q, k, v, k_cache, v_cache, slot, positions, cs, _ = inp
    offs = torch.zeros(8, dtype=torch.int64)

    def call(q=q, k=k, v=v, kc=k_cache, vc=v_cache, slot=slot, pos=positions, cs=cs,
             k_scale=1.0, v_scale=1.0, neox=True, flash=True, rot=32, offs=offs):
        tinyops.fused_qk_rope_reshape_and_cache(
            q, k, v, kc, vc, slot, pos, cs, k_scale, v_scale, neox, flash, rot, offs
        )

    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(k=k.half())
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(v=v.half())
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(q=q.transpose(0, 1))
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(q=q[0])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(v=v[:, :1])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(k=k[:, :, :8], v=v[:, :, :8])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(cs=cs.half())
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(cs=cs[0])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(cs=cs[:, :12], rot=32)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(rot=6)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(rot=64)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(k_scale=0.0)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(v_scale=-1.0)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(slot=slot[:3])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(slot=slot.float())
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(pos=positions[:3])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(pos=positions.float())
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(offs=offs[:3])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(offs=offs.float())
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(kc=k_cache.half(), vc=v_cache.half())
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(kc=k_cache[..., ::2], vc=v_cache[..., ::2])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(kc=k_cache[0], vc=v_cache[0])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(kc=k_cache[:, :, :1], vc=v_cache[:, :, :1])
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(kc=k_cache, vc=torch.randn(8, 4, 2, 32))
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(flash=False)
    with pytest.raises(RuntimeError, match="tinyops.fused_qk_rope_reshape_and_cache"):
        call(kc=torch.randn(16, 2, 8, 4, 2), vc=torch.randn(16, 2, 32, 4), flash=False)


def test_rope_cache_cpu_bounds():
    inp = _make_inputs("cpu", torch.float32, seed=15)
    q, k, v, k_cache, v_cache, slot, positions, cs, offs = inp

    def call(slot=slot, pos=positions):
        tinyops.fused_qk_rope_reshape_and_cache(
            q, k, v, k_cache, v_cache, slot, pos, cs
        )

    bad_pos = positions.clone()
    bad_pos[0] = 100
    with pytest.raises(RuntimeError, match="position"):
        call(pos=bad_pos)
    bad_slot = slot.clone()
    bad_slot[0] = 999
    with pytest.raises(RuntimeError, match="slot"):
        call(slot=bad_slot)


@requires_cuda
def test_rope_cache_device_mismatch():
    inp = _make_inputs("cpu", torch.float32, seed=16)
    q, k, v, k_cache, v_cache, slot, positions, cs, offs = inp
    with pytest.raises(RuntimeError, match="same device"):
        tinyops.fused_qk_rope_reshape_and_cache(
            q.cuda(), k, v, k_cache, v_cache, slot, positions, cs
        )
    with pytest.raises(RuntimeError, match="float64"):
        tinyops.fused_qk_rope_reshape_and_cache(
            q.cuda().double(), k.cuda().double(), v.cuda().double(),
            k_cache.cuda().double(), v_cache.cuda().double(), slot.cuda(),
            positions.cuda(), cs.cuda(),
        )


@requires_cuda
def test_rope_cache_cuda_graph():
    device = "cuda:0"
    inp = _make_inputs(device, torch.bfloat16, seed=17)
    q, k, v, k_cache, v_cache, slot, positions, cs, offs = inp
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        q_out, k_out = tinyops.fused_qk_rope_reshape_and_cache(
            q, k, v, k_cache, v_cache, slot, positions, cs
        )
    torch.manual_seed(18)
    q.copy_(torch.randn_like(q))
    k.copy_(torch.randn_like(k))
    v.copy_(torch.randn_like(v))
    positions.copy_(torch.randint(0, 32, positions.shape, device=device, dtype=torch.int64))
    ref = _ref(q, k, v, k_cache.clone(), v_cache.clone(), slot, positions, cs, offs)
    g.replay()
    torch.cuda.synchronize()
    _check((q, k, v, k_cache, v_cache, slot, positions, cs, offs),
           (q_out, k_out), ref, torch.bfloat16, torch.bfloat16)


@requires_cuda
def test_rope_cache_non_default_stream():
    device = "cuda:0"
    inp = _make_inputs(device, torch.bfloat16, seed=19)
    q, k, v, k_cache, v_cache, slot, positions, cs, offs = inp
    ref = _ref(q, k, v, k_cache.clone(), v_cache.clone(), slot, positions, cs, offs)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        q_out, k_out = tinyops.fused_qk_rope_reshape_and_cache(
            q, k, v, k_cache, v_cache, slot, positions, cs, stream=s
        )
    torch.cuda.synchronize()
    torch.testing.assert_close(q_out, ref[0], rtol=0, atol=0)
    torch.testing.assert_close(k_out, ref[1], rtol=0, atol=0)
    torch.testing.assert_close(k_cache, ref[2], rtol=0, atol=0)
    torch.testing.assert_close(v_cache, ref[3], rtol=0, atol=0)
