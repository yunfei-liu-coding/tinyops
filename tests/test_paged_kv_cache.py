from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _make_append_inputs(device, dtype, layout, page_size=4, pages_per_req=(2, 1, 2),
                        tokens_per_req=(5, 3, 4), heads=3, dim=16, num_pages=8, seed=0):
    torch.manual_seed(seed)
    kv_indptr = [0]
    for p in pages_per_req:
        kv_indptr.append(kv_indptr[-1] + p)
    num_used_pages = kv_indptr[-1]
    kv_indices = torch.randperm(num_pages, device=device)[:num_used_pages].to(torch.int32)
    kv_indptr_t = torch.tensor(kv_indptr, device=device, dtype=torch.int32)
    kv_last = torch.tensor(tokens_per_req, device=device, dtype=torch.int32)
    batch_list, pos_list = [], []
    for b, n in enumerate(tokens_per_req):
        batch_list.extend([b] * n)
        pos_list.extend(range(n))
    batch_indices = torch.tensor(batch_list, device=device, dtype=torch.int32)
    positions = torch.tensor(pos_list, device=device, dtype=torch.int32)
    nnz = len(batch_list)
    append_key = torch.randn(nnz, heads, dim, device=device, dtype=dtype)
    append_value = torch.randn(nnz, heads, dim, device=device, dtype=dtype)
    if layout == "NHD":
        cache_shape = (num_pages, page_size, heads, dim)
    else:
        cache_shape = (num_pages, heads, page_size, dim)
    k_cache = torch.randn(*cache_shape, device=device, dtype=dtype)
    v_cache = torch.randn(*cache_shape, device=device, dtype=dtype)
    return append_key, append_value, batch_indices, positions, k_cache, v_cache, kv_indices, kv_indptr_t, kv_last


def _ref_append(append_key, append_value, batch_indices, positions, k_cache, v_cache,
                kv_indices, kv_indptr, layout):
    kc = k_cache.clone()
    vc = v_cache.clone()
    page_size = kc.shape[1] if layout == "NHD" else kc.shape[2]
    for i in range(append_key.shape[0]):
        b = int(batch_indices[i])
        pos = int(positions[i])
        page_iter = int(kv_indptr[b]) + pos // page_size
        entry = pos % page_size
        phys = int(kv_indices[page_iter])
        if layout == "NHD":
            kc[phys, entry] = append_key[i]
            vc[phys, entry] = append_value[i]
        else:
            kc[phys, :, entry] = append_key[i]
            vc[phys, :, entry] = append_value[i]
    return kc, vc


# --------------------------------------------------------------------------- #
# append_paged_kv_cache
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("cache_form", ["tuple", "tensor5d"])
def test_append_paged_kv_cache(device, dtype, layout, cache_form):
    (append_key, append_value, batch_indices, positions, k_cache, v_cache,
     kv_indices, kv_indptr, kv_last) = _make_append_inputs(device, dtype, layout)
    if cache_form == "tuple":
        cache_arg = (k_cache, v_cache)
        ref_k, ref_v = _ref_append(append_key, append_value, batch_indices, positions,
                                   k_cache, v_cache, kv_indices, kv_indptr, layout)
    else:
        page_size = k_cache.shape[1] if layout == "NHD" else k_cache.shape[2]
        heads = k_cache.shape[2] if layout == "NHD" else k_cache.shape[1]
        dim = k_cache.shape[3]
        if layout == "NHD":
            shape5 = (k_cache.shape[0], 2, page_size, heads, dim)
        else:
            shape5 = (k_cache.shape[0], 2, heads, page_size, dim)
        cache_arg = torch.stack([k_cache, v_cache], dim=1).contiguous()
        assert cache_arg.shape == shape5
        ref_k, ref_v = _ref_append(append_key, append_value, batch_indices, positions,
                                   k_cache, v_cache, kv_indices, kv_indptr, layout)
    ret = tinyops.append_paged_kv_cache(
        append_key, append_value, batch_indices, positions, cache_arg,
        kv_indices, kv_indptr, kv_last, layout,
    )
    assert ret is None
    if cache_form == "tuple":
        torch.testing.assert_close(k_cache, ref_k, rtol=0, atol=0)
        torch.testing.assert_close(v_cache, ref_v, rtol=0, atol=0)
    else:
        torch.testing.assert_close(cache_arg.select(1, 0), ref_k, rtol=0, atol=0)
        torch.testing.assert_close(cache_arg.select(1, 1), ref_v, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("layout_int", [0, 1])
def test_append_paged_kv_cache_int_layout(device, dtype, layout_int):
    layout = "NHD" if layout_int == 0 else "HND"
    (append_key, append_value, batch_indices, positions, k_cache, v_cache,
     kv_indices, kv_indptr, kv_last) = _make_append_inputs(device, dtype, layout, seed=1)
    init_k, init_v = k_cache.clone(), v_cache.clone()
    tinyops.append_paged_kv_cache(
        append_key, append_value, batch_indices, positions, (k_cache, v_cache),
        kv_indices, kv_indptr, kv_last, layout_int,
    )
    ref_k, ref_v = _ref_append(append_key, append_value, batch_indices, positions,
                               init_k, init_v, kv_indices, kv_indptr, layout)
    torch.testing.assert_close(k_cache, ref_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, ref_v, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_append_paged_kv_cache_index_dtypes(device, dtype, idx_dtype):
    (append_key, append_value, batch_indices, positions, k_cache, v_cache,
     kv_indices, kv_indptr, kv_last) = _make_append_inputs(device, dtype, "NHD", seed=2)
    batch_indices = batch_indices.to(idx_dtype)
    positions = positions.to(idx_dtype)
    kv_indices = kv_indices.to(idx_dtype)
    kv_indptr = kv_indptr.to(idx_dtype)
    init_k, init_v = k_cache.clone(), v_cache.clone()
    tinyops.append_paged_kv_cache(
        append_key, append_value, batch_indices, positions, (k_cache, v_cache),
        kv_indices, kv_indptr, kv_last, "NHD",
    )
    ref_k, ref_v = _ref_append(append_key, append_value, batch_indices, positions,
                               init_k, init_v, kv_indices, kv_indptr, "NHD")
    torch.testing.assert_close(k_cache, ref_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, ref_v, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_append_paged_kv_cache_unaligned_head_dim(device, dtype):
    (append_key, append_value, batch_indices, positions, k_cache, v_cache,
     kv_indices, kv_indptr, kv_last) = _make_append_inputs(device, dtype, "NHD", dim=6, seed=3)
    init_k, init_v = k_cache.clone(), v_cache.clone()
    tinyops.append_paged_kv_cache(
        append_key, append_value, batch_indices, positions, (k_cache, v_cache),
        kv_indices, kv_indptr, kv_last, "NHD",
    )
    ref_k, ref_v = _ref_append(append_key, append_value, batch_indices, positions,
                               init_k, init_v, kv_indices, kv_indptr, "NHD")
    torch.testing.assert_close(k_cache, ref_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, ref_v, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_append_paged_kv_cache_empty(device, dtype):
    append_key = torch.empty(0, 2, 8, device=device, dtype=dtype)
    append_value = torch.empty(0, 2, 8, device=device, dtype=dtype)
    k_cache = torch.randn(4, 4, 2, 8, device=device, dtype=dtype)
    v_cache = torch.randn(4, 4, 2, 8, device=device, dtype=dtype)
    init_k, init_v = k_cache.clone(), v_cache.clone()
    empty_i32 = torch.empty(0, device=device, dtype=torch.int32)
    kv_indptr = torch.zeros(3, device=device, dtype=torch.int32)
    kv_last = torch.zeros(2, device=device, dtype=torch.int32)
    tinyops.append_paged_kv_cache(
        append_key, append_value, empty_i32, empty_i32, (k_cache, v_cache),
        empty_i32, kv_indptr, kv_last, "NHD",
    )
    torch.testing.assert_close(k_cache, init_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, init_v, rtol=0, atol=0)


def test_append_paged_kv_cache_validation():
    (append_key, append_value, batch_indices, positions, k_cache, v_cache,
     kv_indices, kv_indptr, kv_last) = _make_append_inputs("cpu", torch.float32, "NHD")

    def call(k=append_key, v=append_value, b=batch_indices, p=positions,
             kc=k_cache, vc=v_cache, ki=kv_indices, kp=kv_indptr, kl=kv_last, layout="NHD"):
        tinyops.append_paged_kv_cache(k, v, b, p, (kc, vc), ki, kp, kl, layout)

    with pytest.raises(RuntimeError, match="tinyops.append_paged_kv_cache"):
        call(layout=2)
    with pytest.raises(ValueError, match="kv_layout"):
        call(layout="XYZ")
    with pytest.raises(TypeError, match="kv_layout"):
        call(layout=1.5)
    with pytest.raises(ValueError, match="paged_kv_cache"):
        tinyops.append_paged_kv_cache(append_key, append_value, batch_indices, positions,
                                      (k_cache,), kv_indices, kv_indptr, kv_last)
    with pytest.raises(ValueError, match="paged_kv_cache"):
        tinyops.append_paged_kv_cache(append_key, append_value, batch_indices, positions,
                                      torch.zeros(4, 3, 4, 3, 16), kv_indices, kv_indptr, kv_last)
    with pytest.raises(RuntimeError, match="tinyops.append_paged_kv_cache"):
        call(v=append_value.half())
    with pytest.raises(RuntimeError, match="tinyops.append_paged_kv_cache"):
        call(kc=k_cache.half())
    with pytest.raises(RuntimeError, match="tinyops.append_paged_kv_cache"):
        call(k=append_key.transpose(0, 1))
    with pytest.raises(RuntimeError, match="tinyops.append_paged_kv_cache"):
        call(kc=k_cache[..., ::2], vc=v_cache[..., ::2])
    with pytest.raises(RuntimeError, match="tinyops.append_paged_kv_cache"):
        call(b=batch_indices.float())
    with pytest.raises(RuntimeError, match="tinyops.append_paged_kv_cache"):
        call(b=batch_indices[:2])
    with pytest.raises(RuntimeError, match="tinyops.append_paged_kv_cache"):
        call(kp=kv_indptr[:2])
    with pytest.raises(RuntimeError, match="tinyops.append_paged_kv_cache"):
        call(k=append_key[:, :2])
    with pytest.raises(RuntimeError, match="tinyops.append_paged_kv_cache"):
        call(vc=torch.randn(8, 4, 2, 16))


def test_append_paged_kv_cache_cpu_bounds():
    (append_key, append_value, batch_indices, positions, k_cache, v_cache,
     kv_indices, kv_indptr, kv_last) = _make_append_inputs("cpu", torch.float32, "NHD")
    bad_b = batch_indices.clone()
    bad_b[0] = 5
    with pytest.raises(RuntimeError, match="batch index"):
        tinyops.append_paged_kv_cache(
            append_key, append_value, bad_b, positions, (k_cache, v_cache),
            kv_indices, kv_indptr, kv_last, "NHD",
        )
    bad_p = positions.clone()
    bad_p[0] = 100
    with pytest.raises(RuntimeError, match="page iterator"):
        tinyops.append_paged_kv_cache(
            append_key, append_value, batch_indices, bad_p, (k_cache, v_cache),
            kv_indices, kv_indptr, kv_last, "NHD",
        )
    bad_ki = kv_indices.clone()
    bad_ki[0] = 99
    with pytest.raises(RuntimeError, match="physical page"):
        tinyops.append_paged_kv_cache(
            append_key, append_value, batch_indices, positions, (k_cache, v_cache),
            bad_ki, kv_indptr, kv_last, "NHD",
        )


@requires_cuda
def test_append_paged_kv_cache_device_mismatch():
    (append_key, append_value, batch_indices, positions, k_cache, v_cache,
     kv_indices, kv_indptr, kv_last) = _make_append_inputs("cpu", torch.float32, "NHD")
    with pytest.raises(RuntimeError, match="same device"):
        tinyops.append_paged_kv_cache(
            append_key.cuda(), append_value, batch_indices, positions, (k_cache, v_cache),
            kv_indices, kv_indptr, kv_last, "NHD",
        )


# --------------------------------------------------------------------------- #
# reshape_and_cache_flash
# --------------------------------------------------------------------------- #
def _make_flash_inputs(device, dtype, tokens=10, heads=3, dim=16, num_blocks=6,
                       block_size=4, seed=0, cache_dtype=None):
    torch.manual_seed(seed)
    key = torch.randn(tokens, heads, dim, device=device, dtype=dtype)
    value = torch.randn(tokens, heads, dim, device=device, dtype=dtype)
    total_slots = num_blocks * block_size
    slots = torch.randperm(total_slots, device=device)[:tokens].to(torch.int32)
    if tokens > 2:
        slots[1] = -1
    slot_mapping = slots
    cd = dtype if cache_dtype is None else cache_dtype
    k_cache = torch.randn(num_blocks, block_size, heads, dim, device=device, dtype=dtype).to(cd)
    v_cache = torch.randn(num_blocks, block_size, heads, dim, device=device, dtype=dtype).to(cd)
    return key, value, k_cache, v_cache, slot_mapping


def _ref_flash(key, value, k_cache, v_cache, slot_mapping, swa=None, k_scale=1.0, v_scale=1.0):
    kc = k_cache.clone()
    vc = v_cache.clone()
    block_size = kc.shape[1]
    for t in range(key.shape[0]):
        slot = int(slot_mapping[t])
        if swa is not None:
            if slot < 0:
                continue
            slot = int(swa[slot])
        if slot < 0:
            continue
        b = slot // block_size
        e = slot % block_size
        kf = key[t].float() / k_scale
        vf = value[t].float() / v_scale
        kc[b, e] = kf.to(kc.dtype)
        vc[b, e] = vf.to(vc.dtype)
    return kc, vc


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_reshape_and_cache_flash(device, dtype):
    key, value, k_cache, v_cache, slot_mapping = _make_flash_inputs(device, dtype)
    init_k, init_v = k_cache.clone(), v_cache.clone()
    ret = tinyops.reshape_and_cache_flash(key, value, k_cache, v_cache, slot_mapping)
    assert ret is None
    ref_k, ref_v = _ref_flash(key, value, init_k, init_v, slot_mapping)
    torch.testing.assert_close(k_cache, ref_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, ref_v, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_reshape_and_cache_flash_slot_dtypes(device, dtype, idx_dtype):
    key, value, k_cache, v_cache, slot_mapping = _make_flash_inputs(device, dtype, seed=1)
    slot_mapping = slot_mapping.to(idx_dtype)
    init_k, init_v = k_cache.clone(), v_cache.clone()
    tinyops.reshape_and_cache_flash(key, value, k_cache, v_cache, slot_mapping)
    ref_k, ref_v = _ref_flash(key, value, init_k, init_v, slot_mapping)
    torch.testing.assert_close(k_cache, ref_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, ref_v, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_reshape_and_cache_flash_swa(device, dtype):
    key, value, k_cache, v_cache, slot_mapping = _make_flash_inputs(device, dtype, tokens=8, seed=2)
    slot_mapping = torch.arange(8, device=device, dtype=torch.int32)
    swa = torch.tensor([3, -1, 5, 8, 0, -1, 11, 2], device=device, dtype=torch.int32)
    init_k, init_v = k_cache.clone(), v_cache.clone()
    tinyops.reshape_and_cache_flash(
        key, value, k_cache, v_cache, slot_mapping, swa_slot_mapping=swa
    )
    ref_k, ref_v = _ref_flash(key, value, init_k, init_v, slot_mapping, swa=swa)
    torch.testing.assert_close(k_cache, ref_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, ref_v, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_reshape_and_cache_flash_scale(device, dtype):
    key, value, k_cache, v_cache, slot_mapping = _make_flash_inputs(device, dtype, seed=3)
    init_k, init_v = k_cache.clone(), v_cache.clone()
    tinyops.reshape_and_cache_flash(
        key, value, k_cache, v_cache, slot_mapping, k_scale=2.0, v_scale=4.0
    )
    ref_k, ref_v = _ref_flash(key, value, init_k, init_v, slot_mapping, k_scale=2.0, v_scale=4.0)
    torch.testing.assert_close(k_cache, ref_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, ref_v, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_reshape_and_cache_flash_scale_tensors(device, dtype):
    key, value, k_cache, v_cache, slot_mapping = _make_flash_inputs(device, dtype, seed=4)
    init_k, init_v = k_cache.clone(), v_cache.clone()
    ks = torch.tensor(2.0, device=device)
    vs = torch.tensor([0.5], device=device)
    tinyops.reshape_and_cache_flash(key, value, k_cache, v_cache, slot_mapping, k_scale=ks, v_scale=vs)
    ref_k, ref_v = _ref_flash(key, value, init_k, init_v, slot_mapping, k_scale=2.0, v_scale=0.5)
    torch.testing.assert_close(k_cache, ref_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, ref_v, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_reshape_and_cache_flash_fp8_cache(device, dtype):
    key, value, k_cache, v_cache, slot_mapping = _make_flash_inputs(
        device, dtype, seed=5, cache_dtype=torch.float8_e4m3fn
    )
    init_k, init_v = k_cache.clone(), v_cache.clone()
    tinyops.reshape_and_cache_flash(
        key, value, k_cache, v_cache, slot_mapping, k_scale=2.0, v_scale=2.0
    )
    ref_k, ref_v = _ref_flash(key, value, init_k, init_v, slot_mapping, k_scale=2.0, v_scale=2.0)
    torch.testing.assert_close(k_cache.float(), ref_k.float(), rtol=0, atol=0)
    torch.testing.assert_close(v_cache.float(), ref_v.float(), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_reshape_and_cache_flash_unaligned_head_dim(device, dtype):
    key, value, k_cache, v_cache, slot_mapping = _make_flash_inputs(device, dtype, dim=6, seed=6)
    init_k, init_v = k_cache.clone(), v_cache.clone()
    tinyops.reshape_and_cache_flash(key, value, k_cache, v_cache, slot_mapping)
    ref_k, ref_v = _ref_flash(key, value, init_k, init_v, slot_mapping)
    torch.testing.assert_close(k_cache, ref_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, ref_v, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_reshape_and_cache_flash_strided_cache(device, dtype):
    key, value, _, _, slot_mapping = _make_flash_inputs(device, dtype, seed=7)
    torch.manual_seed(8)
    # Token/head strides swapped via transpose(1, 2) but last dim contiguous.
    k_cache = torch.randn(6, 3, 4, 16, device=device, dtype=dtype).transpose(1, 2)
    v_cache = torch.randn(6, 3, 4, 16, device=device, dtype=dtype).transpose(1, 2)
    init_k, init_v = k_cache.clone(), v_cache.clone()
    tinyops.reshape_and_cache_flash(key, value, k_cache, v_cache, slot_mapping)
    ref_k, ref_v = _ref_flash(key, value, init_k, init_v, slot_mapping)
    torch.testing.assert_close(k_cache, ref_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, ref_v, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_reshape_and_cache_flash_empty(device, dtype):
    key = torch.empty(0, 2, 8, device=device, dtype=dtype)
    value = torch.empty(0, 2, 8, device=device, dtype=dtype)
    k_cache = torch.randn(3, 4, 2, 8, device=device, dtype=dtype)
    v_cache = torch.randn(3, 4, 2, 8, device=device, dtype=dtype)
    init_k, init_v = k_cache.clone(), v_cache.clone()
    slots = torch.empty(0, device=device, dtype=torch.int32)
    tinyops.reshape_and_cache_flash(key, value, k_cache, v_cache, slots)
    torch.testing.assert_close(k_cache, init_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, init_v, rtol=0, atol=0)


def test_reshape_and_cache_flash_validation():
    key, value, k_cache, v_cache, slot_mapping = _make_flash_inputs("cpu", torch.float32)

    def call(k=key, v=value, kc=k_cache, vc=v_cache, s=slot_mapping, swa=None,
             ks=None, vs=None):
        tinyops.reshape_and_cache_flash(k, v, kc, vc, s, swa, ks, vs)

    with pytest.raises(RuntimeError, match="tinyops.reshape_and_cache_flash"):
        call(v=value.half())
    with pytest.raises(RuntimeError, match="tinyops.reshape_and_cache_flash"):
        call(kc=k_cache.half())
    with pytest.raises(RuntimeError, match="tinyops.reshape_and_cache_flash"):
        call(kc=k_cache.int(), vc=v_cache.int())
    with pytest.raises(RuntimeError, match="tinyops.reshape_and_cache_flash"):
        call(k=key.transpose(0, 1))
    with pytest.raises(RuntimeError, match="tinyops.reshape_and_cache_flash"):
        call(kc=k_cache[..., ::2], vc=v_cache[..., ::2])
    with pytest.raises(RuntimeError, match="tinyops.reshape_and_cache_flash"):
        call(kc=k_cache, vc=v_cache[:, :2])
    with pytest.raises(RuntimeError, match="tinyops.reshape_and_cache_flash"):
        call(kc=torch.randn(6, 4, 2, 16), vc=torch.randn(6, 4, 2, 16))
    with pytest.raises(RuntimeError, match="tinyops.reshape_and_cache_flash"):
        call(s=slot_mapping.float())
    with pytest.raises(RuntimeError, match="tinyops.reshape_and_cache_flash"):
        call(s=slot_mapping[:2])
    with pytest.raises(RuntimeError, match="tinyops.reshape_and_cache_flash"):
        call(s=slot_mapping[::2])
    with pytest.raises(RuntimeError, match="tinyops.reshape_and_cache_flash"):
        call(ks=0.0)
    with pytest.raises(RuntimeError, match="tinyops.reshape_and_cache_flash"):
        call(vs=-1.0)
    with pytest.raises(RuntimeError, match="tinyops.reshape_and_cache_flash"):
        call(swa=torch.ones(2, 4, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="tinyops.reshape_and_cache_flash"):
        call(swa=torch.ones(8, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="tinyops.reshape_and_cache_flash"):
        call(swa=torch.ones(8, dtype=torch.int32)[::2])
    with pytest.raises(ValueError, match="scale tensor"):
        tinyops.reshape_and_cache_flash(
            key, value, k_cache, v_cache, slot_mapping, k_scale=torch.ones(2)
        )


def test_reshape_and_cache_flash_cpu_bounds():
    key, value, k_cache, v_cache, slot_mapping = _make_flash_inputs("cpu", torch.float32)
    bad = slot_mapping.clone()
    bad[0] = 1000
    with pytest.raises(RuntimeError, match="block"):
        tinyops.reshape_and_cache_flash(key, value, k_cache, v_cache, bad)
    swa = torch.zeros(8, dtype=torch.int32)
    bad_slots = slot_mapping.clone()
    bad_slots[0] = 9
    with pytest.raises(RuntimeError, match="slot"):
        tinyops.reshape_and_cache_flash(
            key, value, k_cache, v_cache, bad_slots, swa_slot_mapping=swa
        )


@requires_cuda
def test_reshape_and_cache_flash_device_mismatch():
    key, value, k_cache, v_cache, slot_mapping = _make_flash_inputs("cpu", torch.float32)
    with pytest.raises(RuntimeError, match="same device"):
        tinyops.reshape_and_cache_flash(key.cuda(), value, k_cache, v_cache, slot_mapping)


# --------------------------------------------------------------------------- #
# CUDA graph / non-default stream
# --------------------------------------------------------------------------- #
@requires_cuda
def test_paged_kv_cache_cuda_graph():
    device = "cuda:0"
    (append_key, append_value, batch_indices, positions, k_cache, v_cache,
     kv_indices, kv_indptr, kv_last) = _make_append_inputs(device, torch.bfloat16, "NHD", seed=9)
    key, value, fk_cache, fv_cache, slot_mapping = _make_flash_inputs(
        device, torch.bfloat16, seed=10
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        tinyops.append_paged_kv_cache(
            append_key, append_value, batch_indices, positions, (k_cache, v_cache),
            kv_indices, kv_indptr, kv_last, "NHD",
        )
        tinyops.reshape_and_cache_flash(key, value, fk_cache, fv_cache, slot_mapping)
    append_key.copy_(torch.randn_like(append_key))
    append_value.copy_(torch.randn_like(append_value))
    key.copy_(torch.randn_like(key))
    value.copy_(torch.randn_like(value))
    # Reset caches to known values before replay.
    init_k = torch.randn_like(k_cache)
    init_v = torch.randn_like(v_cache)
    k_cache.copy_(init_k)
    v_cache.copy_(init_v)
    init_fk = torch.randn_like(fk_cache)
    init_fv = torch.randn_like(fv_cache)
    fk_cache.copy_(init_fk)
    fv_cache.copy_(init_fv)
    g.replay()
    ref_k, ref_v = _ref_append(append_key, append_value, batch_indices, positions,
                               init_k, init_v, kv_indices, kv_indptr, "NHD")
    ref_fk, ref_fv = _ref_flash(key, value, init_fk, init_fv, slot_mapping)
    torch.testing.assert_close(k_cache, ref_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, ref_v, rtol=0, atol=0)
    torch.testing.assert_close(fk_cache, ref_fk, rtol=0, atol=0)
    torch.testing.assert_close(fv_cache, ref_fv, rtol=0, atol=0)


@requires_cuda
def test_paged_kv_cache_non_default_stream():
    device = "cuda:0"
    (append_key, append_value, batch_indices, positions, k_cache, v_cache,
     kv_indices, kv_indptr, kv_last) = _make_append_inputs(device, torch.bfloat16, "HND", seed=11)
    side = torch.cuda.Stream(device=device)
    torch.cuda.synchronize()
    init_k, init_v = k_cache.clone(), v_cache.clone()
    with torch.cuda.stream(side):
        tinyops.append_paged_kv_cache(
            append_key, append_value, batch_indices, positions, (k_cache, v_cache),
            kv_indices, kv_indptr, kv_last, "HND", stream=side,
        )
    side.synchronize()
    ref_k, ref_v = _ref_append(append_key, append_value, batch_indices, positions,
                               init_k, init_v, kv_indices, kv_indptr, "HND")
    torch.testing.assert_close(k_cache, ref_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, ref_v, rtol=0, atol=0)
