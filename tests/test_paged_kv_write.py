"""Tests for tinyops.paged_kv_write (batched per-layer paged KV scatter)."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def _make_inputs(
    device, dtype, num_cache_layers, num_blocks, num_heads, block_size, head_dim, num_tokens, num_layers
):
    torch.manual_seed(0)
    k_cache = torch.randn(
        num_cache_layers, num_blocks, num_heads, block_size, head_dim, device=device
    ).to(dtype)
    v_cache = torch.randn_like(k_cache)
    ks = [
        torch.randn(num_tokens, num_heads, head_dim, device=device).to(dtype)
        for _ in range(num_layers)
    ]
    vs = [torch.randn_like(k) for k in ks]
    layer_ids = torch.randperm(num_cache_layers)[:num_layers].tolist()
    flat = torch.randperm(num_blocks * block_size, device=device)[:num_tokens]
    block_ids = (flat // block_size).to(torch.int32).contiguous()
    offsets = (flat % block_size).to(torch.int32).contiguous()
    return k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets


def _ref(k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets):
    k_ref = k_cache.clone()
    v_ref = v_cache.clone()
    for lid, k, v in zip(layer_ids, ks, vs):
        k_ref[lid][block_ids.long(), :, offsets.long(), :] = k
        v_ref[lid][block_ids.long(), :, offsets.long(), :] = v
    return k_ref, v_ref


CASES = [
    # (num_cache_layers, num_blocks, num_heads, block_size, head_dim, num_tokens, num_layers)
    (8, 16, 2, 16, 128, 1, 8),
    (8, 12, 4, 8, 64, 5, 8),
    (5, 10, 1, 4, 32, 9, 3),
    (3, 6, 2, 5, 24, 4, 1),
]
CASE_IDS = ["decode_single_token", "multi_token", "gqa", "single_layer"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_paged_kv_write(device, dtype, case):
    ncl, nb, hk, bs, d, t, nl = case
    k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets = _make_inputs(
        device, dtype, ncl, nb, hk, bs, d, t, nl
    )
    k_ref, v_ref = _ref(k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets)
    tinyops.paged_kv_write(k_cache, v_cache, ks, vs, block_ids, offsets, layer_ids=layer_ids)
    torch.testing.assert_close(k_cache, k_ref, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, v_ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_paged_kv_write_default_layer_ids(device, dtype):
    k_cache, v_cache, ks, vs, _, block_ids, offsets = _make_inputs(
        device, dtype, 4, 8, 2, 8, 64, 3, 4
    )
    layer_ids = [0, 1, 2, 3]
    k_ref, v_ref = _ref(k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets)
    tinyops.paged_kv_write(k_cache, v_cache, ks, vs, block_ids, offsets)
    torch.testing.assert_close(k_cache, k_ref, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, v_ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "bd_dtype,off_dtype",
    [(torch.int64, torch.int32), (torch.int32, torch.int64), (torch.int64, torch.int64)],
    ids=str,
)
def test_paged_kv_write_index_dtypes(device, dtype, bd_dtype, off_dtype):
    k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets = _make_inputs(
        device, dtype, 6, 8, 2, 8, 64, 4, 3
    )
    block_ids = block_ids.to(bd_dtype)
    offsets = offsets.to(off_dtype)
    k_ref, v_ref = _ref(k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets)
    tinyops.paged_kv_write(k_cache, v_cache, ks, vs, block_ids, offsets, layer_ids=layer_ids)
    torch.testing.assert_close(k_cache, k_ref, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, v_ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_paged_kv_write_odd_head_dim_scalar_path(device, dtype):
    # head_dim not a multiple of the 16-byte vector width exercises the scalar path.
    k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets = _make_inputs(
        device, dtype, 3, 6, 2, 4, 12, 3, 2
    )
    k_ref, v_ref = _ref(k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets)
    tinyops.paged_kv_write(k_cache, v_cache, ks, vs, block_ids, offsets, layer_ids=layer_ids)
    torch.testing.assert_close(k_cache, k_ref, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, v_ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_paged_kv_write_many_layers(device, dtype):
    # More layers than the per-launch chunk (32) splits into several launches.
    num_layers = 40
    k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets = _make_inputs(
        device, dtype, num_layers, 4, 1, 4, 16, 2, num_layers
    )
    k_ref, v_ref = _ref(k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets)
    tinyops.paged_kv_write(k_cache, v_cache, ks, vs, block_ids, offsets, layer_ids=layer_ids)
    torch.testing.assert_close(k_cache, k_ref, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, v_ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_paged_kv_write_empty(device, dtype):
    k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets = _make_inputs(
        device, dtype, 3, 4, 1, 4, 32, 0, 2
    )
    k_before = k_cache.clone()
    v_before = v_cache.clone()
    tinyops.paged_kv_write(k_cache, v_cache, ks, vs, block_ids, offsets, layer_ids=layer_ids)
    torch.testing.assert_close(k_cache, k_before, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, v_before, rtol=0, atol=0)
    tinyops.paged_kv_write(k_cache, v_cache, [], [], block_ids[:0], offsets[:0])
    torch.testing.assert_close(k_cache, k_before, rtol=0, atol=0)


def test_paged_kv_write_cpu_out_of_range():
    k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets = _make_inputs(
        "cpu", torch.float32, 4, 6, 1, 4, 32, 2, 2
    )
    bad_blocks = block_ids.clone()
    bad_blocks[0] = 99
    with pytest.raises(RuntimeError, match="block id .* out of range"):
        tinyops.paged_kv_write(k_cache, v_cache, ks, vs, bad_blocks, offsets, layer_ids=layer_ids)
    bad_offsets = offsets.clone()
    bad_offsets[1] = 99
    with pytest.raises(RuntimeError, match="offset .* out of range"):
        tinyops.paged_kv_write(k_cache, v_cache, ks, vs, block_ids, bad_offsets, layer_ids=layer_ids)


def test_paged_kv_write_rejects_bad_inputs():
    k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets = _make_inputs(
        "cpu", torch.float32, 4, 8, 2, 8, 64, 3, 2
    )
    with pytest.raises(RuntimeError, match="must be 5-D"):
        tinyops.paged_kv_write(k_cache[0], v_cache[0], ks, vs, block_ids, offsets)
    with pytest.raises(RuntimeError, match="same shape"):
        tinyops.paged_kv_write(k_cache, v_cache[:2], ks, vs, block_ids, offsets, layer_ids=layer_ids)
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.paged_kv_write(k_cache, v_cache.half(), ks, vs, block_ids, offsets, layer_ids=layer_ids)
    with pytest.raises(RuntimeError, match="dtype must be float32"):
        tinyops.paged_kv_write(
            k_cache.double(), v_cache.double(), [k.double() for k in ks], [v.double() for v in vs],
            block_ids, offsets, layer_ids=layer_ids,
        )
    with pytest.raises(RuntimeError, match="must have the same length"):
        tinyops.paged_kv_write(k_cache, v_cache, ks, vs[:1], block_ids, offsets, layer_ids=layer_ids)
    with pytest.raises(RuntimeError, match="layer id .* out of range"):
        tinyops.paged_kv_write(k_cache, v_cache, ks, vs, block_ids, offsets, layer_ids=[0, 7])
    with pytest.raises(RuntimeError, match="must be 3-D"):
        tinyops.paged_kv_write(
            k_cache, v_cache, [ks[0].reshape(-1)], vs[:1], block_ids, offsets, layer_ids=[0]
        )
    with pytest.raises(RuntimeError, match="must have shape"):
        tinyops.paged_kv_write(
            k_cache, v_cache, ks[:1], [vs[0][:2]], block_ids, offsets, layer_ids=[0]
        )
    with pytest.raises(RuntimeError, match="same dtype as the cache"):
        tinyops.paged_kv_write(k_cache, v_cache, [ks[0].half()], vs[:1], block_ids, offsets,
                               layer_ids=[0])
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.paged_kv_write(
            k_cache, v_cache, [ks[0].transpose(0, 1).contiguous().transpose(0, 1)], vs[:1],
            block_ids, offsets, layer_ids=[0],
        )
    with pytest.raises(RuntimeError, match="block_ids / offsets must be 1-D"):
        tinyops.paged_kv_write(k_cache, v_cache, ks, vs, block_ids[:2], offsets, layer_ids=layer_ids)
    with pytest.raises(RuntimeError, match="block_ids / offsets must be int32 or int64"):
        tinyops.paged_kv_write(k_cache, v_cache, ks, vs, block_ids.float(), offsets,
                               layer_ids=layer_ids)
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.paged_kv_write(
            k_cache, v_cache, ks, vs, block_ids, offsets.repeat(2)[::2], layer_ids=layer_ids
        )


def test_paged_kv_write_torch_ops_namespace():
    k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets = _make_inputs(
        "cpu", torch.float32, 4, 8, 2, 8, 64, 3, 2
    )
    k_ref, v_ref = _ref(k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets)
    torch.ops.tinyops.paged_kv_write(k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets)
    torch.testing.assert_close(k_cache, k_ref, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, v_ref, rtol=0, atol=0)


requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_paged_kv_write_cuda_graph(dtype):
    device = torch.device("cuda:0")
    num_cache_layers, num_blocks, num_heads, block_size, head_dim, num_tokens, num_layers = (
        8, 32, 2, 16, 128, 1, 8
    )
    k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets = _make_inputs(
        device, dtype, num_cache_layers, num_blocks, num_heads, block_size, head_dim,
        num_tokens, num_layers,
    )
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            tinyops.paged_kv_write(k_cache, v_cache, ks, vs, block_ids, offsets, layer_ids=layer_ids)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tinyops.paged_kv_write(k_cache, v_cache, ks, vs, block_ids, offsets, layer_ids=layer_ids)

    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        k_cache.copy_(torch.randn_like(k_cache))
        v_cache.copy_(torch.randn_like(v_cache))
        for k, v in zip(ks, vs):
            k.copy_(torch.randn_like(k))
            v.copy_(torch.randn_like(v))
        flat = torch.randperm(num_blocks * block_size, device=device)[:num_tokens]
        block_ids.copy_((flat // block_size).to(block_ids.dtype))
        offsets.copy_((flat % block_size).to(offsets.dtype))
        k_ref, v_ref = _ref(k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(k_cache, k_ref, rtol=0, atol=0)
        torch.testing.assert_close(v_cache, v_ref, rtol=0, atol=0)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_paged_kv_write_non_default_stream(dtype):
    device = torch.device("cuda:0")
    k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets = _make_inputs(
        device, dtype, 8, 16, 2, 16, 128, 4, 8
    )
    k_ref, v_ref = _ref(k_cache, v_cache, ks, vs, layer_ids, block_ids, offsets)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        tinyops.paged_kv_write(
            k_cache, v_cache, ks, vs, block_ids, offsets, layer_ids=layer_ids
        )
    stream.synchronize()
    torch.testing.assert_close(k_cache, k_ref, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, v_ref, rtol=0, atol=0)
