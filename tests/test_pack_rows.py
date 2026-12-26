"""Tests for tinyops.pack_rows / tinyops.unpad."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def _make_mask(batch: int, seq: int, lengths: list[int], device: str) -> torch.Tensor:
    """Left-padded mask: row b has ``lengths[b]`` valid entries at the tail."""
    mask = torch.zeros(batch, seq, dtype=torch.bool, device=device)
    for b, length in enumerate(lengths):
        if length > 0:
            mask[b, seq - length :] = True
    return mask


def _ref_pack(x: torch.Tensor, mask: torch.Tensor):
    idx = mask.flatten().nonzero(as_tuple=False).squeeze(1)
    packed = x.reshape(-1, *x.shape[2:]).index_select(0, idx)
    counts = mask.sum(dim=1, dtype=torch.int32)
    cu = torch.zeros(mask.shape[0] + 1, dtype=torch.int32, device=mask.device)
    cu[1:] = torch.cumsum(counts, dim=0)
    return packed, idx, cu


def _ref_unpad(packed: torch.Tensor, index: torch.Tensor, padded_shape):
    padded = torch.zeros(*padded_shape, *packed.shape[1:], dtype=packed.dtype, device=packed.device)
    padded.reshape(-1, *packed.shape[1:]).index_copy_(0, index, packed)
    return padded


MASK_CASES = [
    (3, 8, [3, 0, 8]),
    (2, 17, [1, 17]),
    (4, 5, [0, 0, 0, 0]),
    (1, 33, [33]),
    (3, 300, [300, 17, 0]),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("batch,seq,lengths", MASK_CASES)
def test_pack_rows_matches_reference(device, dtype, batch, seq, lengths):
    torch.manual_seed(0)
    hidden = 16
    x = torch.randn(batch, seq, hidden, device=device, dtype=torch.float32).to(dtype)
    mask = _make_mask(batch, seq, lengths, device)
    x_orig, mask_orig = x.clone(), mask.clone()

    packed, index, cu = tinyops.pack_rows(x, mask)
    ref_packed, ref_index, ref_cu = _ref_pack(x, mask)

    assert packed.shape == ref_packed.shape and packed.dtype == dtype and packed.device == x.device
    assert packed.is_contiguous()
    assert index.dtype == torch.int64 and index.device == x.device
    assert cu.dtype == torch.int32 and cu.device == x.device
    torch.testing.assert_close(packed, ref_packed, rtol=0, atol=0)
    assert torch.equal(index, ref_index)
    assert torch.equal(cu, ref_cu)
    assert torch.equal(x, x_orig) and torch.equal(mask, mask_orig)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(3, 8), (3, 8, 12), (2, 6, 2, 3)], ids=str)
def test_pack_rows_trailing_shapes(device, shape):
    torch.manual_seed(1)
    x = torch.randn(*shape, device=device)
    batch, seq = shape[0], shape[1]
    mask = _make_mask(batch, seq, list(range(1, batch + 1)), device)
    packed, index, cu = tinyops.pack_rows(x, mask)
    ref_packed, ref_index, ref_cu = _ref_pack(x, mask)
    assert packed.shape == ref_packed.shape
    torch.testing.assert_close(packed, ref_packed, rtol=0, atol=0)
    assert torch.equal(index, ref_index)
    assert torch.equal(cu, ref_cu)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.bool], ids=str)
def test_pack_rows_any_dtype(device, dtype):
    torch.manual_seed(2)
    x = torch.randint(0, 5, (2, 6, 8), device=device).to(dtype)
    mask = _make_mask(2, 6, [4, 2], device)
    packed, index, cu = tinyops.pack_rows(x, mask)
    ref_packed, ref_index, ref_cu = _ref_pack(x, mask)
    assert packed.dtype == dtype
    assert torch.equal(packed, ref_packed)
    assert torch.equal(index, ref_index)
    assert torch.equal(cu, ref_cu)


@pytest.mark.parametrize("device", DEVICES)
def test_pack_rows_zero_width_and_empty(device):
    # Zero-width trailing dim: rows carry no payload but index/cu are still built.
    x = torch.empty(2, 4, 0, device=device)
    mask = _make_mask(2, 4, [2, 1], device)
    packed, index, cu = tinyops.pack_rows(x, mask)
    assert packed.shape == (3, 0)
    assert index.tolist() == [2, 3, 7]
    assert cu.tolist() == [0, 2, 3]

    # B = 0 -> cu = [0]
    x0 = torch.empty(0, 4, 8, device=device)
    m0 = torch.empty(0, 4, dtype=torch.bool, device=device)
    packed0, index0, cu0 = tinyops.pack_rows(x0, m0)
    assert packed0.shape == (0, 8) and index0.shape == (0,)
    assert cu0.tolist() == [0]

    # S = 0 -> packed empty, cu all zero
    xs = torch.empty(3, 0, 8, device=device)
    ms = torch.empty(3, 0, dtype=torch.bool, device=device)
    packeds, indexs, cus = tinyops.pack_rows(xs, ms)
    assert packeds.shape == (0, 8) and indexs.shape == (0,)
    assert cus.tolist() == [0, 0, 0, 0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_unpad_matches_reference(device, dtype):
    torch.manual_seed(3)
    batch, seq, hidden = 3, 9, 16
    x = torch.randn(batch, seq, hidden, device=device, dtype=torch.float32).to(dtype)
    mask = _make_mask(batch, seq, [3, 0, 7], device)
    packed, index, _ = tinyops.pack_rows(x, mask)
    out = tinyops.unpad(packed, index, (batch, seq))
    ref = _ref_unpad(packed, index, (batch, seq))
    assert out.shape == (batch, seq, hidden) and out.dtype == dtype and out.device == x.device
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    # invalid rows are zero
    torch.testing.assert_close(out[~mask], torch.zeros_like(out[~mask]), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(2, 5), (2, 5, 8), (2, 5, 2, 3)], ids=str)
def test_unpad_roundtrip(device, shape):
    torch.manual_seed(4)
    x = torch.randn(*shape, device=device)
    batch, seq = shape[0], shape[1]
    mask = _make_mask(batch, seq, [2, seq], device)
    packed, index, _ = tinyops.pack_rows(x, mask)
    out = tinyops.unpad(packed, index, (batch, seq))
    expected = torch.where(
        mask.reshape(*mask.shape, *([1] * (x.dim() - 2))), x, torch.zeros_like(x)
    )
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_unpad_empty_packed(device):
    packed = torch.empty(0, 8, device=device)
    index = torch.empty(0, dtype=torch.int64, device=device)
    out = tinyops.unpad(packed, index, (2, 3))
    assert out.shape == (2, 3, 8)
    assert torch.equal(out, torch.zeros_like(out))


def test_pack_rows_unpad_reject_bad_inputs():
    x = torch.randn(2, 4, 8)
    mask = torch.ones(2, 4, dtype=torch.bool)
    with pytest.raises(RuntimeError, match="x must be \\(B, S, \\.\\.\\.\\)"):
        tinyops.pack_rows(torch.randn(8), torch.ones(1, 1, dtype=torch.bool))
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.pack_rows(x.transpose(0, 1), mask.transpose(0, 1))
    with pytest.raises(RuntimeError, match="mask must be a bool tensor"):
        tinyops.pack_rows(x, mask.int())
    with pytest.raises(RuntimeError, match="mask must be contiguous"):
        tinyops.pack_rows(x, torch.ones(2, 5, dtype=torch.bool)[:, :4])
    with pytest.raises(RuntimeError, match="mask must be \\(B, S\\)"):
        tinyops.pack_rows(x, torch.ones(2, 5, dtype=torch.bool))
    with pytest.raises(RuntimeError, match="mask must be \\(B, S\\)"):
        tinyops.pack_rows(x, torch.ones(4, dtype=torch.bool))

    packed, index, _ = tinyops.pack_rows(x, mask)
    with pytest.raises(RuntimeError, match="index must be int64"):
        tinyops.unpad(packed, index.int(), (2, 4))
    with pytest.raises(RuntimeError, match="index must be 1-D"):
        tinyops.unpad(packed, index[:4], (2, 4))
    with pytest.raises(RuntimeError, match="packed must be contiguous"):
        tinyops.unpad(packed.transpose(0, 1), index, (2, 4))
    with pytest.raises(RuntimeError, match="at least one dimension"):
        tinyops.unpad(packed, index, ())
    with pytest.raises(RuntimeError, match="non-negative"):
        tinyops.unpad(packed, index, (2, -4))
    bad_index = index.clone()
    bad_index[0] = 99
    with pytest.raises(RuntimeError, match="out of range"):
        tinyops.unpad(packed, bad_index, (2, 4))
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.pack_rows(x, mask.to("cuda:0"))
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.unpad(packed, index.to("cuda:0"), (2, 4))


def test_pack_rows_torch_ops_namespace():
    torch.manual_seed(5)
    x = torch.randn(2, 4, 8)
    mask = _make_mask(2, 4, [1, 3], "cpu")
    p1, i1, c1 = tinyops.pack_rows(x, mask)
    p2, i2, c2 = torch.ops.tinyops.pack_rows(x, mask)
    torch.testing.assert_close(p1, p2, rtol=0, atol=0)
    assert torch.equal(i1, i2) and torch.equal(c1, c2)
    u1 = tinyops.unpad(p1, i1, (2, 4))
    u2 = torch.ops.tinyops.unpad(p1, i1, [2, 4])
    torch.testing.assert_close(u1, u2, rtol=0, atol=0)


requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


@requires_cuda
def test_unpad_cuda_graph():
    device = torch.device("cuda:0")
    torch.manual_seed(6)
    batch, seq, hidden = 2, 5, 16
    mask = _make_mask(batch, seq, [2, 4], device)
    x = torch.randn(batch, seq, hidden, device=device)
    packed, index, _ = tinyops.pack_rows(x, mask)
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.unpad(packed, index, (batch, seq))
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = tinyops.unpad(packed, index, (batch, seq))
    new_x = torch.randn(batch, seq, hidden, device=device)
    new_packed, new_index, _ = tinyops.pack_rows(new_x, mask)
    assert new_packed.shape == packed.shape and torch.equal(new_index, index)
    packed.copy_(new_packed)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, _ref_unpad(packed, index, (batch, seq)), rtol=0, atol=0)


@requires_cuda
def test_pack_rows_unpad_non_default_stream():
    device = torch.device("cuda:0")
    torch.manual_seed(7)
    x = torch.randn(3, 9, 16, device=device, dtype=torch.bfloat16)
    mask = _make_mask(3, 9, [4, 9, 1], device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        packed, index, cu = tinyops.pack_rows(x, mask)
        out = tinyops.unpad(packed, index, (3, 9))
    stream.synchronize()
    ref_packed, ref_index, ref_cu = _ref_pack(x, mask)
    torch.testing.assert_close(packed, ref_packed, rtol=0, atol=0)
    assert torch.equal(index, ref_index) and torch.equal(cu, ref_cu)
    torch.testing.assert_close(out, _ref_unpad(packed, index, (3, 9)), rtol=0, atol=0)
