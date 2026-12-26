"""Tests for tinyops.masked_embedding_lookup (fused embedding + masked injection)."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _reference(weight, indices, mask, source):
    """masked_scatter(embedding(weight, indices), mask, source)."""
    emb = weight[indices]
    out = emb.clone()
    flat_mask = mask.reshape(-1)
    flat_out = out.reshape(-1, weight.shape[1])
    n = int(flat_mask.sum().item())
    flat_out[flat_mask] = source[:n]
    return flat_out.reshape(out.shape)


def _make(shape, hidden, dtype, device, idx_dtype=torch.int64, true_ratio=0.4, seed=0):
    torch.manual_seed(seed)
    vocab = 37
    weight = torch.randn(vocab, hidden, dtype=torch.float32, device=device).to(dtype)
    indices = torch.randint(0, vocab, shape, dtype=idx_dtype, device=device)
    mask = torch.rand(shape, device=device) < true_ratio
    num_selected = int(mask.sum().item())
    # Add a few extra source rows to ensure extra rows are allowed.
    source = torch.randn(num_selected + 2, hidden, dtype=torch.float32, device=device).to(dtype)
    return weight, indices, mask, source


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "shape,hidden",
    [
        ((2, 5), 16),
        ((7,), 16),
        ((2, 3, 4), 16),
        ((5,), 17),      # non-16B-aligned row -> scalar copy path
        ((2, 4), 128),   # vectorized path
        ((), 16),        # 0-d indices -> 1 token
        ((2, 3), 1),     # hidden=1
    ],
    ids=str,
)
def test_masked_embedding_lookup_matches_two_step(device, dtype, shape, hidden):
    weight, indices, mask, source = _make(shape, hidden, dtype, device, seed=0)
    out = tinyops.masked_embedding_lookup(weight, indices, mask, source)
    ref = _reference(weight, indices, mask, source)
    assert out.shape == ref.shape
    assert out.dtype == weight.dtype and out.device == weight.device
    assert out.is_contiguous()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64], ids=str)
@pytest.mark.parametrize("true_ratio", [0.0, 1.0, 0.5], ids=str)
def test_masked_embedding_lookup_mask_patterns_and_index_dtypes(device, dtype, idx_dtype,
                                                               true_ratio):
    weight, indices, mask, source = _make((3, 6), 24, dtype, device, idx_dtype=idx_dtype,
                                          true_ratio=true_ratio, seed=1)
    out = tinyops.masked_embedding_lookup(weight, indices, mask, source)
    ref = _reference(weight, indices, mask, source)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0, 5), (2, 0)], ids=str)
def test_masked_embedding_lookup_empty_tokens(device, shape):
    weight = torch.randn(10, 16, dtype=torch.float32, device=device)
    indices = torch.zeros(shape, dtype=torch.int64, device=device)
    mask = torch.zeros(shape, dtype=torch.bool, device=device)
    source = torch.randn(0, 16, dtype=torch.float32, device=device)
    out = tinyops.masked_embedding_lookup(weight, indices, mask, source)
    assert out.shape == (*shape, 16)
    assert out.dtype == weight.dtype and out.device == weight.device


@pytest.mark.parametrize("device", DEVICES)
def test_masked_embedding_lookup_zero_hidden(device):
    weight = torch.empty(10, 0, dtype=torch.float32, device=device)
    indices = torch.tensor([1, 2, 3], dtype=torch.int64, device=device)
    mask = torch.tensor([True, False, True], device=device)
    source = torch.empty(2, 0, dtype=torch.float32, device=device)
    out = tinyops.masked_embedding_lookup(weight, indices, mask, source)
    assert out.shape == (3, 0)


@pytest.mark.parametrize("device", DEVICES)
def test_masked_embedding_lookup_does_not_touch_inputs(device):
    weight, indices, mask, source = _make((2, 5), 16, torch.float32, device, seed=2)
    w0, i0, m0, s0 = weight.clone(), indices.clone(), mask.clone(), source.clone()
    out = tinyops.masked_embedding_lookup(weight, indices, mask, source)
    torch.testing.assert_close(weight, w0, rtol=0, atol=0)
    torch.testing.assert_close(indices, i0, rtol=0, atol=0)
    torch.testing.assert_close(mask, m0, rtol=0, atol=0)
    torch.testing.assert_close(source, s0, rtol=0, atol=0)
    # Output is a fresh tensor, not aliasing weight or source.
    out.fill_(123.0)
    torch.testing.assert_close(weight, w0, rtol=0, atol=0)
    torch.testing.assert_close(source, s0, rtol=0, atol=0)


def test_masked_embedding_lookup_torch_ops_namespace():
    weight, indices, mask, source = _make((2, 5), 16, torch.float32, "cpu", seed=3)
    out = torch.ops.tinyops.masked_embedding_lookup(weight, indices, mask, source)
    ref = _reference(weight, indices, mask, source)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_masked_embedding_lookup_validation():
    weight = torch.randn(10, 16, dtype=torch.float32)
    indices = torch.randint(0, 10, (2, 4))
    mask = torch.rand(2, 4) < 0.5
    source = torch.randn(4, 16, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="weight must be contiguous"):
        tinyops.masked_embedding_lookup(weight.t(), indices, mask, source)
    with pytest.raises(RuntimeError, match="weight must be 2-D"):
        tinyops.masked_embedding_lookup(weight.flatten(), indices, mask, source)
    with pytest.raises(RuntimeError, match="unsupported weight dtype"):
        tinyops.masked_embedding_lookup(weight.double(), indices, mask, source.double())
    with pytest.raises(RuntimeError, match="unsupported indices dtype"):
        tinyops.masked_embedding_lookup(weight, indices.float(), mask, source)
    with pytest.raises(RuntimeError, match="indices must be contiguous"):
        tinyops.masked_embedding_lookup(weight, indices.t(), mask.t(), source)
    with pytest.raises(RuntimeError, match="mask must be a bool tensor"):
        tinyops.masked_embedding_lookup(weight, indices, mask.int(), source)
    with pytest.raises(RuntimeError, match="mask shape must match indices shape"):
        tinyops.masked_embedding_lookup(weight, indices, mask[0], source)
    with pytest.raises(RuntimeError, match="source must be 2-D"):
        tinyops.masked_embedding_lookup(weight, indices, mask, source.flatten())
    with pytest.raises(RuntimeError, match="source dtype"):
        tinyops.masked_embedding_lookup(weight, indices, mask, source.half())
    with pytest.raises(RuntimeError, match="source has too few rows"):
        tinyops.masked_embedding_lookup(weight, indices, mask,
                                        torch.randn(1, 16, dtype=torch.float32))
    bad_indices = indices.clone()
    bad_indices[0, 0] = 10
    bad_mask = mask.clone()
    bad_mask[0, 0] = False
    with pytest.raises(RuntimeError, match="out of range"):
        tinyops.masked_embedding_lookup(weight, bad_indices, bad_mask, source)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.masked_embedding_lookup(weight, indices.to("cuda:0"),
                                            mask.to("cuda:0"), source)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_masked_embedding_lookup_cuda_graph_and_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(4)
    weight = torch.randn(37, 32, dtype=torch.float32, device=device).to(dtype)
    static_indices = torch.randint(0, 37, (2, 5), device=device)
    # Fixed 4 selected rows so the static source shape stays constant across replays.
    static_mask = torch.tensor(
        [[True, False, True, False, False], [False, True, False, True, False]], device=device
    )
    static_source = torch.randn(6, 32, dtype=torch.float32, device=device).to(dtype)

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.masked_embedding_lookup(weight, static_indices, static_mask, static_source)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = tinyops.masked_embedding_lookup(weight, static_indices, static_mask,
                                                     static_source)

    for seed in (11, 12):
        torch.manual_seed(seed)
        weight.copy_(torch.randn_like(weight))
        static_indices.copy_(torch.randint(0, 37, (2, 5), device=device))
        static_source.copy_(torch.randn_like(static_source))
        graph.replay()
        ref = _reference(weight, static_indices, static_mask, static_source)
        torch.testing.assert_close(static_out, ref, rtol=0, atol=0)

    # Non-default stream and explicit stream= argument.
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        out = tinyops.masked_embedding_lookup(weight, static_indices, static_mask,
                                              static_source)
    stream.synchronize()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)

    side2 = torch.cuda.Stream(device=device)
    side2.wait_stream(torch.cuda.current_stream(device))
    out2 = tinyops.masked_embedding_lookup(weight, static_indices, static_mask, static_source,
                                           stream=side2)
    side2.synchronize()
    torch.testing.assert_close(out2, ref, rtol=0, atol=0)
