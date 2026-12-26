"""Tests for tinyops.embedding against torch.nn.functional.embedding."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
INDEX_DTYPES = [torch.int64, torch.int32]
SHAPES = [
    (),
    (1,),
    (7,),
    (33,),
    (4, 8),
    (2, 3, 5),
]


def _reference(weight, indices):
    return F.embedding(indices, weight)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_embedding(device, dtype, index_dtype, shape):
    torch.manual_seed(0)
    vocab, hidden = 37, 64
    weight = (torch.randn(vocab, hidden, dtype=torch.float32, device=device) * 2.0).to(dtype)
    indices = torch.randint(0, vocab, shape, dtype=index_dtype, device=device)
    weight_before = weight.clone()

    y = tinyops.embedding(weight, indices)

    assert y.shape == (*shape, hidden)
    assert y.dtype == weight.dtype
    assert y.device == weight.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, _reference(weight, indices), rtol=0, atol=0)
    torch.testing.assert_close(weight, weight_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("hidden", [1, 7, 8, 16, 33, 1024], ids=str)
def test_embedding_hidden_sizes(device, dtype, hidden):
    torch.manual_seed(1)
    vocab = 11
    weight = (torch.randn(vocab, hidden, dtype=torch.float32, device=device) * 2.0).to(dtype)
    indices = torch.randint(0, vocab, (5, 3), dtype=torch.int64, device=device)

    y = tinyops.embedding(weight, indices)

    assert y.shape == (5, 3, hidden)
    torch.testing.assert_close(y, _reference(weight, indices), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0,), (2, 0, 3)], ids=str)
def test_embedding_empty_indices(device, shape):
    weight = torch.randn(5, 8, dtype=torch.float32, device=device)
    indices = torch.empty(shape, dtype=torch.int64, device=device)

    y = tinyops.embedding(weight, indices)

    assert y.shape == (*shape, 8)
    assert y.dtype == weight.dtype
    assert y.device == weight.device


@pytest.mark.parametrize("device", DEVICES)
def test_embedding_zero_hidden(device):
    weight = torch.empty(5, 0, dtype=torch.float32, device=device)
    indices = torch.randint(0, 5, (3,), dtype=torch.int64, device=device)

    y = tinyops.embedding(weight, indices)

    assert y.shape == (3, 0)
    assert y.dtype == weight.dtype
    assert y.device == weight.device


@pytest.mark.parametrize("device", DEVICES)
def test_embedding_rejects_non_contiguous(device):
    weight = torch.randn(8, 8, dtype=torch.float32, device=device).t()
    indices = torch.zeros(4, dtype=torch.int64, device=device)
    assert not weight.is_contiguous()

    with pytest.raises(RuntimeError, match="weight must be contiguous"):
        tinyops.embedding(weight, indices)

    weight_c = torch.randn(8, 8, dtype=torch.float32, device=device)
    indices_nc = torch.zeros(4, 4, dtype=torch.int64, device=device).t()
    assert not indices_nc.is_contiguous()

    with pytest.raises(RuntimeError, match="indices must be contiguous"):
        tinyops.embedding(weight_c, indices_nc)


@pytest.mark.parametrize("dtype", [torch.int32, torch.float64], ids=str)
def test_embedding_rejects_unsupported_weight_dtype(dtype):
    weight = torch.arange(16, device="cpu").to(dtype).reshape(4, 4)
    indices = torch.zeros(2, dtype=torch.int64)

    with pytest.raises(RuntimeError, match="unsupported weight dtype"):
        tinyops.embedding(weight, indices)


@pytest.mark.parametrize("dtype", [torch.int16, torch.uint8, torch.float32], ids=str)
def test_embedding_rejects_unsupported_index_dtype(dtype):
    weight = torch.randn(4, 4, dtype=torch.float32)
    indices = torch.zeros(2, device="cpu").to(dtype)

    with pytest.raises(RuntimeError, match="unsupported indices dtype"):
        tinyops.embedding(weight, indices)


def test_embedding_rejects_bad_inputs():
    weight = torch.randn(4, 4, dtype=torch.float32)
    indices = torch.zeros(2, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="2-D"):
        tinyops.embedding(torch.randn(4, dtype=torch.float32), indices)
    with pytest.raises(RuntimeError, match="2-D"):
        tinyops.embedding(torch.randn(2, 4, 4, dtype=torch.float32), indices)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.embedding(weight, indices.to("cuda:0"))


def test_torch_ops_namespace():
    weight = torch.randn(16, 32, dtype=torch.float32)
    indices = torch.randint(0, 16, (4,), dtype=torch.int64)
    torch.testing.assert_close(
        torch.ops.tinyops.embedding(weight, indices),
        _reference(weight, indices),
        rtol=0,
        atol=0,
    )


requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES, ids=str)
def test_embedding_cuda_graph_capture_replay(dtype, index_dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(1)
    vocab, hidden = 128, 1024
    weight = (torch.randn(vocab, hidden, dtype=torch.float32, device=device) * 2.0).to(dtype)
    static_indices = torch.randint(0, vocab, (256,), dtype=index_dtype, device=device)

    # Warm up on a side stream so capture does not include lazy initialization.
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.embedding(weight, static_indices)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.embedding(weight, static_indices)

    for seed in (1, 2):
        torch.manual_seed(seed)
        new_indices = torch.randint(0, vocab, (256,), dtype=index_dtype, device=device)
        static_indices.copy_(new_indices)
        graph.replay()
        torch.testing.assert_close(
            static_y, _reference(weight, static_indices), rtol=0, atol=0
        )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_embedding_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(2)
    weight = (torch.randn(256, 4096, dtype=torch.float32, device=device) * 2.0).to(dtype)
    indices = torch.randint(0, 256, (512,), dtype=torch.int64, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.embedding(weight, indices)
    stream.synchronize()

    torch.testing.assert_close(y, _reference(weight, indices), rtol=0, atol=0)
