"""Tests for tinyops.ngram_embedding_gather (Qwen4 PLE n-gram lookup)."""
from __future__ import annotations

import gc
import os

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _out_dtype(weight):
    return torch.bfloat16 if weight.dtype == torch.float8_e4m3fn else weight.dtype


def _ref(weight, ids, vocab_start, vocab_end, weight_scale):
    head_dim = weight.shape[1]
    flat = ids.reshape(-1)
    in_range = (flat >= vocab_start) & (flat < vocab_end)
    local = torch.where(in_range, flat - vocab_start, torch.zeros_like(flat))
    rows = weight[local].float() * float(weight_scale)
    rows = rows.to(_out_dtype(weight))
    rows = torch.where(in_range.unsqueeze(-1), rows, torch.zeros_like(rows))
    return rows.reshape(*ids.shape[:-1], ids.shape[-1] * head_dim)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "rows,head_dim,ids_shape",
    [
        (64, 1, (3, 16)),
        (64, 7, (5, 16)),
        (64, 8, (0, 16)),
        (64, 16, (256, 16)),
        (64, 160, (7, 16)),
        (64, 257, (2, 3, 4)),
        (64, 32, (16,)),
        (64, 64, (1, 1)),
    ],
    ids=lambda v: str(v),
)
def test_ngram_embedding_gather_basic(device, dtype, rows, head_dim, ids_shape):
    torch.manual_seed(0)
    weight = torch.randn(rows, head_dim, device=device, dtype=dtype)
    ids = torch.randint(-5, rows + 5, ids_shape, dtype=torch.int64, device=device)
    weight_before, ids_before = weight.clone(), ids.clone()

    out = tinyops.ngram_embedding_gather(weight, ids, 0, rows, 1.0)

    ref = _ref(weight, ids, 0, rows, 1.0)
    assert out.shape == (*ids_shape[:-1], ids_shape[-1] * head_dim)
    assert out.dtype == dtype
    assert out.device == weight.device
    assert out.is_contiguous()
    assert torch.equal(out, ref)
    assert torch.equal(weight, weight_before)
    assert torch.equal(ids, ids_before)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("weight_scale", [1.0, 0.5, -0.25, 0.0], ids=str)
@pytest.mark.parametrize(
    "vocab_start,vocab_end", [(0, 20), (5, 15), (40, 64), (20, 20)], ids=str
)
def test_ngram_embedding_gather_shard_and_scale(device, dtype, weight_scale, vocab_start, vocab_end):
    torch.manual_seed(1)
    rows, head_dim = 64, 13
    weight = torch.randn(rows, head_dim, device=device, dtype=dtype)
    ids = torch.randint(-10, 75, (33, 16), dtype=torch.int64, device=device)
    # Pin boundary values explicitly.
    ids[0, :4] = torch.tensor(
        [vocab_start - 1, vocab_start, vocab_end - 1, vocab_end], dtype=torch.int64, device=device
    )

    out = tinyops.ngram_embedding_gather(weight, ids, vocab_start, vocab_end, weight_scale)

    ref = _ref(weight, ids, vocab_start, vocab_end, weight_scale)
    assert out.shape == (33, 16 * head_dim)
    assert torch.equal(out, ref)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_ngram_embedding_gather_int32_ids(device, dtype):
    torch.manual_seed(2)
    rows, head_dim = 32, 24
    weight = torch.randn(rows, head_dim, device=device, dtype=dtype)
    ids = torch.randint(-3, rows + 3, (9, 16), dtype=torch.int32, device=device)

    out = tinyops.ngram_embedding_gather(weight, ids, 0, rows, 2.0)

    ref = _ref(weight, ids.long(), 0, rows, 2.0)
    assert out.dtype == dtype
    assert torch.equal(out, ref)


def test_ngram_embedding_gather_validation():
    weight = torch.randn(8, 4, dtype=torch.float32)
    ids = torch.randint(0, 8, (2, 4), dtype=torch.int64)

    with pytest.raises(RuntimeError, match="unsupported weight dtype"):
        tinyops.ngram_embedding_gather(weight.int(), ids, 0, 8, 1.0)
    with pytest.raises(RuntimeError, match="weight must be contiguous"):
        tinyops.ngram_embedding_gather(torch.randn(4, 8).t(), ids, 0, 8, 1.0)
    with pytest.raises(RuntimeError, match="weight must be 2-D"):
        tinyops.ngram_embedding_gather(torch.randn(8, 1, 4), ids, 0, 8, 1.0)
    with pytest.raises(RuntimeError, match="head_dim must be > 0"):
        tinyops.ngram_embedding_gather(torch.randn(8, 0), ids, 0, 8, 1.0)
    with pytest.raises(RuntimeError, match="ids must be int32 or int64"):
        tinyops.ngram_embedding_gather(weight, ids.int().to(torch.int16), 0, 8, 1.0)
    with pytest.raises(RuntimeError, match="ids must be contiguous"):
        tinyops.ngram_embedding_gather(weight, torch.randint(0, 8, (4, 2)).t(), 0, 8, 1.0)
    with pytest.raises(RuntimeError, match="ids must have at least 1 dimension"):
        tinyops.ngram_embedding_gather(weight, torch.tensor(1, dtype=torch.int64), 0, 8, 1.0)
    with pytest.raises(RuntimeError, match="ids last dimension must be > 0"):
        tinyops.ngram_embedding_gather(weight, torch.zeros(2, 0, dtype=torch.int64), 0, 8, 1.0)
    with pytest.raises(RuntimeError, match="vocab_start must be >= 0"):
        tinyops.ngram_embedding_gather(weight, ids, -1, 8, 1.0)
    with pytest.raises(RuntimeError, match="vocab_end"):
        tinyops.ngram_embedding_gather(weight, ids, 5, 4, 1.0)
    with pytest.raises(RuntimeError, match="exceeds weight rows"):
        tinyops.ngram_embedding_gather(weight, ids, 0, 9, 1.0)

    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="ids must be on the same device as weight"):
            tinyops.ngram_embedding_gather(weight.cuda(), ids, 0, 8, 1.0)


def test_ngram_embedding_gather_torch_ops_namespace():
    torch.manual_seed(3)
    weight = torch.randn(16, 8, dtype=torch.bfloat16)
    ids = torch.randint(-2, 18, (5, 4), dtype=torch.int64)
    out = torch.ops.tinyops.ngram_embedding_gather(weight, ids, 2, 14, 0.75)
    assert torch.equal(out, _ref(weight, ids, 2, 14, 0.75))


@requires_cuda
@pytest.mark.parametrize("tokens", [1, 64], ids=["decode", "prefill"])
def test_ngram_embedding_gather_cuda_graph_capture_replay(tokens):
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.manual_seed(4)
    weight = torch.randn(32, 16, device=device, dtype=dtype)
    static_ids = torch.randint(-2, 34, (tokens, 16), dtype=torch.int64, device=device)

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.ngram_embedding_gather(weight, static_ids, 4, 28, 0.5)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = tinyops.ngram_embedding_gather(weight, static_ids, 4, 28, 0.5)

    for seed in (20, 21):
        torch.manual_seed(seed)
        static_ids.copy_(torch.randint(-2, 34, (tokens, 16), dtype=torch.int64, device=device))
        graph.replay()
        assert torch.equal(static_out, _ref(weight, static_ids, 4, 28, 0.5))


@requires_cuda
def test_ngram_embedding_gather_non_default_stream():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.manual_seed(5)
    weight = torch.randn(32, 64, device=device, dtype=dtype)
    ids = torch.randint(-2, 34, (64, 16), dtype=torch.int64, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        out = tinyops.ngram_embedding_gather(weight, ids, 2, 30, 1.5)
    stream.synchronize()
    assert torch.equal(out, _ref(weight, ids, 2, 30, 1.5))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("head_dim", [1, 7, 8, 16, 160, 257])
@pytest.mark.parametrize("weight_scale", [1.0, 0.25, -0.5], ids=str)
def test_ngram_embedding_gather_fp8(device, head_dim, weight_scale):
    """float8_e4m3fn tables dequantize to bfloat16 (sglang output_dtype)."""
    torch.manual_seed(10)
    rows = 32
    weight = (torch.randn(rows, head_dim, device=device, dtype=torch.float32) * 0.5).to(
        torch.float8_e4m3fn
    )
    ids = torch.randint(-4, rows + 4, (5, 16), dtype=torch.int64, device=device)
    weight_before, ids_before = weight.clone(), ids.clone()

    out = tinyops.ngram_embedding_gather(weight, ids, 3, 29, weight_scale)

    ref = _ref(weight, ids, 3, 29, weight_scale)
    assert out.shape == (5, 16 * head_dim)
    assert out.dtype == torch.bfloat16
    assert out.device == weight.device
    assert out.is_contiguous()
    assert torch.equal(out, ref)
    assert torch.equal(weight.view(torch.uint8), weight_before.view(torch.uint8))
    assert torch.equal(ids, ids_before)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "rows,vocab_start,vocab_end,ids_shape",
    [
        (16, 0, 16, (3, 4)),
        (16, 5, 15, (4, 16)),
        (16, 8, 8, (2, 8)),
        (16, 0, 16, (0, 16)),
        (16, 2, 10, (2, 3, 4)),
    ],
    ids=str,
)
def test_ngram_embedding_gather_fp8_shard(device, rows, vocab_start, vocab_end, ids_shape):
    torch.manual_seed(11)
    head_dim = 16
    weight = (torch.randn(rows, head_dim, device=device) * 0.5).to(torch.float8_e4m3fn)
    ids = torch.randint(-3, rows + 3, ids_shape, dtype=torch.int64, device=device)
    out = tinyops.ngram_embedding_gather(weight, ids, vocab_start, vocab_end, 0.75)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, _ref(weight, ids, vocab_start, vocab_end, 0.75))


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn], ids=str)
def test_ngram_embedding_gather_fp8_and_dtypes_int32_ids(dtype):
    torch.manual_seed(12)
    rows, head_dim = 24, 160
    weight = (torch.randn(rows, head_dim, dtype=torch.float32) * 0.5).to(dtype).cuda()
    ids = torch.randint(-2, rows + 2, (6, 16), dtype=torch.int32, device="cuda")
    out = tinyops.ngram_embedding_gather(weight, ids, 0, rows, 0.5)
    assert out.dtype == _out_dtype(weight)
    assert torch.equal(out, _ref(weight.cpu(), ids.cpu(), 0, rows, 0.5).cuda())


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn], ids=str)
@pytest.mark.parametrize("head_dim", [1, 8, 160])
@pytest.mark.parametrize("weight_scale", [1.0, 0.5], ids=str)
def test_ngram_embedding_gather_pinned_host(dtype, head_dim, weight_scale):
    """Pinned CPU table + CUDA ids reads host rows directly via UVA."""
    torch.manual_seed(13)
    rows = 32
    weight = (
        (torch.randn(rows, head_dim, dtype=torch.float32) * 0.5).to(dtype).pin_memory()
    )
    assert weight.is_pinned() and weight.device.type == "cpu"
    ids = torch.randint(-4, rows + 4, (7, 16), dtype=torch.int64, device="cuda")
    ids_before = ids.clone()

    out = tinyops.ngram_embedding_gather(weight, ids, 4, 28, weight_scale)

    ref = _ref(weight, ids.cpu(), 4, 28, weight_scale)
    assert out.device.type == "cuda"
    assert out.dtype == _out_dtype(weight)
    assert out.is_contiguous()
    assert torch.equal(out.cpu(), ref)
    assert torch.equal(ids, ids_before)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn], ids=str)
def test_ngram_embedding_gather_pinned_host_int32_ids(dtype):
    torch.manual_seed(14)
    rows, head_dim = 20, 8
    weight = (torch.randn(rows, head_dim) * 0.5).to(dtype).pin_memory()
    ids = torch.randint(-2, rows + 2, (4, 8), dtype=torch.int32, device="cuda")
    out = tinyops.ngram_embedding_gather(weight, ids, 2, 18, 1.5)
    assert torch.equal(out.cpu(), _ref(weight, ids.cpu(), 2, 18, 1.5))


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=str)
def test_ngram_embedding_gather_pinned_host_cuda_graph(dtype):
    """The pinned host table path is a single kernel and captures in a CUDA Graph."""
    device = torch.device("cuda:0")
    torch.manual_seed(15)
    rows, head_dim = 32, 16
    weight = (torch.randn(rows, head_dim, dtype=torch.float32) * 0.5).to(dtype).pin_memory()
    static_ids = torch.randint(-2, rows + 2, (64, 16), dtype=torch.int64, device=device)

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.ngram_embedding_gather(weight, static_ids, 4, 28, 0.5)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = tinyops.ngram_embedding_gather(weight, static_ids, 4, 28, 0.5)

    for seed in (30, 31):
        torch.manual_seed(seed)
        static_ids.copy_(torch.randint(-2, rows + 2, (64, 16), dtype=torch.int64, device=device))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(static_out.cpu(), _ref(weight, static_ids.cpu(), 4, 28, 0.5))


@requires_cuda
def test_ngram_embedding_gather_pinned_host_grid_stride():
    """Host table path with more than 65535 rows exercises the grid-stride loop."""
    torch.manual_seed(16)
    tokens = 70_000
    rows, head_dim = 32, 1
    weight = (torch.randn(rows, head_dim) * 0.5).to(torch.bfloat16).pin_memory()
    ids = torch.randint(-2, rows + 2, (tokens, 16), dtype=torch.int64, device="cuda")
    out = tinyops.ngram_embedding_gather(weight, ids, 0, rows, 0.5)
    assert out.shape == (tokens, 16)
    chunk = 8192
    for start in range(0, tokens, chunk):
        end = min(start + chunk, tokens)
        ref = _ref(weight, ids[start:end].cpu(), 0, rows, 0.5)
        assert torch.equal(out[start:end].cpu(), ref)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn], ids=str)
@pytest.mark.parametrize(
    "rows,vocab_start,vocab_end,ids_shape",
    [
        (16, 0, 16, (3, 4)),
        (32, 5, 25, (6, 16)),
        (16, 8, 8, (2, 8)),
        (16, 0, 16, (0, 16)),
    ],
    ids=str,
)
def test_ngram_embedding_gather_pageable_host_staging(dtype, rows, vocab_start, vocab_end, ids_shape):
    """Pageable / mmap CPU tables are staged row-by-row on the host for CUDA ids."""
    torch.manual_seed(17)
    head_dim = 16
    weight = (torch.randn(rows, head_dim, dtype=torch.float32) * 0.5).to(dtype)
    assert weight.device.type == "cpu" and not weight.is_pinned()
    ids = torch.randint(-4, rows + 4, ids_shape, dtype=torch.int64, device="cuda")
    ids_before = ids.clone()

    out = tinyops.ngram_embedding_gather(weight, ids, vocab_start, vocab_end, 0.75)

    assert out.device.type == "cuda"
    assert out.dtype == _out_dtype(weight)
    assert out.shape == (*ids_shape[:-1], ids_shape[-1] * head_dim)
    assert torch.equal(out.cpu(), _ref(weight, ids.cpu(), vocab_start, vocab_end, 0.75))
    assert torch.equal(ids, ids_before)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn], ids=str)
def test_ngram_embedding_gather_pageable_host_int32_ids(dtype):
    torch.manual_seed(18)
    rows, head_dim = 24, 8
    weight = (torch.randn(rows, head_dim) * 0.5).to(dtype)
    ids = torch.randint(-2, rows + 2, (5, 8), dtype=torch.int32, device="cuda")
    out = tinyops.ngram_embedding_gather(weight, ids, 2, 20, 1.25)
    assert torch.equal(out.cpu(), _ref(weight, ids.cpu(), 2, 20, 1.25))


@requires_cuda
def test_ngram_embedding_gather_raw_ops_pageable_host():
    """Direct torch.ops call cannot stage; either pageable access works or it errors clearly."""
    torch.manual_seed(19)
    rows, head_dim = 16, 8
    weight = torch.randn(rows, head_dim, dtype=torch.bfloat16)
    ids = torch.randint(0, rows, (3, 4), dtype=torch.int64, device="cuda")
    try:
        out = torch.ops.tinyops.ngram_embedding_gather(weight, ids, 0, rows, 0.5)
    except RuntimeError as exc:
        assert "pageable CPU weight" in str(exc)
    else:
        assert torch.equal(out.cpu(), _ref(weight, ids.cpu(), 0, rows, 0.5))


def test_ngram_embedding_gather_mmap_table(tmp_path):
    """A file-backed mmap table works for CPU ids and (via staging) for CUDA ids."""
    torch.manual_seed(20)
    rows, head_dim = 32, 16
    data = (torch.randn(rows, head_dim, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    nbytes = rows * head_dim * 2
    path = tmp_path / "ngram_table.bin"
    with open(path, "wb") as handle:
        handle.truncate(nbytes)
    storage = torch.from_file(str(path), shared=True, size=nbytes, dtype=torch.uint8)
    table = storage.view(torch.bfloat16).view(rows, head_dim)
    table.copy_(data)
    assert table.device.type == "cpu" and not table.is_pinned()

    ids = torch.randint(-2, rows + 2, (4, 16), dtype=torch.int64)
    out_cpu = tinyops.ngram_embedding_gather(table, ids, 2, 30, 0.5)
    assert torch.equal(out_cpu, _ref(data, ids, 2, 30, 0.5))

    out_cuda = None
    if CUDA_AVAILABLE:
        ids_cuda = ids.cuda()
        out_cuda = tinyops.ngram_embedding_gather(table, ids_cuda, 2, 30, 0.5)
        assert out_cuda.device.type == "cuda"
        assert torch.equal(out_cuda.cpu(), _ref(data, ids, 2, 30, 0.5))

    del out_cpu, out_cuda, table, storage
    gc.collect()
    try:
        os.remove(path)
    except OSError:
        pass


@requires_cuda
def test_ngram_embedding_gather_grid_stride_large():
    """More rows than 65535 blocks (rows > 16.7M) exercises the grid-stride loop."""
    device = torch.device("cuda:0")
    tokens = 1_100_000
    torch.manual_seed(6)
    weight = torch.randn(64, 1, device=device, dtype=torch.float32)
    ids = torch.randint(-5, 70, (tokens, 16), dtype=torch.int64, device=device)
    out = tinyops.ngram_embedding_gather(weight, ids, 0, 64, 0.5)
    assert out.shape == (tokens, 16)
    chunk = 65536
    for start in range(0, tokens, chunk):
        end = min(start + chunk, tokens)
        ref = _ref(weight, ids[start:end], 0, 64, 0.5)
        assert torch.equal(out[start:end], ref)
