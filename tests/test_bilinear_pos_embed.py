"""Tests for tinyops.bilinear_pos_embed."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
INDEX_DTYPES = [torch.int64, torch.int32]
WEIGHT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOL = {
    torch.float32: dict(rtol=2e-5, atol=2e-5),
    torch.float16: dict(rtol=4e-3, atol=3e-3),
    torch.bfloat16: dict(rtol=3e-2, atol=2e-2),
}


def _ref(pos_weight, indices, weights):
    corners = pos_weight[indices.long()].float() * weights.float()[:, :, None]
    return corners.sum(dim=0).to(pos_weight.dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES, ids=str)
@pytest.mark.parametrize("n,hidden", [(0, 64), (1, 7), (17, 64), (33, 128)])
def test_bilinear_pos_embed(device, dtype, index_dtype, n, hidden):
    torch.manual_seed(0)
    pos_weight = (torch.randn(16, hidden, dtype=torch.float32, device=device) * 2.0).to(dtype)
    indices = torch.randint(0, 16, (4, n), dtype=index_dtype, device=device)
    weights = torch.rand(4, n, dtype=torch.float32, device=device)
    pw_before = pos_weight.clone()

    y = tinyops.bilinear_pos_embed(pos_weight, indices, weights)
    assert y.shape == (n, hidden)
    assert y.dtype == dtype and y.device == pos_weight.device and y.is_contiguous()
    torch.testing.assert_close(y, _ref(pos_weight, indices, weights), **TOL[dtype])
    torch.testing.assert_close(pos_weight, pw_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("w_dtype", WEIGHT_DTYPES, ids=str)
def test_bilinear_pos_embed_weight_dtypes(device, w_dtype):
    torch.manual_seed(1)
    pos_weight = torch.randn(9, 32, dtype=torch.float32, device=device)
    indices = torch.randint(0, 9, (4, 5), device=device)
    weights = torch.rand(4, 5, dtype=torch.float32, device=device).to(w_dtype)
    y = tinyops.bilinear_pos_embed(pos_weight, indices, weights)
    torch.testing.assert_close(y, _ref(pos_weight, indices, weights), **TOL[torch.float32])


def test_bilinear_pos_embed_rejects_bad_inputs():
    pos = torch.randn(8, 16)
    idx = torch.randint(0, 8, (4, 5))
    w = torch.rand(4, 5)
    with pytest.raises(RuntimeError, match="pos_weight must be 2-D"):
        tinyops.bilinear_pos_embed(torch.randn(8), idx, w)
    with pytest.raises(RuntimeError, match=r"\(4, N\)"):
        tinyops.bilinear_pos_embed(pos, torch.randint(0, 8, (3, 5)), w)
    with pytest.raises(RuntimeError, match="matching indices"):
        tinyops.bilinear_pos_embed(pos, idx, torch.rand(4, 6))
    with pytest.raises(RuntimeError, match="indices must be int32 or int64"):
        tinyops.bilinear_pos_embed(pos, idx.float(), w)
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.bilinear_pos_embed(pos.t(), idx, w)
    with pytest.raises(RuntimeError, match="weights must be floating point"):
        tinyops.bilinear_pos_embed(pos, idx, torch.zeros(4, 5, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="weights must be contiguous"):
        tinyops.bilinear_pos_embed(pos, idx, torch.rand(5, 4).t())
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.bilinear_pos_embed(pos, idx.to("cuda:0"), w)


def test_bilinear_pos_embed_torch_ops_namespace():
    torch.manual_seed(2)
    pos = torch.randn(8, 16)
    idx = torch.randint(0, 8, (4, 5))
    w = torch.rand(4, 5)
    torch.testing.assert_close(
        torch.ops.tinyops.bilinear_pos_embed(pos, idx, w),
        tinyops.bilinear_pos_embed(pos, idx, w),
        rtol=0,
        atol=0,
    )


requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_bilinear_pos_embed_cuda_graph(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    pos = torch.randn(16, 64, device=device).to(dtype)
    idx = torch.randint(0, 16, (4, 32), device=device)
    w = torch.rand(4, 32, device=device)
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.bilinear_pos_embed(pos, idx, w)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = tinyops.bilinear_pos_embed(pos, idx, w)
    new_idx = torch.randint(0, 16, (4, 32), device=device)
    new_w = torch.rand(4, 32, device=device)
    idx.copy_(new_idx)
    w.copy_(new_w)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, _ref(pos, idx, w), **TOL[dtype])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_bilinear_pos_embed_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(4)
    pos = torch.randn(16, 64, device=device).to(dtype)
    idx = torch.randint(0, 16, (4, 32), device=device)
    w = torch.rand(4, 32, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        y = tinyops.bilinear_pos_embed(pos, idx, w)
    stream.synchronize()
    torch.testing.assert_close(y, _ref(pos, idx, w), **TOL[dtype])
