"""Tests for tinyops.cu_seqlens_from_grid."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
INDEX_DTYPES = [torch.int32, torch.int64]


def _ref(grid_thw: torch.Tensor) -> torch.Tensor:
    cu = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
        dim=0, dtype=torch.int32
    )
    return torch.cat([torch.zeros(1, dtype=torch.int32), cu])


GRIDS = [
    [[1, 2, 2]],
    [[1, 2, 2], [2, 2, 3]],
    [[2, 4, 4], [1, 3, 5], [3, 1, 1]],
    [[1, 1, 1], [4, 2, 2]],
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES, ids=str)
@pytest.mark.parametrize("grid", GRIDS, ids=str)
def test_cu_seqlens_from_grid(device, index_dtype, grid):
    g = torch.tensor(grid, dtype=index_dtype, device=device)
    cu = tinyops.cu_seqlens_from_grid(g)
    ref = _ref(g.cpu())
    assert cu.dtype == torch.int32
    assert cu.device == g.device
    assert cu.shape == ref.shape
    assert torch.equal(cu.cpu(), ref)


@pytest.mark.parametrize("device", DEVICES)
def test_cu_seqlens_from_grid_edge_cases(device):
    # no images -> [0]
    empty = torch.empty(0, 3, dtype=torch.int64, device=device)
    cu = tinyops.cu_seqlens_from_grid(empty)
    assert cu.tolist() == [0]
    # zero temporal frames -> only [0]
    g = torch.tensor([[0, 4, 4]], dtype=torch.int32, device=device)
    assert tinyops.cu_seqlens_from_grid(g).tolist() == [0]
    # zero-area frames -> repeated offsets
    g = torch.tensor([[2, 0, 3], [1, 2, 2]], dtype=torch.int64, device=device)
    assert tinyops.cu_seqlens_from_grid(g).tolist() == [0, 0, 0, 4]


def test_cu_seqlens_from_grid_rejects_bad_inputs():
    with pytest.raises(RuntimeError, match="int32 or int64"):
        tinyops.cu_seqlens_from_grid(torch.ones(1, 3))
    with pytest.raises(RuntimeError, match=r"\(num_images, 3\)"):
        tinyops.cu_seqlens_from_grid(torch.ones(3, dtype=torch.int64))
    with pytest.raises(RuntimeError, match=r"\(num_images, 3\)"):
        tinyops.cu_seqlens_from_grid(torch.ones(2, 2, dtype=torch.int64))
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.cu_seqlens_from_grid(torch.ones(2, 4, dtype=torch.int64)[:, :3])
    with pytest.raises(RuntimeError, match="non-negative"):
        tinyops.cu_seqlens_from_grid(torch.tensor([[1, 2, 2], [-1, 2, 2]]))
    with pytest.raises(RuntimeError, match="non-negative"):
        tinyops.cu_seqlens_from_grid(torch.tensor([[1, -2, 2]]))
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="non-negative"):
            tinyops.cu_seqlens_from_grid(torch.tensor([[1, 2, -2]], device="cuda:0"))


def test_cu_seqlens_from_grid_torch_ops_namespace():
    g = torch.tensor([[1, 2, 2], [2, 2, 3]], dtype=torch.int32)
    c1 = tinyops.cu_seqlens_from_grid(g)
    c2 = torch.ops.tinyops.cu_seqlens_from_grid(g)
    assert torch.equal(c1, c2)


requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


@requires_cuda
def test_cu_seqlens_from_grid_non_default_stream():
    device = torch.device("cuda:0")
    g = torch.tensor([[2, 4, 4], [1, 3, 5]], dtype=torch.int64, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        cu = tinyops.cu_seqlens_from_grid(g)
    stream.synchronize()
    assert cu.device == g.device
    assert torch.equal(cu.cpu(), _ref(g.cpu()))
