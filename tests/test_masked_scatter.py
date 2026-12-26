"""Tests for tinyops.masked_scatter."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def _ref(input, mask, source):
    mask_full = mask
    if mask.dim() == input.dim() - 1:
        mask_full = mask.unsqueeze(-1).expand_as(input)
    return input.masked_scatter(mask_full, source)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("full_mask", [False, True], ids=["row_mask", "full_mask"])
@pytest.mark.parametrize(
    "leading,n_true",
    [((3, 7), 0), ((3, 7), 1), ((3, 7), 5), ((3, 7), 21), ((2, 4, 5), 7), ((9,), 4)],
)
def test_masked_scatter(device, dtype, full_mask, leading, n_true):
    torch.manual_seed(0)
    hidden = 32
    input = (torch.randn(*leading, hidden, dtype=torch.float32, device=device) * 2.0).to(dtype)
    rows = input.numel() // hidden
    mask = torch.zeros(rows, dtype=torch.bool, device=device)
    perm = torch.randperm(rows, device=device)[:n_true]
    mask[perm] = True
    mask = mask.view(*leading)
    source = torch.randn(n_true + 2, hidden, dtype=torch.float32, device=device).to(dtype)
    input_before = input.clone()

    mask_arg = mask.unsqueeze(-1).expand_as(input).contiguous() if full_mask else mask
    y = tinyops.masked_scatter(input, mask_arg, source)

    assert y.shape == input.shape
    assert y.dtype == dtype and y.device == input.device and y.is_contiguous()
    torch.testing.assert_close(y, _ref(input, mask, source), rtol=0, atol=0)
    torch.testing.assert_close(input, input_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("hidden", [1, 7, 256, 4096], ids=str)
def test_masked_scatter_hidden_sizes(device, dtype, hidden):
    torch.manual_seed(1)
    input = torch.randn(2, 5, hidden, device=device).to(dtype)
    mask = torch.zeros(2, 5, dtype=torch.bool, device=device)
    mask[0, 1] = True
    mask[1, 3] = True
    source = torch.randn(2, hidden, device=device).to(dtype)
    y = tinyops.masked_scatter(input, mask, source)
    torch.testing.assert_close(y, _ref(input, mask, source), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_masked_scatter_empty(device):
    input = torch.empty(0, 16, dtype=torch.float32, device=device)
    mask = torch.empty(0, dtype=torch.bool, device=device)
    source = torch.empty(0, 16, dtype=torch.float32, device=device)
    y = tinyops.masked_scatter(input, mask, source)
    assert y.shape == (0, 16)

    input2 = torch.empty(3, 0, dtype=torch.float32, device=device)
    mask2 = torch.ones(3, dtype=torch.bool, device=device)
    y2 = tinyops.masked_scatter(input2, mask2, torch.empty(3, 0, device=device))
    assert y2.shape == (3, 0)


def test_masked_scatter_rejects_bad_inputs():
    input = torch.randn(2, 5, 16)
    mask = torch.zeros(2, 5, dtype=torch.bool)
    source = torch.randn(2, 16)
    with pytest.raises(RuntimeError, match="mask must be a bool"):
        tinyops.masked_scatter(input, mask.to(torch.uint8), source)
    with pytest.raises(RuntimeError, match="mask shape must match"):
        tinyops.masked_scatter(input, torch.zeros(2, 6, dtype=torch.bool), source)
    with pytest.raises(RuntimeError, match="mask must be"):
        tinyops.masked_scatter(input, torch.zeros(2, dtype=torch.bool), source)
    with pytest.raises(RuntimeError, match="source must be 2-D"):
        tinyops.masked_scatter(input, mask, torch.randn(2, 5, 16))
    with pytest.raises(RuntimeError, match="source dtype"):
        tinyops.masked_scatter(input, mask, source.half())
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.masked_scatter(input.transpose(0, 1), mask, source)
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.masked_scatter(input, mask, torch.randn(16, 2).t())
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.masked_scatter(input.double(), mask, source.double())
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.masked_scatter(input, mask.to("cuda:0"), source)

    mask_all = torch.ones(2, 5, dtype=torch.bool)
    with pytest.raises(RuntimeError, match="too few rows"):
        tinyops.masked_scatter(input, mask_all, torch.randn(3, 16))


def test_masked_scatter_torch_ops_namespace():
    torch.manual_seed(2)
    input = torch.randn(2, 4, 8)
    mask = torch.tensor([[True, False, True, False], [False, True, False, False]])
    source = torch.randn(3, 8)
    torch.testing.assert_close(
        torch.ops.tinyops.masked_scatter(input, mask, source),
        tinyops.masked_scatter(input, mask, source),
        rtol=0,
        atol=0,
    )


requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_masked_scatter_cuda_graph(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    input = torch.randn(2, 8, 64, device=device).to(dtype)
    mask = torch.zeros(2, 8, dtype=torch.bool, device=device)
    mask[0, 2] = True
    mask[1, 5] = True
    source = torch.randn(2, 64, device=device).to(dtype)
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.masked_scatter(input, mask, source)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = tinyops.masked_scatter(input, mask, source)
    new_source = torch.randn(2, 64, device=device).to(dtype)
    source.copy_(new_source)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, _ref(input, mask, source), rtol=0, atol=0)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_masked_scatter_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(4)
    input = torch.randn(2, 8, 64, device=device).to(dtype)
    mask = torch.zeros(2, 8, dtype=torch.bool, device=device)
    mask[0, 1] = True
    mask[1, 6] = True
    source = torch.randn(2, 64, device=device).to(dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        y = tinyops.masked_scatter(input, mask, source)
    stream.synchronize()
    torch.testing.assert_close(y, _ref(input, mask, source), rtol=0, atol=0)
