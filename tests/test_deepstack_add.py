"""Tests for tinyops.deepstack_add."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOL = {
    torch.float32: dict(rtol=0, atol=0),
    torch.float16: dict(rtol=4e-3, atol=3e-3),
    torch.bfloat16: dict(rtol=3e-2, atol=2e-2),
}


def _ref(hidden, mask, visual):
    ref = hidden.clone()
    if mask.dim() == hidden.dim():
        mask = mask[..., 0]
    ref[mask] = (hidden.float()[mask] + visual.float()).to(hidden.dtype)
    return ref


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("full_mask", [False, True], ids=["row_mask", "full_mask"])
@pytest.mark.parametrize(
    "leading,n_true",
    [((3, 7), 0), ((3, 7), 1), ((3, 7), 5), ((3, 7), 21), ((2, 4, 5), 7), ((9,), 4)],
)
def test_deepstack_add(device, dtype, full_mask, leading, n_true):
    torch.manual_seed(0)
    hidden_size = 32
    hidden = (torch.randn(*leading, hidden_size, dtype=torch.float32, device=device)).to(dtype)
    rows = hidden.numel() // hidden_size
    mask = torch.zeros(rows, dtype=torch.bool, device=device)
    perm = torch.randperm(rows, device=device)[:n_true]
    mask[perm] = True
    mask = mask.view(*leading)
    visual = torch.randn(n_true, hidden_size, dtype=torch.float32, device=device).to(dtype)
    hidden_before = hidden.clone()
    mask_arg = mask.unsqueeze(-1).expand_as(hidden).contiguous() if full_mask else mask

    y = tinyops.deepstack_add(hidden, mask_arg, visual)

    assert y.shape == hidden.shape
    assert y.dtype == dtype and y.device == hidden.device and y.is_contiguous()
    assert y.data_ptr() != hidden.data_ptr()
    torch.testing.assert_close(y, _ref(hidden, mask, visual), **TOL[dtype])
    torch.testing.assert_close(hidden, hidden_before, rtol=0, atol=0)

    hidden_inplace = hidden.clone()
    y2 = tinyops.deepstack_add(hidden_inplace, mask_arg, visual, inplace=True)
    assert y2.data_ptr() == hidden_inplace.data_ptr()
    torch.testing.assert_close(hidden_inplace, _ref(hidden, mask, visual), **TOL[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("hidden_size", [1, 7, 256, 4096], ids=str)
def test_deepstack_add_hidden_sizes(device, dtype, hidden_size):
    torch.manual_seed(1)
    hidden = torch.randn(2, 5, hidden_size, device=device).to(dtype)
    mask = torch.zeros(2, 5, dtype=torch.bool, device=device)
    mask[0, 1] = True
    mask[1, 3] = True
    visual = torch.randn(2, hidden_size, device=device).to(dtype)
    y = tinyops.deepstack_add(hidden, mask, visual)
    torch.testing.assert_close(y, _ref(hidden, mask, visual), **TOL[dtype])


@pytest.mark.parametrize("device", DEVICES)
def test_deepstack_add_empty(device):
    hidden = torch.empty(0, 16, dtype=torch.float32, device=device)
    mask = torch.empty(0, dtype=torch.bool, device=device)
    y = tinyops.deepstack_add(hidden, mask, torch.empty(0, 16, device=device))
    assert y.shape == (0, 16)

    hidden2 = torch.empty(3, 0, dtype=torch.float32, device=device)
    mask2 = torch.ones(3, dtype=torch.bool, device=device)
    y2 = tinyops.deepstack_add(hidden2, mask2, torch.empty(3, 0, device=device))
    assert y2.shape == (3, 0)


def test_deepstack_add_rejects_bad_inputs():
    hidden = torch.randn(2, 5, 16)
    mask = torch.zeros(2, 5, dtype=torch.bool)
    visual = torch.randn(2, 16)
    with pytest.raises(RuntimeError, match="mask must be a bool"):
        tinyops.deepstack_add(hidden, mask.to(torch.uint8), visual)
    with pytest.raises(RuntimeError, match="mask shape must match"):
        tinyops.deepstack_add(hidden, torch.zeros(2, 6, dtype=torch.bool), visual)
    with pytest.raises(RuntimeError, match="source must be 2-D"):
        tinyops.deepstack_add(hidden, mask, torch.randn(2, 5, 16))
    with pytest.raises(RuntimeError, match="source dtype"):
        tinyops.deepstack_add(hidden, mask, visual.half())
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.deepstack_add(hidden.transpose(0, 1), mask, visual)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.deepstack_add(hidden.double(), mask, visual.double())
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.deepstack_add(hidden, mask.to("cuda:0"), visual)

    with pytest.raises(RuntimeError, match="too few rows"):
        tinyops.deepstack_add(hidden, torch.ones(2, 5, dtype=torch.bool), torch.randn(3, 16))


def test_deepstack_add_torch_ops_namespace():
    torch.manual_seed(2)
    hidden = torch.randn(2, 4, 8)
    mask = torch.tensor([[True, False, True, False], [False, True, False, False]])
    visual = torch.randn(3, 8)
    torch.testing.assert_close(
        torch.ops.tinyops.deepstack_add(hidden, mask, visual),
        tinyops.deepstack_add(hidden, mask, visual),
        rtol=0,
        atol=0,
    )


requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_deepstack_add_cuda_graph(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    hidden = torch.randn(2, 8, 64, device=device).to(dtype)
    mask = torch.zeros(2, 8, dtype=torch.bool, device=device)
    mask[0, 2] = True
    mask[1, 5] = True
    visual = torch.randn(2, 64, device=device).to(dtype)
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.deepstack_add(hidden, mask, visual)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = tinyops.deepstack_add(hidden, mask, visual)
    new_visual = torch.randn(2, 64, device=device).to(dtype)
    visual.copy_(new_visual)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, _ref(hidden, mask, visual), **TOL[dtype])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_deepstack_add_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(4)
    hidden = torch.randn(2, 8, 64, device=device).to(dtype)
    mask = torch.zeros(2, 8, dtype=torch.bool, device=device)
    mask[0, 1] = True
    mask[1, 6] = True
    visual = torch.randn(2, 64, device=device).to(dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        y = tinyops.deepstack_add(hidden, mask, visual)
    stream.synchronize()
    torch.testing.assert_close(y, _ref(hidden, mask, visual), **TOL[dtype])
