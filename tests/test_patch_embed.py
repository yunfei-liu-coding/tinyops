"""Tests for tinyops.patch_embed."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOL = {
    torch.float32: dict(rtol=2e-4, atol=2e-4),
    torch.float16: dict(rtol=4e-3, atol=4e-3),
    torch.bfloat16: dict(rtol=3e-2, atol=2e-2),
}


def _ref_flat(x, weight, bias):
    n = x.shape[0]
    out = weight.shape[0]
    k = weight.numel() // out
    xf = x.reshape(n, k).float()
    wf = weight.reshape(out, k).float()
    y = xf @ wf.t()
    if bias is not None:
        y = y + bias.float()
    return y.to(x.dtype)


def _ref_image(x, weight, bias):
    b, c, h, w = x.shape
    out, _, kh, kw = weight.shape
    patches = (
        x.unfold(2, kh, kh)
        .unfold(3, kw, kw)
        .permute(0, 2, 3, 1, 4, 5)
        .reshape(b, (h // kh) * (w // kw), c * kh * kw)
    )
    y = patches.float() @ weight.reshape(out, -1).float().t()
    if bias is not None:
        y = y + bias.float()
    return y.to(x.dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("n,k,out", [(1, 16, 24), (7, 16, 24), (5, 7, 5), (0, 16, 24)])
def test_patch_embed_flattened_2d(device, dtype, n, k, out):
    torch.manual_seed(0)
    x = (torch.randn(n, k, dtype=torch.float32, device=device) * 2.0).to(dtype)
    w = (torch.randn(out, k, dtype=torch.float32, device=device) * 0.5).to(dtype)
    b = torch.randn(out, dtype=torch.float32, device=device).to(dtype)

    y = tinyops.patch_embed(x, w, b)
    assert y.shape == (n, out)
    assert y.dtype == dtype and y.device == x.device and y.is_contiguous()
    torch.testing.assert_close(y, _ref_flat(x, w, b), **TOL[dtype])

    y_nobias = tinyops.patch_embed(x, w)
    torch.testing.assert_close(y_nobias, _ref_flat(x, w, None), **TOL[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("channels,t,h,w", [(3, 2, 4, 4), (1, 1, 2, 2), (4, 2, 3, 5)])
def test_patch_embed_flattened_5d(device, dtype, channels, t, h, w):
    torch.manual_seed(1)
    n, out = 6, 16
    x = (torch.randn(n, channels, t, h, w, dtype=torch.float32, device=device) * 2.0).to(dtype)
    wgt = (torch.randn(out, channels, t, h, w, dtype=torch.float32, device=device) * 0.5).to(dtype)
    b = torch.randn(out, dtype=torch.float32, device=device).to(dtype)

    y = tinyops.patch_embed(x, wgt, b)
    assert y.shape == (n, out)
    assert y.dtype == dtype and y.device == x.device
    torch.testing.assert_close(y, _ref_flat(x, wgt, b), **TOL[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "b,c,h,w,kh,kw,out",
    [
        (1, 3, 28, 28, 14, 14, 32),
        (2, 3, 8, 12, 4, 4, 16),
        (1, 2, 6, 6, 2, 3, 8),
        (0, 3, 8, 8, 4, 4, 16),
    ],
)
def test_patch_embed_image(device, dtype, b, c, h, w, kh, kw, out):
    torch.manual_seed(2)
    x = (torch.randn(b, c, h, w, dtype=torch.float32, device=device) * 2.0).to(dtype)
    wgt = (torch.randn(out, c, kh, kw, dtype=torch.float32, device=device) * 0.5).to(dtype)
    bias = torch.randn(out, dtype=torch.float32, device=device).to(dtype)

    y = tinyops.patch_embed(x, wgt, bias)
    assert y.shape == (b, (h // kh) * (w // kw), out)
    assert y.dtype == dtype and y.device == x.device and y.is_contiguous()
    torch.testing.assert_close(y, _ref_image(x, wgt, bias), **TOL[dtype])


@pytest.mark.parametrize("device", DEVICES)
def test_patch_embed_zero_in_features(device):
    x = torch.empty(4, 0, dtype=torch.float32, device=device)
    w = torch.empty(3, 0, dtype=torch.float32, device=device)
    b = torch.tensor([1.0, 2.0, 3.0], device=device)
    y = tinyops.patch_embed(x, w, b)
    assert y.shape == (4, 3)
    torch.testing.assert_close(y, b.expand(4, 3))


def test_patch_embed_rejects_bad_inputs():
    x = torch.randn(2, 3, 8, 8)
    w = torch.randn(4, 3, 4, 4)
    with pytest.raises(RuntimeError, match="divisible"):
        tinyops.patch_embed(x, torch.randn(4, 3, 3, 3))
    with pytest.raises(RuntimeError, match="in_channels"):
        tinyops.patch_embed(x, torch.randn(4, 2, 4, 4))
    with pytest.raises(RuntimeError, match="4-D weight"):
        tinyops.patch_embed(x, torch.randn(4, 3 * 8 * 8))
    with pytest.raises(RuntimeError, match="does not match"):
        tinyops.patch_embed(torch.randn(2, 7), torch.randn(4, 8))
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.patch_embed(torch.randn(4, 8).t(), torch.randn(2, 4))
    with pytest.raises(RuntimeError, match="must match x dtype"):
        tinyops.patch_embed(torch.randn(2, 8), torch.randn(4, 8, dtype=torch.float16))
    with pytest.raises(RuntimeError, match="bias length"):
        tinyops.patch_embed(torch.randn(2, 8), torch.randn(4, 8), torch.randn(3))
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.patch_embed(torch.randn(2, 8, dtype=torch.float64), torch.randn(4, 8))
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.patch_embed(x, w.to("cuda:0"))


def test_patch_embed_torch_ops_namespace():
    x = torch.randn(2, 8)
    w = torch.randn(4, 8)
    torch.testing.assert_close(
        torch.ops.tinyops.patch_embed(x, w, None), tinyops.patch_embed(x, w)
    )


requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_patch_embed_cuda_graph(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    x = torch.randn(2, 3, 28, 28, device=device).to(dtype)
    w = torch.randn(32, 3, 14, 14, device=device).to(dtype)
    b = torch.randn(32, device=device).to(dtype)
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.patch_embed(x, w, b)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = tinyops.patch_embed(x, w, b)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, _ref_image(x, w, b), **TOL[dtype])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_patch_embed_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(4)
    x = torch.randn(1, 3, 28, 28, device=device).to(dtype)
    w = torch.randn(16, 3, 14, 14, device=device).to(dtype)
    b = torch.randn(16, device=device).to(dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        y = tinyops.patch_embed(x, w, b)
    stream.synchronize()
    torch.testing.assert_close(y, _ref_image(x, w, b), **TOL[dtype])
