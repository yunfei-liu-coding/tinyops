"""Tests for tinyops.causal_conv against a PyTorch conv1d + split reference."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
ACTIVATIONS = ["silu", "gelu", "gelu_tanh"]
TOLERANCES = {
    torch.float32: dict(rtol=1e-5, atol=1e-5),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}
# (x_shape, split_sizes, kernel)
CONFIGS = [
    ((2, 5, 8), (2, 2, 4), 4),
    ((1, 1, 12), (4, 4, 4), 4),
    ((3, 17, 24), (8, 8, 8), 4),
    ((2, 33, 10), (3, 3, 4), 3),
    ((2, 64, 128), (32, 32, 64), 4),
]
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _make_inputs(x_shape, split_sizes, kernel, dtype, device):
    channels = x_shape[-1]
    x = (torch.randn(x_shape, dtype=torch.float32, device=device) * 2.0).to(dtype)
    weight = (torch.randn(channels, 1, kernel, dtype=torch.float32, device=device) * 0.5).to(dtype)
    return x, weight


def _reference(x, weight, split_sizes, activation="silu"):
    channels = x.shape[-1]
    kernel = weight.shape[-1]
    seq = x.shape[1]
    y = F.conv1d(
        x.float().transpose(1, 2),
        weight.float(),
        bias=None,
        stride=1,
        padding=kernel - 1,
        groups=channels,
    )[:, :, :seq].transpose(1, 2)
    if activation == "silu":
        y = F.silu(y)
    elif activation == "gelu":
        y = F.gelu(y)
    else:
        y = F.gelu(y, approximate="tanh")
    y = y.to(x.dtype)
    return tuple(torch.split(y, tuple(split_sizes), dim=-1))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("x_shape,split_sizes,kernel", CONFIGS, ids=str)
def test_causal_conv(device, dtype, activation, x_shape, split_sizes, kernel):
    torch.manual_seed(0)
    x, weight = _make_inputs(x_shape, split_sizes, kernel, dtype, device)
    x_before, w_before = x.clone(), weight.clone()

    outs = tinyops.causal_conv(x, weight, split_sizes, activation)

    assert isinstance(outs, tuple) and len(outs) == 3
    refs = _reference(x, weight, split_sizes, activation)
    for out, ref, width in zip(outs, refs, split_sizes):
        assert out.shape == (*x_shape[:2], width)
        assert out.dtype == x.dtype
        assert out.device == x.device
        assert out.is_contiguous()
        torch.testing.assert_close(out, ref, **TOLERANCES[dtype])
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)
    torch.testing.assert_close(weight, w_before, rtol=0, atol=0)


def test_causal_conv_default_activation_is_silu():
    torch.manual_seed(1)
    x, weight = _make_inputs((2, 6, 8), (2, 2, 4), 4, torch.float32, "cpu")
    outs = tinyops.causal_conv(x, weight, (2, 2, 4))
    refs = _reference(x, weight, (2, 2, 4), "silu")
    for out, ref in zip(outs, refs):
        torch.testing.assert_close(out, ref, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("kernel", [1, 2, 3, 4, 7], ids=str)
def test_causal_conv_kernel_sizes(device, dtype, kernel):
    torch.manual_seed(2)
    x, weight = _make_inputs((2, 9, 16), (6, 6, 4), kernel, dtype, device)

    outs = tinyops.causal_conv(x, weight, (6, 6, 4), "silu")

    refs = _reference(x, weight, (6, 6, 4), "silu")
    for out, ref in zip(outs, refs):
        torch.testing.assert_close(out, ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_causal_conv_is_causal(device, dtype):
    torch.manual_seed(3)
    x, weight = _make_inputs((1, 8, 16), (6, 6, 4), 4, dtype, device)
    base = tinyops.causal_conv(x, weight, (6, 6, 4), "silu")

    future_x = x.clone()
    future_x[:, 5:] = (torch.randn_like(future_x[:, 5:]) * 3.0)
    perturbed = tinyops.causal_conv(future_x, weight, (6, 6, 4), "silu")

    for out_base, out_pert in zip(base, perturbed):
        torch.testing.assert_close(out_pert[:, :5], out_base[:, :5], rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("x_shape", [(0, 5, 8), (2, 0, 8)], ids=str)
def test_causal_conv_empty(device, x_shape):
    x = torch.empty(x_shape, dtype=torch.float32, device=device)
    weight = torch.ones(x_shape[-1], 1, 4, dtype=torch.float32, device=device)

    outs = tinyops.causal_conv(x, weight, (2, 2, x_shape[-1] - 4), "silu")

    assert [o.shape for o in outs] == [
        (*x_shape[:2], 2),
        (*x_shape[:2], 2),
        (*x_shape[:2], x_shape[-1] - 4),
    ]
    assert all(o.dtype == x.dtype and o.device == x.device for o in outs)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("split_sizes", [(0, 8, 8), (8, 8, 0)], ids=str)
def test_causal_conv_zero_split(device, split_sizes):
    torch.manual_seed(4)
    x, weight = _make_inputs((2, 3, 16), split_sizes, 4, torch.float32, device)

    outs = tinyops.causal_conv(x, weight, split_sizes, "silu")

    refs = _reference(x, weight, split_sizes, "silu")
    for out, ref in zip(outs, refs):
        assert out.shape == ref.shape
        torch.testing.assert_close(out, ref, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_causal_conv_rejects_non_contiguous(device):
    x = torch.randn(2, 5, 8, dtype=torch.float32, device=device).transpose(1, 2)
    weight = torch.ones(8, 1, 4, dtype=torch.float32, device=device)
    assert not x.is_contiguous()
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.causal_conv(x, weight, (2, 2, 4), "silu")

    x_c = torch.randn(2, 5, 8, dtype=torch.float32, device=device)
    weight_nc = torch.randn(8, 1, 8, dtype=torch.float32, device=device)[:, :, ::2]
    assert not weight_nc.is_contiguous()
    with pytest.raises(RuntimeError, match="weight must be contiguous"):
        tinyops.causal_conv(x_c, weight_nc, (2, 2, 4), "silu")


def test_causal_conv_rejects_bad_inputs():
    x = torch.randn(2, 5, 8, dtype=torch.float32)
    weight = torch.ones(8, 1, 4, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="x must be 3-D"):
        tinyops.causal_conv(torch.randn(5, 8), weight, (2, 2, 4), "silu")
    with pytest.raises(RuntimeError, match="weight must be 3-D"):
        tinyops.causal_conv(x, torch.ones(8, 4), (2, 2, 4), "silu")
    with pytest.raises(RuntimeError, match="weight channels"):
        tinyops.causal_conv(x, torch.ones(6, 1, 4), (2, 2, 4), "silu")
    with pytest.raises(RuntimeError, match="groups dimension must be 1"):
        tinyops.causal_conv(x, torch.ones(8, 2, 4), (2, 2, 4), "silu")
    with pytest.raises(RuntimeError, match="kernel size must be > 0"):
        tinyops.causal_conv(x, torch.empty(8, 1, 0), (2, 2, 4), "silu")
    with pytest.raises(RuntimeError, match="split_sizes must have 3 entries"):
        tinyops.causal_conv(x, weight, (4, 4), "silu")
    with pytest.raises(RuntimeError, match="non-negative"):
        tinyops.causal_conv(x, weight, (-1, 4, 5), "silu")
    with pytest.raises(RuntimeError, match="split_sizes must sum to channels"):
        tinyops.causal_conv(x, weight, (2, 2, 2), "silu")
    with pytest.raises(RuntimeError, match="unsupported activation"):
        tinyops.causal_conv(x, weight, (2, 2, 4), "relu")
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.causal_conv(x.int(), weight.int(), (2, 2, 4), "silu")
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.causal_conv(x, weight.half(), (2, 2, 4), "silu")
    with pytest.raises(RuntimeError, match="channels must be > 0"):
        tinyops.causal_conv(
            torch.empty(2, 5, 0), torch.empty(0, 1, 4), (0, 0, 0), "silu"
        )
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.causal_conv(x, weight.to("cuda:0"), (2, 2, 4), "silu")


def test_torch_ops_namespace():
    torch.manual_seed(5)
    x, weight = _make_inputs((2, 5, 8), (2, 2, 4), 4, torch.float32, "cpu")
    outs = torch.ops.tinyops.causal_conv(x, weight, [2, 2, 4], "silu")
    refs = _reference(x, weight, (2, 2, 4), "silu")
    for out, ref in zip(outs, refs):
        torch.testing.assert_close(out, ref, **TOLERANCES[torch.float32])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "x_shape,split_sizes,kernel",
    [
        ((2, 16, 32), (8, 8, 16), 4),
        ((1, 64, 64), (16, 16, 32), 4),
    ],
    ids=str,
)
def test_causal_conv_cuda_graph_capture_replay(dtype, x_shape, split_sizes, kernel):
    device = torch.device("cuda:0")
    torch.manual_seed(6)
    static_x, static_w = _make_inputs(x_shape, split_sizes, kernel, dtype, device)

    # Warm up on a side stream so capture does not include lazy initialization.
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.causal_conv(static_x, static_w, split_sizes, "silu")
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_outs = tinyops.causal_conv(static_x, static_w, split_sizes, "silu")

    for seed in (1, 2):
        torch.manual_seed(seed)
        new_x, new_w = _make_inputs(x_shape, split_sizes, kernel, dtype, device)
        static_x.copy_(new_x)
        static_w.copy_(new_w)
        graph.replay()
        refs = _reference(static_x, static_w, split_sizes, "silu")
        for out, ref in zip(static_outs, refs):
            torch.testing.assert_close(out, ref, **TOLERANCES[dtype])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_causal_conv_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(7)
    x, weight = _make_inputs((2, 128, 128), (32, 32, 64), 4, dtype, device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        outs = tinyops.causal_conv(x, weight, (32, 32, 64), "silu")
    stream.synchronize()

    refs = _reference(x, weight, (32, 32, 64), "silu")
    for out, ref in zip(outs, refs):
        torch.testing.assert_close(out, ref, **TOLERANCES[dtype])
