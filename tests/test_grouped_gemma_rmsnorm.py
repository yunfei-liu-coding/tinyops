"""Tests for tinyops.grouped_gemma_rmsnorm against PyTorch's reference implementation."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: dict(rtol=1e-5, atol=1e-5),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=1e-2),
}
# (leading shape, hidden, group_size)
SHAPES = [
    ((1,), 4, 4),  # 1-D input, single group
    ((3,), 16, 8),  # 1-D input, 2 groups
    ((4,), 64, 64),  # group_size == hidden
    ((5,), 127, 127),  # odd group size (scalar path)
    ((2, 3), 1024, 256),  # 3-D input, 4 groups
    ((7,), 2560, 2560),  # Qwen4 hidden, single group
    ((32,), 10240, 2560),  # Qwen4 mHC: hc * hidden, 4 groups of hidden
    ((2, 5), 10240, 2560),  # 3-D mHC-shaped input
    ((4,), 33, 11),  # group size not a multiple of the vector width
    ((256,), 512, 512),  # many chunks, vectorized
]
EPS = 1e-6
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _make_inputs(leading, hidden, dtype, device):
    x = (torch.randn(*leading, hidden, dtype=torch.float32, device=device) * 2.0).to(dtype)
    weight = (torch.randn(hidden, dtype=torch.float32, device=device) * 0.1).to(dtype)
    return x, weight


def _reference(x, weight, group_size, eps=EPS):
    x_f = x.float()
    num_groups = x_f.shape[-1] // group_size
    xg = x_f.reshape(*x_f.shape[:-1], num_groups, group_size)
    var = xg.pow(2).mean(dim=-1, keepdim=True)
    xn = (xg * torch.rsqrt(var + eps)).flatten(-2)
    return (xn * (1.0 + weight.float())).to(x.dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("leading,hidden,group_size", SHAPES, ids=str)
def test_grouped_gemma_rmsnorm(device, dtype, leading, hidden, group_size):
    torch.manual_seed(0)
    x, weight = _make_inputs(leading, hidden, dtype, device)
    x_before = x.clone()
    w_before = weight.clone()

    y = tinyops.grouped_gemma_rmsnorm(x, weight, group_size, EPS)

    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, _reference(x, weight, group_size), **TOLERANCES[dtype])
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)
    torch.testing.assert_close(weight, w_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("eps", [1e-6, 1e-5, 1e-3], ids=str)
def test_grouped_gemma_rmsnorm_eps_values(device, eps):
    torch.manual_seed(1)
    x, weight = _make_inputs((4,), 10240, torch.float32, device)
    y = tinyops.grouped_gemma_rmsnorm(x, weight, 2560, eps)
    torch.testing.assert_close(
        y, _reference(x, weight, 2560, eps), **TOLERANCES[torch.float32]
    )


@pytest.mark.parametrize("device", DEVICES)
def test_grouped_gemma_rmsnorm_default_eps(device):
    torch.manual_seed(2)
    x, weight = _make_inputs((4,), 128, torch.float32, device)
    torch.testing.assert_close(
        tinyops.grouped_gemma_rmsnorm(x, weight, 32),
        _reference(x, weight, 32, 1e-6),
        **TOLERANCES[torch.float32],
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_grouped_gemma_rmsnorm_single_group_matches_gemma_rmsnorm(device, dtype):
    torch.manual_seed(3)
    x, weight = _make_inputs((6,), 512, dtype, device)
    y = tinyops.grouped_gemma_rmsnorm(x, weight, 512, EPS)
    ref = tinyops.gemma_rmsnorm(x, weight, EPS)
    torch.testing.assert_close(y, ref, **TOLERANCES[dtype])


@pytest.mark.parametrize("device", DEVICES)
def test_grouped_gemma_rmsnorm_zero_rows(device):
    x = torch.empty((0, 10240), dtype=torch.float32, device=device)
    weight = torch.zeros(10240, dtype=torch.float32, device=device)
    y = tinyops.grouped_gemma_rmsnorm(x, weight, 2560, EPS)
    assert y.shape == (0, 10240)
    assert y.dtype == x.dtype
    assert y.device == x.device


@pytest.mark.parametrize("device", DEVICES)
def test_grouped_gemma_rmsnorm_rejects_non_contiguous(device):
    x = torch.randn(8, 16, dtype=torch.float32, device=device).t()
    weight = torch.zeros(8, dtype=torch.float32, device=device)
    assert not x.is_contiguous()
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.grouped_gemma_rmsnorm(x, weight, 4, EPS)

    x2 = torch.randn(4, 8, dtype=torch.float32, device=device)
    weight2 = torch.randn(16, dtype=torch.float32, device=device)[::2]
    assert not weight2.is_contiguous()
    with pytest.raises(RuntimeError, match="weight must be contiguous"):
        tinyops.grouped_gemma_rmsnorm(x2, weight2, 4, EPS)


def test_grouped_gemma_rmsnorm_rejects_bad_shapes_and_group_size():
    x = torch.randn(4, 24, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="weight must be 1-D"):
        tinyops.grouped_gemma_rmsnorm(x, torch.zeros(2, 12), 6, EPS)
    with pytest.raises(RuntimeError, match="does not match hidden size"):
        tinyops.grouped_gemma_rmsnorm(x, torch.zeros(23), 6, EPS)
    with pytest.raises(RuntimeError, match="group_size must be > 0"):
        tinyops.grouped_gemma_rmsnorm(x, torch.zeros(24), 0, EPS)
    with pytest.raises(RuntimeError, match="group_size must be > 0"):
        tinyops.grouped_gemma_rmsnorm(x, torch.zeros(24), -4, EPS)
    with pytest.raises(RuntimeError, match="must be divisible by group_size"):
        tinyops.grouped_gemma_rmsnorm(x, torch.zeros(24), 5, EPS)


def test_grouped_gemma_rmsnorm_rejects_dtype_and_device_mismatch():
    x = torch.randn(4, 8, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.grouped_gemma_rmsnorm(x, torch.zeros(8, dtype=torch.float16), 4, EPS)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.grouped_gemma_rmsnorm(x, torch.zeros(8, device="cuda:0"), 4, EPS)


def test_grouped_gemma_rmsnorm_rejects_bad_inputs():
    with pytest.raises(RuntimeError, match="at least 1 dimension"):
        tinyops.grouped_gemma_rmsnorm(torch.tensor(1.0), torch.zeros(1), 1, EPS)
    with pytest.raises(RuntimeError, match="normalized dimension must be > 0"):
        tinyops.grouped_gemma_rmsnorm(torch.empty(2, 0), torch.empty(0), 1, EPS)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.grouped_gemma_rmsnorm(
            torch.arange(8, dtype=torch.int32).reshape(2, 4), torch.zeros(4), 2, EPS
        )
    with pytest.raises(RuntimeError, match="eps must be non-negative"):
        tinyops.grouped_gemma_rmsnorm(torch.randn(2, 4), torch.zeros(4), 2, -1.0)


def test_torch_ops_namespace():
    x = torch.randn(4, 16, dtype=torch.float32)
    w = torch.randn(16, dtype=torch.float32)
    torch.testing.assert_close(
        torch.ops.tinyops.grouped_gemma_rmsnorm(x, w, 4, EPS),
        _reference(x, w, 4),
        **TOLERANCES[torch.float32],
    )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "leading,hidden,group_size",
    [((64,), 10240, 2560), ((5,), 127, 127)],
    ids=str,
)
def test_grouped_gemma_rmsnorm_cuda_graph_capture_replay(dtype, leading, hidden, group_size):
    device = torch.device("cuda:0")
    torch.manual_seed(4)
    static_x, static_w = _make_inputs(leading, hidden, dtype, device)

    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.grouped_gemma_rmsnorm(static_x, static_w, group_size, EPS)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.grouped_gemma_rmsnorm(static_x, static_w, group_size, EPS)

    for seed in (1, 2):
        torch.manual_seed(seed)
        new_x, new_w = _make_inputs(leading, hidden, dtype, device)
        static_x.copy_(new_x)
        static_w.copy_(new_w)
        graph.replay()
        torch.testing.assert_close(
            static_y, _reference(static_x, static_w, group_size), **TOLERANCES[dtype]
        )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_grouped_gemma_rmsnorm_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(5)
    x, weight = _make_inputs((512,), 10240, dtype, device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.grouped_gemma_rmsnorm(x, weight, 2560, EPS)
    stream.synchronize()

    torch.testing.assert_close(y, _reference(x, weight, 2560), **TOLERANCES[dtype])
