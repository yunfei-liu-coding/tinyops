"""Tests for tinyops.grouped_gemm_w8a8 (MoE quantized W8A8 grouped expert GEMM)."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
OUT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
BIAS_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: dict(rtol=1e-5, atol=1e-4),
    torch.float16: dict(rtol=2e-3, atol=2e-2),
    torch.bfloat16: dict(rtol=2e-2, atol=5e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _ref_grouped_gemm_w8a8(
    xq, xs, wq, ws, expert_ids, block_m, bias=None, num_rows=None, out_dtype=torch.float32
):
    M, K = xq.shape
    E, N, _ = wq.shape
    y = torch.zeros((M, N), dtype=torch.float32, device=xq.device)
    limit = M if num_rows is None else min(M, int(num_rows))
    for b in range((M + block_m - 1) // block_m):
        e = int(expert_ids[b])
        r0 = b * block_m
        r1 = min(M, r0 + block_m, limit)
        if e < 0 or e >= E or r0 >= r1:
            continue
        acc = xq[r0:r1].cpu().to(torch.int64) @ wq[e].cpu().to(torch.int64).t()
        acc = acc.to(torch.float32).to(xq.device)
        out = acc * (xs[r0:r1].float().unsqueeze(1) * ws[e].float().unsqueeze(0))
        if bias is not None:
            out = out + bias[e].float().unsqueeze(0)
        y[r0:r1] = out
    return y.to(out_dtype)


def _make_inputs(M, N, K, E, device, seed=0):
    torch.manual_seed(seed)
    xq = torch.randint(-127, 128, (M, K), dtype=torch.int8, device=device)
    xs = torch.rand(M, dtype=torch.float32, device=device) * 0.02 + 0.001
    wq = torch.randint(-127, 128, (E, N, K), dtype=torch.int8, device=device)
    ws = torch.rand(E, N, dtype=torch.float32, device=device) * 0.02 + 0.001
    return xq, xs, wq, ws


# (M, N, K, E, block_m, expert_ids)
CASES = [
    (48, 64, 64, 4, 16, [2, 0, 2]),  # Tensor Core BM=16
    (64, 64, 32, 2, 32, [1, 0]),  # Tensor Core BM=32
    (128, 40, 128, 4, 64, [3, 1]),  # Tensor Core BM=64, N not a multiple of 64
    (48, 65, 64, 3, 16, [0, 2, 1]),  # odd N on the Tensor Core path
    (33, 17, 32, 2, 16, [1, 0, 1]),  # partial last block, odd N
    (48, 64, 32, 3, 8, [2, 0, 1, 2, 0, 1]),  # block_m=8 -> naive fallback
    (20, 24, 33, 2, 5, [1, 0, 1, 0]),  # block_m=5, odd K -> naive fallback
    (16, 8, 8, 1, 16, [0]),  # K % 32 != 0 -> naive fallback
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
@pytest.mark.parametrize("M,N,K,E,block_m,ids", CASES, ids=str)
def test_grouped_gemm_w8a8_matches_reference(device, out_dtype, M, N, K, E, block_m, ids):
    xq, xs, wq, ws = _make_inputs(M, N, K, E, device, seed=0)
    expert_ids = torch.tensor(ids, dtype=torch.int32, device=device)
    xq_before = xq.clone()
    wq_before = wq.clone()

    y = tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, expert_ids, block_m, out_dtype=out_dtype)

    ref = _ref_grouped_gemm_w8a8(xq, xs, wq, ws, expert_ids, block_m, out_dtype=out_dtype)
    assert y.shape == (M, N) and y.dtype == out_dtype and y.device == xq.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, ref, **TOLERANCES[out_dtype])
    torch.testing.assert_close(xq, xq_before, rtol=0, atol=0)
    torch.testing.assert_close(wq, wq_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
@pytest.mark.parametrize("bias_dtype", [None, *BIAS_DTYPES], ids=str)
def test_grouped_gemm_w8a8_bias_dtypes(device, out_dtype, bias_dtype):
    M, N, K, E, block_m = 48, 40, 64, 3, 16
    xq, xs, wq, ws = _make_inputs(M, N, K, E, device, seed=1)
    bias = None
    if bias_dtype is not None:
        torch.manual_seed(2)
        bias = (torch.randn(E, N, dtype=torch.float32, device=device) * 0.5).to(bias_dtype)
    expert_ids = torch.tensor([0, 2, 1], dtype=torch.int32, device=device)

    y = tinyops.grouped_gemm_w8a8(
        xq, xs, wq, ws, expert_ids, block_m, bias=bias, out_dtype=out_dtype
    )

    ref = _ref_grouped_gemm_w8a8(
        xq, xs, wq, ws, expert_ids, block_m, bias=bias, out_dtype=out_dtype
    )
    torch.testing.assert_close(y, ref, **TOLERANCES[out_dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("block_m", [5, 16, 64], ids=str)
def test_grouped_gemm_w8a8_num_rows_skips_padding(device, block_m):
    M, N, K, E = 4 * block_m, 24, 64, 3
    xq, xs, wq, ws = _make_inputs(M, N, K, E, device, seed=3)
    bias = torch.randn(E, N, dtype=torch.float32, device=device) * 0.5
    expert_ids = torch.tensor([0, 1, 2, 0], dtype=torch.int32, device=device)
    limit = 2 * block_m - 3  # the second active block is partially valid
    num_rows = torch.tensor([limit], dtype=torch.int32, device=device)

    y = tinyops.grouped_gemm_w8a8(
        xq, xs, wq, ws, expert_ids, block_m, bias=bias, num_rows=num_rows
    )

    ref = _ref_grouped_gemm_w8a8(
        xq, xs, wq, ws, expert_ids, block_m, bias=bias, num_rows=limit
    )
    assert torch.all(y[limit:] == 0)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_grouped_gemm_w8a8_num_rows_int64_and_over_bound(device):
    xq, xs, wq, ws = _make_inputs(32, 16, 32, 2, device, seed=4)
    expert_ids = torch.tensor([0, 1], dtype=torch.int32, device=device)
    num_rows = torch.tensor([7], dtype=torch.int64, device=device)
    y = tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, expert_ids, 16, num_rows=num_rows)
    ref = _ref_grouped_gemm_w8a8(xq, xs, wq, ws, expert_ids, 16, num_rows=7)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])

    # A bound larger than M is clamped to M.
    y2 = tinyops.grouped_gemm_w8a8(
        xq, xs, wq, ws, expert_ids, 16,
        num_rows=torch.tensor([999], dtype=torch.int32, device=device),
    )
    torch.testing.assert_close(
        y2, _ref_grouped_gemm_w8a8(xq, xs, wq, ws, expert_ids, 16), **TOLERANCES[torch.float32]
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("block_m", [5, 16], ids=str)
def test_grouped_gemm_w8a8_skips_invalid_expert_blocks(device, block_m):
    M, N, K, E = 3 * block_m, 16, 64, 2
    xq, xs, wq, ws = _make_inputs(M, N, K, E, device, seed=5)
    bias = torch.randn(E, N, dtype=torch.float32, device=device) * 0.5
    # -1 (unused block) and 5 (>= E) must be zero-filled without bias.
    expert_ids = torch.tensor([0, -1, 5], dtype=torch.int32, device=device)

    y = tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, expert_ids, block_m, bias=bias)

    ref = _ref_grouped_gemm_w8a8(xq, xs, wq, ws, expert_ids, block_m, bias=bias)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])
    assert torch.all(y[block_m:] == 0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("use_bias", [False, True], ids=str)
def test_grouped_gemm_w8a8_zero_k(device, use_bias):
    M, N, K, E, block_m = 32, 12, 0, 2, 16
    xq = torch.empty(M, K, dtype=torch.int8, device=device)
    xs = torch.ones(M, dtype=torch.float32, device=device)
    wq = torch.empty(E, N, K, dtype=torch.int8, device=device)
    ws = torch.ones(E, N, dtype=torch.float32, device=device)
    bias = torch.randn(E, N, dtype=torch.float32, device=device) if use_bias else None
    expert_ids = torch.tensor([1, 0], dtype=torch.int32, device=device)

    y = tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, expert_ids, block_m, bias=bias)

    ref = _ref_grouped_gemm_w8a8(xq, xs, wq, ws, expert_ids, block_m, bias=bias)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_grouped_gemm_w8a8_int64_ids_and_empty(device):
    xq, xs, wq, ws = _make_inputs(32, 16, 32, 2, device, seed=6)
    expert_ids = torch.tensor([1, 0], dtype=torch.int64, device=device)
    y = tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, expert_ids, 16)
    torch.testing.assert_close(
        y, _ref_grouped_gemm_w8a8(xq, xs, wq, ws, expert_ids, 16), **TOLERANCES[torch.float32]
    )

    # M == 0.
    empty = tinyops.grouped_gemm_w8a8(
        torch.empty(0, 32, dtype=torch.int8, device=device),
        torch.empty(0, dtype=torch.float32, device=device),
        wq,
        ws,
        torch.empty(0, dtype=torch.int32, device=device),
        16,
    )
    assert empty.shape == (0, 16) and empty.dtype == torch.float32

    # N == 0.
    xq2, xs2, _, _ = _make_inputs(32, 16, 32, 2, device, seed=7)
    wq2 = torch.empty(2, 0, 32, dtype=torch.int8, device=device)
    ws2 = torch.empty(2, 0, dtype=torch.float32, device=device)
    empty_n = tinyops.grouped_gemm_w8a8(xq2, xs2, wq2, ws2, expert_ids, 16)
    assert empty_n.shape == (32, 0)


def test_grouped_gemm_w8a8_validation():
    xq, xs, wq, ws = _make_inputs(32, 16, 32, 2, "cpu", seed=8)
    ids = torch.tensor([0, 1], dtype=torch.int32)
    bias = torch.zeros(2, 16)
    with pytest.raises(RuntimeError, match="x_q must be int8"):
        tinyops.grouped_gemm_w8a8(xq.float(), xs, wq, ws, ids, 16)
    with pytest.raises(RuntimeError, match="x_q must be 2-D"):
        tinyops.grouped_gemm_w8a8(xq.reshape(32, 32, 1), xs, wq, ws, ids, 16)
    with pytest.raises(RuntimeError, match="x_q must be contiguous"):
        tinyops.grouped_gemm_w8a8(xq.t().contiguous().t(), xs, wq, ws, ids, 16)
    with pytest.raises(RuntimeError, match="w_q must be int8"):
        tinyops.grouped_gemm_w8a8(xq, xs, wq.float(), ws, ids, 16)
    with pytest.raises(RuntimeError, match="w_q must be 3-D"):
        tinyops.grouped_gemm_w8a8(xq, xs, wq[0], ws, ids, 16)
    with pytest.raises(RuntimeError, match="does not match x_q K"):
        tinyops.grouped_gemm_w8a8(xq, xs, torch.zeros(2, 16, 31, dtype=torch.int8), ws, ids, 16)
    with pytest.raises(RuntimeError, match="x_scale must have shape"):
        tinyops.grouped_gemm_w8a8(xq, torch.ones(31), wq, ws, ids, 16)
    with pytest.raises(RuntimeError, match="w_scale must have shape"):
        tinyops.grouped_gemm_w8a8(xq, xs, wq, torch.ones(2, 15), ids, 16)
    with pytest.raises(RuntimeError, match="must be float32"):
        tinyops.grouped_gemm_w8a8(xq, xs.half(), wq, ws, ids, 16)
    with pytest.raises(RuntimeError, match="must be float32"):
        tinyops.grouped_gemm_w8a8(xq, xs, wq, ws.half(), ids, 16)
    with pytest.raises(RuntimeError, match="block_m must be >= 1"):
        tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, ids, 0)
    with pytest.raises(RuntimeError, match="expert_ids length"):
        tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, ids[:1], 16)
    with pytest.raises(RuntimeError, match="expert_ids must be 1-D"):
        tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, ids.reshape(2, 1), 16)
    with pytest.raises(RuntimeError, match="int32 or int64"):
        tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, ids.float(), 16)
    with pytest.raises(RuntimeError, match="bias shape"):
        tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, ids, 16, bias=torch.zeros(2, 15))
    with pytest.raises(RuntimeError, match="bias must be 2-D"):
        tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, ids, 16, bias=torch.zeros(32))
    with pytest.raises(RuntimeError, match="unsupported bias dtype"):
        tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, ids, 16, bias=torch.zeros(2, 16, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="num_rows must be int32 or int64"):
        tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, ids, 16, num_rows=torch.tensor([3.0]))
    with pytest.raises(RuntimeError, match="num_rows must hold exactly one value"):
        tinyops.grouped_gemm_w8a8(
            xq, xs, wq, ws, ids, 16, num_rows=torch.tensor([3, 4], dtype=torch.int32)
        )
    with pytest.raises(RuntimeError, match="unsupported out_dtype"):
        tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, ids, 16, out_dtype=torch.int32)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, ids, 16, bias=bias.cuda())


def test_grouped_gemm_w8a8_torch_ops_namespace():
    xq, xs, wq, ws = _make_inputs(32, 16, 32, 2, "cpu", seed=9)
    ids = torch.tensor([0, 1], dtype=torch.int32)
    y = torch.ops.tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, ids, 16, None, None, None)
    ref = _ref_grouped_gemm_w8a8(xq, xs, wq, ws, ids, 16)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])


@requires_cuda
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
def test_grouped_gemm_w8a8_cuda_graph_capture_replay(out_dtype):
    device = torch.device("cuda:0")
    M, N, K, E, block_m = 64, 64, 64, 2, 16
    torch.manual_seed(10)
    static_xq = torch.randint(-127, 128, (M, K), dtype=torch.int8, device=device)
    static_xs = torch.rand(M, dtype=torch.float32, device=device) * 0.02 + 0.001
    static_wq = torch.randint(-127, 128, (E, N, K), dtype=torch.int8, device=device)
    static_ws = torch.rand(E, N, dtype=torch.float32, device=device) * 0.02 + 0.001
    static_bias = torch.randn(E, N, dtype=torch.float32, device=device) * 0.1
    static_ids = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=device)
    static_num_rows = torch.tensor([M - 8], dtype=torch.int32, device=device)

    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.grouped_gemm_w8a8(
                static_xq, static_xs, static_wq, static_ws, static_ids, block_m,
                bias=static_bias, num_rows=static_num_rows, out_dtype=out_dtype,
            )
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.grouped_gemm_w8a8(
            static_xq, static_xs, static_wq, static_ws, static_ids, block_m,
            bias=static_bias, num_rows=static_num_rows, out_dtype=out_dtype,
        )

    for seed in (11, 12):
        torch.manual_seed(seed)
        static_xq.copy_(torch.randint(-127, 128, (M, K), dtype=torch.int8, device=device))
        static_xs.copy_(torch.rand(M, dtype=torch.float32, device=device) * 0.02 + 0.001)
        static_wq.copy_(torch.randint(-127, 128, (E, N, K), dtype=torch.int8, device=device))
        static_ws.copy_(torch.rand(E, N, dtype=torch.float32, device=device) * 0.02 + 0.001)
        static_bias.copy_(torch.randn(E, N, dtype=torch.float32, device=device) * 0.1)
        graph.replay()
        ref = _ref_grouped_gemm_w8a8(
            static_xq, static_xs, static_wq, static_ws, static_ids, block_m,
            bias=static_bias, num_rows=M - 8, out_dtype=out_dtype,
        )
        torch.testing.assert_close(static_y, ref, **TOLERANCES[out_dtype])


@requires_cuda
def test_grouped_gemm_w8a8_non_default_stream():
    device = torch.device("cuda:0")
    xq, xs, wq, ws = _make_inputs(128, 64, 64, 4, device, seed=13)
    ids = torch.tensor([3, 1, 0, 2], dtype=torch.int32, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.grouped_gemm_w8a8(xq, xs, wq, ws, ids, 32, out_dtype=torch.float16)
    stream.synchronize()

    ref = _ref_grouped_gemm_w8a8(xq, xs, wq, ws, ids, 32, out_dtype=torch.float16)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float16])
