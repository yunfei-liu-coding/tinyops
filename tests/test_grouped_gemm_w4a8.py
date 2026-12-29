"""Tests for tinyops.grouped_gemm_w4a8 (MoE quantized AWQ W4A8 grouped expert GEMM)."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
OUT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
BIAS_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: dict(rtol=1e-4, atol=1e-3),
    torch.float16: dict(rtol=2e-3, atol=2e-2),
    torch.bfloat16: dict(rtol=2e-2, atol=5e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")

AWQ_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


def _ref_w_int(qweight, w_qzeros):
    """Unpack AWQ int4 weights (E, K, N/8) -> (E, K, N) int64 q - zp."""
    E, K, J = qweight.shape
    groups = w_qzeros.shape[1]
    G = K // groups
    N = J * 8
    order = torch.tensor(AWQ_ORDER, dtype=torch.int64, device=qweight.device)
    q = ((qweight.to(torch.int64).unsqueeze(-1) >> (4 * order)) & 0xF).reshape(E, K, N)
    zp = ((w_qzeros.to(torch.int64).unsqueeze(-1) >> (4 * order)) & 0xF).reshape(
        E, groups, N
    )
    return q - zp.repeat_interleave(G, dim=1)


def _ref_grouped_gemm_w4a8(
    xq, xs, qweight, w_scales, w_qzeros, expert_ids, block_m,
    bias=None, num_rows=None, out_dtype=torch.float32,
):
    M, K = xq.shape
    E, _, J = qweight.shape
    N = J * 8
    groups = w_scales.shape[1]
    G = K // groups
    w_int = _ref_w_int(qweight, w_qzeros)
    xs_mat = xs if xs.dim() == 2 else xs.unsqueeze(1).expand(M, groups)
    y = torch.zeros((M, N), dtype=torch.float32, device=xq.device)
    limit = M if num_rows is None else min(M, int(num_rows))
    for b in range((M + block_m - 1) // block_m):
        e = int(expert_ids[b])
        r0 = b * block_m
        r1 = min(M, r0 + block_m, limit)
        if e < 0 or e >= E or r0 >= r1:
            continue
        acc = torch.zeros((r1 - r0, N), dtype=torch.float32, device=xq.device)
        for g in range(groups):
            sl = slice(g * G, (g + 1) * G)
            iacc = (
                xq[r0:r1, sl].cpu().to(torch.float64)
                @ w_int[e, sl].cpu().to(torch.float64)
            ).to(torch.float32).to(xq.device)
            acc = acc + iacc * (w_scales[e, g].float().unsqueeze(0) * xs_mat[r0:r1, g].unsqueeze(1))
        if bias is not None:
            acc = acc + bias[e].float().unsqueeze(0)
        y[r0:r1] = acc
    return y.to(out_dtype)


def _quantize_per_token(x):
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True) / 127.0
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(xf / safe).clamp(-127, 127).to(torch.int8)
    q = torch.where(scale > 0, q, torch.zeros_like(q))
    return q, scale.squeeze(-1).contiguous()


def _make_inputs(M, N, K, G, E, device, seed=0, symmetric=False, per_group=True):
    torch.manual_seed(seed)
    x = (torch.randn(M, K, dtype=torch.float32, device=device) * 0.5).to(torch.bfloat16)
    qws, wss, qzs = [], [], []
    for _ in range(E):
        w = (torch.randn(N, K, dtype=torch.float32, device=device) * 0.5).to(torch.bfloat16)
        qw, sc, qz = tinyops.quantize_awq_weight(w, G, symmetric=symmetric)
        qws.append(qw)
        wss.append(sc.float().contiguous())
        qzs.append(qz)
    qweight = torch.stack(qws, dim=0).contiguous()
    w_scales = torch.stack(wss, dim=0).contiguous()
    w_qzeros = torch.stack(qzs, dim=0).contiguous()
    if per_group:
        x_q, x_scale = tinyops.quantize_per_token_group_int8(x, G)
    else:
        x_q, x_scale = _quantize_per_token(x)
    return x_q, x_scale, qweight, w_scales, w_qzeros


# (M, N, K, G, E, block_m, expert_ids)
SHAPES = [
    (48, 64, 128, 64, 3, 16, [0, 2, 1]),  # Tensor Core BM=16, 2 groups
    (96, 64, 128, 32, 2, 32, [1, 0, 1]),  # Tensor Core BM=32
    (128, 40, 256, 64, 4, 64, [3, 1]),  # Tensor Core BM=64, N not a multiple of 64
    (48, 64, 128, 128, 2, 16, [0, 1, 0]),  # single group
    (33, 16, 64, 32, 2, 16, [1, 0, 1]),  # partial last block
    (16, 8, 32, 32, 1, 16, [0]),  # E=1 minimal
    (48, 64, 64, 16, 2, 16, [0, 1, 0]),  # G % 32 != 0 -> naive fallback
    (10, 24, 40, 8, 2, 5, [1, 0]),  # block_m=5, G < BK -> naive fallback
    (64, 16, 64, 64, 2, 8, [0, 1, 1, 0, 1, 0, 0, 1]),  # block_m=8 -> naive fallback
    (3, 64, 128, 64, 3, 1, [2, 0, 1]),  # block_m=1 decode GEMV
    (4, 48, 128, 64, 2, 1, [1, 0, 1, 0]),  # block_m=1, N not a multiple of 64
    (3, 64, 128, 64, 3, 1, [2, -1, 0]),  # block_m=1 skips invalid experts
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
@pytest.mark.parametrize("M,N,K,G,E,block_m,ids", SHAPES, ids=str)
def test_grouped_gemm_w4a8_matches_reference(device, out_dtype, M, N, K, G, E, block_m, ids):
    xq, xs, qw, ws, qz = _make_inputs(M, N, K, G, E, device, seed=0)
    expert_ids = torch.tensor(ids, dtype=torch.int32, device=device)
    xq_before = xq.clone()

    y = tinyops.grouped_gemm_w4a8(
        xq, xs, qw, ws, qz, expert_ids, block_m, out_dtype=out_dtype
    )

    ref = _ref_grouped_gemm_w4a8(
        xq, xs, qw, ws, qz, expert_ids, block_m, out_dtype=out_dtype
    )
    assert y.shape == (M, N) and y.dtype == out_dtype and y.device == xq.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, ref, **TOLERANCES[out_dtype])
    torch.testing.assert_close(xq, xq_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
@pytest.mark.parametrize("bias_dtype", [None, *BIAS_DTYPES], ids=str)
def test_grouped_gemm_w4a8_bias_dtypes(device, out_dtype, bias_dtype):
    M, N, K, G, E, block_m = 48, 40, 128, 64, 3, 16
    xq, xs, qw, ws, qz = _make_inputs(M, N, K, G, E, device, seed=1)
    bias = None
    if bias_dtype is not None:
        torch.manual_seed(2)
        bias = (torch.randn(E, N, dtype=torch.float32, device=device) * 0.5).to(bias_dtype)
    expert_ids = torch.tensor([0, 2, 1], dtype=torch.int32, device=device)

    y = tinyops.grouped_gemm_w4a8(
        xq, xs, qw, ws, qz, expert_ids, block_m, bias=bias, out_dtype=out_dtype
    )

    ref = _ref_grouped_gemm_w4a8(
        xq, xs, qw, ws, qz, expert_ids, block_m, bias=bias, out_dtype=out_dtype
    )
    torch.testing.assert_close(y, ref, **TOLERANCES[out_dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
@pytest.mark.parametrize(
    "M,N,K,G,E,block_m,ids",
    [
        (48, 64, 128, 64, 3, 16, [0, 2, 1]),
        (48, 64, 64, 16, 2, 16, [0, 1, 0]),
        (10, 24, 40, 8, 2, 5, [1, 0]),
        (4, 48, 128, 64, 2, 1, [1, 0, 1, 0]),
    ],
    ids=str,
)
def test_grouped_gemm_w4a8_per_token_scale(device, out_dtype, M, N, K, G, E, block_m, ids):
    xq, xs, qw, ws, qz = _make_inputs(M, N, K, G, E, device, seed=3, per_group=False)
    expert_ids = torch.tensor(ids, dtype=torch.int32, device=device)
    bias = torch.randn(E, N, dtype=torch.float32, device=device) * 0.1

    y = tinyops.grouped_gemm_w4a8(
        xq, xs, qw, ws, qz, expert_ids, block_m, bias=bias, out_dtype=out_dtype
    )

    ref = _ref_grouped_gemm_w4a8(
        xq, xs, qw, ws, qz, expert_ids, block_m, bias=bias, out_dtype=out_dtype
    )
    torch.testing.assert_close(y, ref, **TOLERANCES[out_dtype])


@pytest.mark.parametrize("device", DEVICES)
def test_grouped_gemm_w4a8_symmetric_weights(device):
    xq, xs, qw, ws, qz = _make_inputs(48, 64, 128, 64, 2, device, seed=4, symmetric=True)
    expert_ids = torch.tensor([1, 0, 1], dtype=torch.int32, device=device)
    y = tinyops.grouped_gemm_w4a8(
        xq, xs, qw, ws, qz, expert_ids, 16, out_dtype=torch.bfloat16
    )
    ref = _ref_grouped_gemm_w4a8(
        xq, xs, qw, ws, qz, expert_ids, 16, out_dtype=torch.bfloat16
    )
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.bfloat16])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("block_m", [5, 16], ids=str)
def test_grouped_gemm_w4a8_num_rows_skips_padding(device, block_m):
    M, N, K, G, E = 4 * block_m, 32, 128, 64, 3
    xq, xs, qw, ws, qz = _make_inputs(M, N, K, G, E, device, seed=5)
    bias = torch.randn(E, N, dtype=torch.float32, device=device) * 0.5
    expert_ids = torch.tensor([0, 1, 2, 0], dtype=torch.int32, device=device)
    limit = 2 * block_m - 3
    num_rows = torch.tensor([limit], dtype=torch.int32, device=device)

    y = tinyops.grouped_gemm_w4a8(
        xq, xs, qw, ws, qz, expert_ids, block_m, bias=bias, num_rows=num_rows
    )

    ref = _ref_grouped_gemm_w4a8(
        xq, xs, qw, ws, qz, expert_ids, block_m, bias=bias, num_rows=limit
    )
    assert torch.all(y[limit:] == 0)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_grouped_gemm_w4a8_num_rows_int64_and_over_bound(device):
    xq, xs, qw, ws, qz = _make_inputs(32, 16, 64, 32, 2, device, seed=6)
    expert_ids = torch.tensor([0, 1], dtype=torch.int32, device=device)
    num_rows = torch.tensor([7], dtype=torch.int64, device=device)
    y = tinyops.grouped_gemm_w4a8(xq, xs, qw, ws, qz, expert_ids, 16, num_rows=num_rows)
    ref = _ref_grouped_gemm_w4a8(xq, xs, qw, ws, qz, expert_ids, 16, num_rows=7)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])

    y2 = tinyops.grouped_gemm_w4a8(
        xq, xs, qw, ws, qz, expert_ids, 16,
        num_rows=torch.tensor([999], dtype=torch.int32, device=device),
    )
    torch.testing.assert_close(
        y2, _ref_grouped_gemm_w4a8(xq, xs, qw, ws, qz, expert_ids, 16),
        **TOLERANCES[torch.float32],
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("block_m", [5, 16], ids=str)
def test_grouped_gemm_w4a8_skips_invalid_expert_blocks(device, block_m):
    M, N, K, G, E = 3 * block_m, 16, 64, 32, 2
    xq, xs, qw, ws, qz = _make_inputs(M, N, K, G, E, device, seed=7)
    bias = torch.randn(E, N, dtype=torch.float32, device=device) * 0.5
    expert_ids = torch.tensor([0, -1, 5], dtype=torch.int32, device=device)

    y = tinyops.grouped_gemm_w4a8(xq, xs, qw, ws, qz, expert_ids, block_m, bias=bias)

    ref = _ref_grouped_gemm_w4a8(xq, xs, qw, ws, qz, expert_ids, block_m, bias=bias)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])
    assert torch.all(y[block_m:] == 0)


@pytest.mark.parametrize("device", DEVICES)
def test_grouped_gemm_w4a8_int64_ids_and_empty(device):
    xq, xs, qw, ws, qz = _make_inputs(32, 16, 64, 32, 2, device, seed=8)
    expert_ids = torch.tensor([1, 0], dtype=torch.int64, device=device)
    y = tinyops.grouped_gemm_w4a8(xq, xs, qw, ws, qz, expert_ids, 16)
    torch.testing.assert_close(
        y, _ref_grouped_gemm_w4a8(xq, xs, qw, ws, qz, expert_ids, 16),
        **TOLERANCES[torch.float32],
    )

    # M == 0.
    empty = tinyops.grouped_gemm_w4a8(
        torch.empty(0, 64, dtype=torch.int8, device=device),
        torch.empty(0, 2, dtype=torch.float32, device=device),
        qw,
        ws,
        qz,
        torch.empty(0, dtype=torch.int32, device=device),
        16,
    )
    assert empty.shape == (0, 16) and empty.dtype == torch.float32

    # N == 0 (J == 0).
    xq2 = torch.zeros(32, 64, dtype=torch.int8, device=device)
    xs2 = torch.ones(32, 2, dtype=torch.float32, device=device)
    empty_n = tinyops.grouped_gemm_w4a8(
        xq2,
        xs2,
        torch.empty(2, 64, 0, dtype=torch.int32, device=device),
        torch.empty(2, 2, 0, dtype=torch.float32, device=device),
        torch.empty(2, 2, 0, dtype=torch.int32, device=device),
        expert_ids,
        16,
    )
    assert empty_n.shape == (32, 0)


def test_grouped_gemm_w4a8_validation():
    xq, xs, qw, ws, qz = _make_inputs(32, 16, 64, 32, 2, "cpu", seed=9)
    ids = torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="x_q must be int8"):
        tinyops.grouped_gemm_w4a8(xq.to(torch.int32), xs, qw, ws, qz, ids, 16)
    with pytest.raises(RuntimeError, match="x_q must be 2-D"):
        tinyops.grouped_gemm_w4a8(xq.reshape(32, 64, 1), xs, qw, ws, qz, ids, 16)
    with pytest.raises(RuntimeError, match="x_q must be contiguous"):
        tinyops.grouped_gemm_w4a8(xq.t().contiguous().t(), xs, qw, ws, qz, ids, 16)
    with pytest.raises(RuntimeError, match="qweight must be int32"):
        tinyops.grouped_gemm_w4a8(xq, xs, qw.to(torch.int64), ws, qz, ids, 16)
    with pytest.raises(RuntimeError, match="qweight must be 3-D"):
        tinyops.grouped_gemm_w4a8(xq, xs, qw[0], ws, qz, ids, 16)
    with pytest.raises(RuntimeError, match="does not match qweight K"):
        tinyops.grouped_gemm_w4a8(xq, xs, torch.zeros(2, 63, 2, dtype=torch.int32), ws, qz, ids, 16)
    with pytest.raises(RuntimeError, match="w_scales must have shape"):
        tinyops.grouped_gemm_w4a8(xq, xs, qw, torch.ones(2, 2, 15), qz, ids, 16)
    with pytest.raises(RuntimeError, match="must be divisible by the group count"):
        tinyops.grouped_gemm_w4a8(xq, xs, qw, torch.ones(2, 3, 16), torch.zeros(2, 3, 2, dtype=torch.int32), ids, 16)
    with pytest.raises(RuntimeError, match="w_qzeros must have shape"):
        tinyops.grouped_gemm_w4a8(xq, xs, qw, ws, torch.zeros(2, 2, 1, dtype=torch.int32), ids, 16)
    with pytest.raises(RuntimeError, match="w_qzeros must be int32"):
        tinyops.grouped_gemm_w4a8(xq, xs, qw, ws, qz.to(torch.int64), ids, 16)
    with pytest.raises(RuntimeError, match="x_scale must have shape"):
        tinyops.grouped_gemm_w4a8(xq, torch.ones(31), qw, ws, qz, ids, 16)
    with pytest.raises(RuntimeError, match="x_scale must have shape"):
        tinyops.grouped_gemm_w4a8(xq, torch.ones(32, 3), qw, ws, qz, ids, 16)
    with pytest.raises(RuntimeError, match="must be float32"):
        tinyops.grouped_gemm_w4a8(xq, xs.half(), qw, ws, qz, ids, 16)
    with pytest.raises(RuntimeError, match="must be float32"):
        tinyops.grouped_gemm_w4a8(xq, xs, qw, ws.half(), qz, ids, 16)
    with pytest.raises(RuntimeError, match="block_m must be >= 1"):
        tinyops.grouped_gemm_w4a8(xq, xs, qw, ws, qz, ids, 0)
    with pytest.raises(RuntimeError, match="expert_ids length"):
        tinyops.grouped_gemm_w4a8(xq, xs, qw, ws, qz, ids[:1], 16)
    with pytest.raises(RuntimeError, match="int32 or int64"):
        tinyops.grouped_gemm_w4a8(xq, xs, qw, ws, qz, ids.float(), 16)
    with pytest.raises(RuntimeError, match="bias shape"):
        tinyops.grouped_gemm_w4a8(xq, xs, qw, ws, qz, ids, 16, bias=torch.zeros(2, 15))
    with pytest.raises(RuntimeError, match="unsupported bias dtype"):
        tinyops.grouped_gemm_w4a8(xq, xs, qw, ws, qz, ids, 16, bias=torch.zeros(2, 16, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="num_rows must be int32 or int64"):
        tinyops.grouped_gemm_w4a8(xq, xs, qw, ws, qz, ids, 16, num_rows=torch.tensor([3.0]))
    with pytest.raises(RuntimeError, match="num_rows must hold exactly one value"):
        tinyops.grouped_gemm_w4a8(
            xq, xs, qw, ws, qz, ids, 16, num_rows=torch.tensor([3, 4], dtype=torch.int32)
        )
    with pytest.raises(RuntimeError, match="unsupported out_dtype"):
        tinyops.grouped_gemm_w4a8(xq, xs, qw, ws, qz, ids, 16, out_dtype=torch.int32)
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.grouped_gemm_w4a8(
                xq, xs, qw, ws, qz, ids, 16, bias=torch.zeros(2, 16, device="cuda:0")
            )


def test_grouped_gemm_w4a8_torch_ops_namespace():
    xq, xs, qw, ws, qz = _make_inputs(32, 16, 64, 32, 2, "cpu", seed=10)
    ids = torch.tensor([0, 1], dtype=torch.int32)
    y = torch.ops.tinyops.grouped_gemm_w4a8(xq, xs, qw, ws, qz, ids, 16, None, None, None)
    ref = _ref_grouped_gemm_w4a8(xq, xs, qw, ws, qz, ids, 16)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])


@requires_cuda
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
def test_grouped_gemm_w4a8_cuda_graph_capture_replay(out_dtype):
    device = torch.device("cuda:0")
    M, N, K, G, E, block_m = 64, 64, 128, 64, 2, 16
    static_xq, static_xs, static_qw, static_ws, static_qz = _make_inputs(
        M, N, K, G, E, device, seed=11
    )
    static_bias = torch.randn(E, N, dtype=torch.float32, device=device) * 0.1
    static_ids = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=device)
    static_num_rows = torch.tensor([M - 8], dtype=torch.int32, device=device)

    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.grouped_gemm_w4a8(
                static_xq, static_xs, static_qw, static_ws, static_qz, static_ids, block_m,
                bias=static_bias, num_rows=static_num_rows, out_dtype=out_dtype,
            )
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.grouped_gemm_w4a8(
            static_xq, static_xs, static_qw, static_ws, static_qz, static_ids, block_m,
            bias=static_bias, num_rows=static_num_rows, out_dtype=out_dtype,
        )

    for seed in (12, 13):
        xq, xs, qw, ws, qz = _make_inputs(M, N, K, G, E, device, seed=seed)
        static_xq.copy_(xq)
        static_xs.copy_(xs)
        static_qw.copy_(qw)
        static_ws.copy_(ws)
        static_qz.copy_(qz)
        graph.replay()
        ref = _ref_grouped_gemm_w4a8(
            static_xq, static_xs, static_qw, static_ws, static_qz, static_ids, block_m,
            bias=static_bias, num_rows=M - 8, out_dtype=out_dtype,
        )
        torch.testing.assert_close(static_y, ref, **TOLERANCES[out_dtype])


@requires_cuda
def test_grouped_gemm_w4a8_non_default_stream():
    device = torch.device("cuda:0")
    xq, xs, qw, ws, qz = _make_inputs(96, 64, 128, 64, 3, device, seed=14)
    ids = torch.tensor([2, 0, 1], dtype=torch.int32, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        y = tinyops.grouped_gemm_w4a8(xq, xs, qw, ws, qz, ids, 32, out_dtype=torch.float16)
    stream.synchronize()

    ref = _ref_grouped_gemm_w4a8(xq, xs, qw, ws, qz, ids, 32, out_dtype=torch.float16)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float16])
