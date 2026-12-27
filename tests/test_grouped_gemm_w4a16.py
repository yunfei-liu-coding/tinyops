"""Tests for tinyops.grouped_gemm_w4a16 (grouped AWQ W4A16 expert GEMM)."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
X_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
OUT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
BIAS_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: dict(rtol=1e-4, atol=2e-4),
    torch.float16: dict(rtol=2e-3, atol=2e-2),
    torch.bfloat16: dict(rtol=2e-2, atol=5e-2),
}
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")

AWQ_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


def _ref_dequant_w(qweight, scales, qzeros):
    K, J = qweight.shape
    groups = scales.shape[0]
    G = K // groups
    N = J * 8
    order = torch.tensor(AWQ_ORDER, dtype=torch.int64, device=qweight.device)
    q = ((qweight.to(torch.int64).unsqueeze(-1) >> (4 * order)) & 0xF).reshape(K, N)
    zp = ((qzeros.to(torch.int64).unsqueeze(-1) >> (4 * order)) & 0xF).reshape(groups, N)
    w = (q.float() - zp.float().repeat_interleave(G, dim=0)) * scales.float().repeat_interleave(
        G, dim=0
    )
    return w.to(scales.dtype).t().contiguous()  # (N, K)


def _ref_grouped_w4a16(
    x, qweight, scales, qzeros, expert_ids, block_m, bias=None, num_rows=None,
    out_dtype=torch.float32,
):
    M, K = x.shape
    E, J = qweight.shape[0], qweight.shape[2]
    N = J * 8
    y = torch.zeros((M, N), dtype=out_dtype, device=x.device)
    limit = M if num_rows is None else min(M, int(num_rows))
    for b in range((M + block_m - 1) // block_m):
        e = int(expert_ids[b])
        r0 = b * block_m
        r1 = min(M, r0 + block_m)
        if e < 0 or e >= E:
            continue
        w = _ref_dequant_w(qweight[e], scales[e], qzeros[e])  # (N, K) in x dtype
        wf = w.float()
        if x.dtype != torch.float32:
            wf = wf.to(x.dtype).float()
        out = x[r0:r1].float() @ wf.t()
        if bias is not None:
            out = out + bias[e].float()
        rows = min(r1, limit)
        if rows > r0:
            y[r0:rows] = out[: rows - r0].to(out_dtype)
    return y


def _make_grouped_inputs(E, M, N, K, G, x_dtype, device, block_m, seed=0, symmetric=False,
                         expert_ids=None):
    torch.manual_seed(seed)
    x = (torch.randn(M, K, dtype=torch.float32, device=device) * 0.5).to(x_dtype)
    w = (torch.randn(E, N, K, dtype=torch.float32, device=device) * 0.5).to(x_dtype)
    qws, scs, qzs = [], [], []
    for e in range(E):
        qw, sc, qz = tinyops.quantize_awq_weight(w[e], G, symmetric=symmetric)
        qws.append(qw)
        scs.append(sc)
        qzs.append(qz)
    qweight = torch.stack(qws).contiguous()
    scales = torch.stack(scs).contiguous()
    qzeros = torch.stack(qzs).contiguous()
    if expert_ids is None:
        expert_ids = torch.randint(0, E, ((M + block_m - 1) // block_m,), dtype=torch.int32,
                                  device=device)
    return x, qweight, scales, qzeros, expert_ids


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("x_dtype", X_DTYPES, ids=str)
@pytest.mark.parametrize("block_m", [16, 32, 64, 5], ids=str)
def test_grouped_gemm_w4a16(device, x_dtype, block_m):
    E, M, N, K, G = 3, 40, 64, 128, 32
    num_blocks = (M + block_m - 1) // block_m
    eids = torch.randint(0, E, (num_blocks,), dtype=torch.int32, device=device)
    if num_blocks >= 3:
        eids[1] = -1  # invalid expert block -> zero rows
        eids[-1] = E  # out-of-range expert -> zero rows
    x, qw, sc, qz, eids = _make_grouped_inputs(
        E, M, N, K, G, x_dtype, device, block_m, seed=0, expert_ids=eids
    )
    bias = torch.randn(E, N, dtype=torch.float32, device=device) * 0.1
    num_rows = torch.tensor([M - 7], dtype=torch.int32, device=device)
    y = tinyops.grouped_gemm_w4a16(
        x, qw, sc, qz, eids, block_m, bias=bias, num_rows=num_rows
    )
    ref = _ref_grouped_w4a16(
        x, qw, sc, qz, eids, block_m, bias=bias, num_rows=num_rows, out_dtype=torch.float32
    )
    assert y.shape == (M, N) and y.dtype == torch.float32 and y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("x_dtype", X_DTYPES, ids=str)
@pytest.mark.parametrize(
    "E,M,N,K,G",
    [
        (2, 17, 32, 64, 16),  # group smaller than BK
        (3, 9, 24, 27, 9),    # odd K, non-multiple group
        (2, 10, 16, 40, 8),   # group smaller than BK and odd tile tail
        (2, 12, 48, 96, 48),  # G not a multiple of 32
    ],
    ids=str,
)
@pytest.mark.parametrize("block_m", [16, 64], ids=str)
def test_grouped_gemm_w4a16_general_k(device, x_dtype, E, M, N, K, G, block_m):
    x, qw, sc, qz, eids = _make_grouped_inputs(
        E, M, N, K, G, x_dtype, device, block_m, seed=1
    )
    y = tinyops.grouped_gemm_w4a16(x, qw, sc, qz, eids, block_m)
    ref = _ref_grouped_w4a16(x, qw, sc, qz, eids, block_m)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
@pytest.mark.parametrize("bias_dtype", [None, *BIAS_DTYPES], ids=str)
def test_grouped_gemm_w4a16_out_and_bias_dtypes(device, out_dtype, bias_dtype):
    x_dtype = torch.float16 if out_dtype == torch.float16 else torch.bfloat16
    E, M, N, K, G, block_m = 2, 20, 64, 128, 64, 16
    x, qw, sc, qz, eids = _make_grouped_inputs(
        E, M, N, K, G, x_dtype, device, block_m, seed=2
    )
    bias = None
    if bias_dtype is not None:
        bias = (torch.randn(E, N, dtype=torch.float32, device=device) * 0.1).to(bias_dtype)
    y = tinyops.grouped_gemm_w4a16(
        x, qw, sc, qz, eids, block_m, bias=bias, out_dtype=out_dtype
    )
    ref = _ref_grouped_w4a16(
        x, qw, sc, qz, eids, block_m, bias=bias, out_dtype=out_dtype
    )
    assert y.dtype == out_dtype and y.shape == ref.shape
    torch.testing.assert_close(y, ref, **TOLERANCES[out_dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("block_m", [16, 64], ids=str)
def test_grouped_gemm_w4a16_symmetric_weights(device, x_dtype, block_m):
    x, qw, sc, qz, eids = _make_grouped_inputs(
        2, 20, 64, 128, 64, x_dtype, device, block_m, seed=3, symmetric=True
    )
    y = tinyops.grouped_gemm_w4a16(x, qw, sc, qz, eids, block_m, out_dtype=x_dtype)
    ref = _ref_grouped_w4a16(x, qw, sc, qz, eids, block_m, out_dtype=x_dtype)
    torch.testing.assert_close(y, ref, **TOLERANCES[x_dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64], ids=str)
def test_grouped_gemm_w4a16_int64_ids_and_num_rows(device, id_dtype):
    E, M, N, K, G, block_m = 2, 18, 32, 64, 32, 16
    eids = torch.tensor([1, 0], dtype=id_dtype, device=device)
    x, qw, sc, qz, _ = _make_grouped_inputs(
        E, M, N, K, G, torch.bfloat16, device, block_m, seed=4, expert_ids=eids
    )
    for nr_dtype in (torch.int32, torch.int64):
        num_rows = torch.tensor([13], dtype=nr_dtype, device=device)
        y = tinyops.grouped_gemm_w4a16(x, qw, sc, qz, eids, block_m, num_rows=num_rows)
        ref = _ref_grouped_w4a16(x, qw, sc, qz, eids, block_m, num_rows=num_rows)
        torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])


@pytest.mark.parametrize("device", DEVICES)
def test_grouped_gemm_w4a16_zero_dims(device):
    E, K, N, G = 2, 64, 32, 32
    x = torch.empty(0, K, dtype=torch.float16, device=device)
    qw = torch.zeros(E, K, N // 8, dtype=torch.int32, device=device)
    sc = torch.zeros(E, K // G, N, dtype=torch.float16, device=device)
    qz = torch.zeros(E, K // G, N // 8, dtype=torch.int32, device=device)
    eids = torch.empty(0, dtype=torch.int32, device=device)
    y0 = tinyops.grouped_gemm_w4a16(x, qw, sc, qz, eids, 16, out_dtype=torch.bfloat16)
    assert y0.shape == (0, N) and y0.dtype == torch.bfloat16

    x2 = torch.randn(4, K, dtype=torch.float16, device=device)
    qw2 = torch.empty(E, K, 0, dtype=torch.int32, device=device)
    sc2 = torch.empty(E, K // G, 0, dtype=torch.float16, device=device)
    qz2 = torch.empty(E, K // G, 0, dtype=torch.int32, device=device)
    eids2 = torch.tensor([0], dtype=torch.int32, device=device)
    y1 = tinyops.grouped_gemm_w4a16(x2, qw2, sc2, qz2, eids2, 4)
    assert y1.shape == (4, 0)


@pytest.mark.parametrize("device", DEVICES)
def test_grouped_gemm_w4a16_validation(device):
    E, M, N, K, G, block_m = 2, 16, 32, 64, 32, 16
    x, qw, sc, qz, eids = _make_grouped_inputs(
        E, M, N, K, G, torch.float16, device, block_m, seed=5
    )
    bias = torch.zeros(E, N, dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError, match="x must be float32, float16 or bfloat16"):
        tinyops.grouped_gemm_w4a16(x.to(torch.int32), qw, sc, qz, eids, block_m)
    with pytest.raises(RuntimeError, match="x must be contiguous"):
        tinyops.grouped_gemm_w4a16(x.t().contiguous().t(), qw, sc, qz, eids, block_m)
    with pytest.raises(RuntimeError, match="x must be 2-D"):
        tinyops.grouped_gemm_w4a16(x.reshape(-1), qw, sc, qz, eids, block_m)
    with pytest.raises(RuntimeError, match="qweight must be int32"):
        tinyops.grouped_gemm_w4a16(x, qw.to(torch.int64), sc, qz, eids, block_m)
    with pytest.raises(RuntimeError, match="qweight must be 3-D"):
        tinyops.grouped_gemm_w4a16(x, qw.reshape(E, -1), sc, qz, eids, block_m)
    with pytest.raises(RuntimeError, match="scales dtype must match x dtype"):
        tinyops.grouped_gemm_w4a16(x, qw, sc.float(), qz, eids, block_m)
    with pytest.raises(RuntimeError, match="scales must be 3-D"):
        tinyops.grouped_gemm_w4a16(x, qw, sc.reshape(E, -1), qz, eids, block_m)
    with pytest.raises(RuntimeError, match="qzeros must have shape"):
        tinyops.grouped_gemm_w4a16(
            x, qw, sc, torch.zeros(E, 1, N // 8, dtype=torch.int32, device=device), eids, block_m
        )
    with pytest.raises(RuntimeError, match="x K .* does not match qweight K"):
        tinyops.grouped_gemm_w4a16(
            torch.zeros(M, K * 2, dtype=torch.float16, device=device), qw, sc, qz, eids, block_m
        )
    with pytest.raises(RuntimeError, match="divisible by the group count"):
        tinyops.grouped_gemm_w4a16(
            x, qw, torch.zeros(E, 3, N, dtype=torch.float16, device=device),
            torch.zeros(E, 3, N // 8, dtype=torch.int32, device=device), eids, block_m,
        )
    with pytest.raises(RuntimeError, match="block_m must be >= 1"):
        tinyops.grouped_gemm_w4a16(x, qw, sc, qz, eids, 0)
    with pytest.raises(RuntimeError, match="expert_ids length"):
        tinyops.grouped_gemm_w4a16(x, qw, sc, qz, eids[:0], block_m)
    with pytest.raises(RuntimeError, match="expert_ids must be 1-D"):
        tinyops.grouped_gemm_w4a16(x, qw, sc, qz, eids.reshape(1, -1), block_m)
    with pytest.raises(RuntimeError, match="expert_ids must be int32 or int64"):
        tinyops.grouped_gemm_w4a16(x, qw, sc, qz, eids.float(), block_m)
    with pytest.raises(RuntimeError, match="bias shape"):
        tinyops.grouped_gemm_w4a16(x, qw, sc, qz, eids, block_m, bias=bias[:1])
    with pytest.raises(RuntimeError, match="bias must be 2-D"):
        tinyops.grouped_gemm_w4a16(x, qw, sc, qz, eids, block_m, bias=bias.reshape(-1))
    with pytest.raises(RuntimeError, match="unsupported bias dtype"):
        tinyops.grouped_gemm_w4a16(x, qw, sc, qz, eids, block_m, bias=bias.to(torch.int32))
    with pytest.raises(RuntimeError, match="unsupported out_dtype"):
        tinyops.grouped_gemm_w4a16(x, qw, sc, qz, eids, block_m, out_dtype=torch.int32)
    with pytest.raises(RuntimeError, match="num_rows must hold exactly one value"):
        tinyops.grouped_gemm_w4a16(
            x, qw, sc, qz, eids, block_m,
            num_rows=torch.zeros(2, dtype=torch.int32, device=device),
        )
    with pytest.raises(RuntimeError, match="num_rows must be int32 or int64"):
        tinyops.grouped_gemm_w4a16(
            x, qw, sc, qz, eids, block_m, num_rows=torch.tensor([1.0], device=device)
        )
    with pytest.raises(RuntimeError, match="scales must be contiguous"):
        tinyops.grouped_gemm_w4a16(x, qw, sc.transpose(1, 2).contiguous().transpose(1, 2),
                                   qz, eids, block_m)
    if CUDA_AVAILABLE and device == "cpu":
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.grouped_gemm_w4a16(x, qw, sc, qz, eids.cuda(), block_m)
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.grouped_gemm_w4a16(x, qw, sc, qz, eids, block_m, bias=bias.cuda())


def test_grouped_gemm_w4a16_torch_ops_namespace():
    E, M, N, K, G, block_m = 2, 16, 32, 64, 32, 16
    x, qw, sc, qz, eids = _make_grouped_inputs(
        E, M, N, K, G, torch.float32, "cpu", block_m, seed=6
    )
    bias = torch.randn(E, N) * 0.1
    y = torch.ops.tinyops.grouped_gemm_w4a16(x, qw, sc, qz, eids, block_m, bias, None, None)
    ref = _ref_grouped_w4a16(x, qw, sc, qz, eids, block_m, bias=bias)
    torch.testing.assert_close(y, ref, **TOLERANCES[torch.float32])


@requires_cuda
@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16], ids=str)
def test_grouped_gemm_w4a16_cuda_graph_capture_replay(x_dtype):
    device = torch.device("cuda:0")
    E, M, N, K, G, block_m = 2, 32, 64, 128, 64, 16
    static_x, static_qw, static_sc, static_qz, static_eids = _make_grouped_inputs(
        E, M, N, K, G, x_dtype, device, block_m, seed=7
    )
    static_bias = torch.randn(E, N, dtype=torch.float32, device=device) * 0.1

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.grouped_gemm_w4a16(
                static_x, static_qw, static_sc, static_qz, static_eids, block_m,
                bias=static_bias,
            )
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = tinyops.grouped_gemm_w4a16(
            static_x, static_qw, static_sc, static_qz, static_eids, block_m, bias=static_bias
        )

    for seed in (8, 9):
        torch.manual_seed(seed)
        static_x.copy_(torch.randn_like(static_x))
        static_bias.copy_(torch.randn_like(static_bias) * 0.1)
        graph.replay()
        ref = _ref_grouped_w4a16(
            static_x, static_qw, static_sc, static_qz, static_eids, block_m, bias=static_bias
        )
        torch.testing.assert_close(static_y, ref, **TOLERANCES[torch.float32])


@requires_cuda
@pytest.mark.parametrize("x_dtype", X_DTYPES, ids=str)
def test_grouped_gemm_w4a16_non_default_stream(x_dtype):
    device = torch.device("cuda:0")
    E, M, N, K, G, block_m = 2, 32, 64, 128, 64, 16
    x, qw, sc, qz, eids = _make_grouped_inputs(
        E, M, N, K, G, x_dtype, device, block_m, seed=10
    )
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        y = tinyops.grouped_gemm_w4a16(
            x, qw, sc, qz, eids, block_m, out_dtype=x_dtype, stream=stream
        )
    stream.synchronize()
    ref = _ref_grouped_w4a16(x, qw, sc, qz, eids, block_m, out_dtype=x_dtype)
    torch.testing.assert_close(y, ref, **TOLERANCES[x_dtype])
