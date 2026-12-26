"""Tests for the AWQ int4 format layer.

Covers pack_int4 / unpack_int4 (AWQ nibble order), quantize_awq_weight
(asymmetric & symmetric), awq_dequantize, and quantize_per_token_group_int8.
"""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")

AWQ_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


# ---------------------------------------------------------------------------
# Reference implementations (plain torch, matching the AWQ format spec)
# ---------------------------------------------------------------------------
def _ref_pack(x: torch.Tensor) -> torch.Tensor:
    xv = x.reshape(-1, x.shape[-1]).to(torch.int64) & 0xF
    rows, k = xv.shape
    packed = torch.zeros((rows, k // 8), dtype=torch.int64, device=x.device)
    for c in range(8):
        shift = 4 * AWQ_ORDER[c]
        packed |= xv[:, c::8] << shift
    return packed.to(torch.int32).reshape(*x.shape[:-1], k // 8)


def _ref_unpack(packed: torch.Tensor) -> torch.Tensor:
    p = packed.reshape(-1, packed.shape[-1]).to(torch.int64)
    rows, cols = p.shape
    out = torch.zeros((rows, cols * 8), dtype=torch.int64, device=packed.device)
    for c in range(8):
        out[:, c::8] = (p >> (4 * AWQ_ORDER[c])) & 0xF
    return out.to(torch.int8).reshape(*packed.shape[:-1], cols * 8)


def _ref_awq_quant(w: torch.Tensor, group_size: int, symmetric: bool):
    """Reference AWQ quantization in fp32 with scale rounded to w.dtype."""
    N, K = w.shape
    groups = K // group_size
    wf = w.float().reshape(N, groups, group_size)
    wf = wf.permute(1, 0, 2)  # (groups, N, G)
    mn = wf.amin(dim=-1)
    mx = wf.amax(dim=-1)
    if symmetric:
        scale = torch.maximum(mn.abs(), mx.abs()).clamp(min=1e-8).double() / 7.0
    else:
        scale = (mx - mn).clamp(min=1e-5).double() / 15.0
    scale_stored = scale.float().to(w.dtype)
    s = scale_stored.float()
    if symmetric:
        zp = torch.full(scale.shape, 8, dtype=torch.int64, device=w.device)
    else:
        zp = torch.round(-mn / s).clamp(0, 15).to(torch.int64)
    safe = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.round(wf / safe.unsqueeze(-1)).to(torch.int64) + zp.unsqueeze(-1)
    q = q.clamp(0, 15)
    q = torch.where((s > 0).unsqueeze(-1), q, zp.unsqueeze(-1).expand_as(q))
    # q: (groups, N, G) -> (N, K)
    q_nk = q.permute(1, 0, 2).reshape(N, K).to(torch.int8)
    # qweight[k, n] packed along n
    q_kn = q_nk.t().contiguous()  # (K, N)
    qweight = _ref_pack(q_kn)
    # qzeros[g, n] packed along n
    qzeros = _ref_pack(zp.to(torch.int8))
    return qweight, scale_stored.contiguous(), qzeros


def _ref_awq_dequant(qweight, scales, qzeros):
    K = qweight.shape[0]
    groups = scales.shape[0]
    G = K // groups
    N = scales.shape[1]
    q = _ref_unpack(qweight).to(torch.float32)  # (K, N)
    zp = _ref_unpack(qzeros).to(torch.float32)  # (groups, N)
    zp_full = zp.repeat_interleave(G, dim=0)
    sc_full = scales.float().repeat_interleave(G, dim=0)
    return ((q - zp_full) * sc_full).to(scales.dtype)


def _ref_quantize_group(x: torch.Tensor, group_size: int):
    M, K = x.shape
    groups = K // group_size
    xf = x.float().reshape(M, groups, group_size)
    absmax = xf.abs().amax(dim=-1)
    scale = (absmax.double() / 127.0).float()
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(xf / safe.unsqueeze(-1)).clamp(-127, 127)
    q = torch.where(scale.unsqueeze(-1) > 0, q, torch.zeros_like(q))
    return q.to(torch.int8).reshape(M, K), scale


# ---------------------------------------------------------------------------
# pack_int4 / unpack_int4
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8], ids=str)
@pytest.mark.parametrize("shape", [(8,), (3, 8), (2, 3, 16), (5, 24)], ids=str)
def test_pack_unpack_int4(device, dtype, shape):
    torch.manual_seed(0)
    x = torch.randint(0, 16, shape, dtype=torch.int64, device=device).to(dtype)
    packed = tinyops.pack_int4(x)
    ref_packed = _ref_pack(x)
    assert packed.shape == ref_packed.shape and packed.dtype == torch.int32
    assert packed.device == x.device and packed.is_contiguous()
    torch.testing.assert_close(packed, ref_packed, rtol=0, atol=0)

    unpacked = tinyops.unpack_int4(packed)
    ref_unpacked = _ref_unpack(packed)
    assert unpacked.shape == x.shape and unpacked.dtype == torch.int8
    assert unpacked.device == x.device and unpacked.is_contiguous()
    torch.testing.assert_close(unpacked, ref_unpacked, rtol=0, atol=0)
    torch.testing.assert_close(unpacked.to(torch.int64), x.to(torch.int64), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_pack_int4_known_order(device):
    # Columns 0..7 = 0..7: nibble index of column c is (c & 1) * 4 + (c >> 1),
    # so value c lands in nibble AWQ_ORDER[c] = [0, 4, 1, 5, 2, 6, 3, 7].
    x = torch.arange(8, dtype=torch.int8, device=device).reshape(1, 8)
    packed = tinyops.pack_int4(x)
    expected = 0
    for c in range(8):
        expected |= c << (4 * AWQ_ORDER[c])
    assert packed.item() == expected
    # Nibble contents at shifts 0..7: [0, 2, 4, 6, 1, 3, 5, 7] (inverse order).
    raw = packed.item() & 0xFFFFFFFF
    assert [((raw >> (4 * i)) & 0xF) for i in range(8)] == [0, 2, 4, 6, 1, 3, 5, 7]
    torch.testing.assert_close(tinyops.unpack_int4(packed), x, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_pack_unpack_int4_empty(device):
    x = torch.empty(0, 8, dtype=torch.int8, device=device)
    packed = tinyops.pack_int4(x)
    assert packed.shape == (0, 1) and packed.dtype == torch.int32
    unpacked = tinyops.unpack_int4(packed)
    assert unpacked.shape == (0, 8) and unpacked.dtype == torch.int8

    x0 = torch.empty(4, 0, dtype=torch.int8, device=device)
    packed0 = tinyops.pack_int4(x0)
    assert packed0.shape == (4, 0)


def test_pack_unpack_int4_validation():
    x = torch.zeros(4, 8, dtype=torch.int8)
    with pytest.raises(RuntimeError, match="int8 or uint8"):
        tinyops.pack_int4(x.to(torch.int32))
    with pytest.raises(RuntimeError, match="multiple of 8"):
        tinyops.pack_int4(torch.zeros(4, 6, dtype=torch.int8))
    with pytest.raises(RuntimeError, match="at least 1 dimension"):
        tinyops.pack_int4(torch.tensor(1, dtype=torch.int8))
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.pack_int4(torch.zeros(8, 4, dtype=torch.int8).t())
    p = torch.zeros(4, 2, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="packed must be int32"):
        tinyops.unpack_int4(p.to(torch.int64))
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.unpack_int4(p.t())
    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="must be contiguous"):
            tinyops.pack_int4(torch.zeros(8, 4, dtype=torch.int8, device="cuda:0").t())


# ---------------------------------------------------------------------------
# quantize_awq_weight / awq_dequantize
# ---------------------------------------------------------------------------
AWQ_SHAPES = [
    # (N, K, group_size)
    (8, 8, 8),
    (16, 32, 16),
    (32, 64, 32),
    (64, 128, 128),
    (64, 128, 32),
    (24, 256, 64),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("symmetric", [False, True], ids=["asym", "sym"])
@pytest.mark.parametrize("shape", AWQ_SHAPES, ids=str)
def test_quantize_awq_weight(device, dtype, symmetric, shape):
    torch.manual_seed(1)
    N, K, G = shape
    w = (torch.randn(N, K, dtype=torch.float32, device=device) * 2.0).to(dtype)
    w_before = w.clone()

    qweight, scales, qzeros = tinyops.quantize_awq_weight(w, G, symmetric=symmetric)
    qw_ref, sc_ref, qz_ref = _ref_awq_quant(w, G, symmetric)

    assert qweight.shape == (K, N // 8) and qweight.dtype == torch.int32
    assert scales.shape == (K // G, N) and scales.dtype == dtype
    assert qzeros.shape == (K // G, N // 8) and qzeros.dtype == torch.int32
    assert qweight.device == w.device and scales.device == w.device
    assert qweight.is_contiguous() and scales.is_contiguous() and qzeros.is_contiguous()
    torch.testing.assert_close(qweight, qw_ref, rtol=0, atol=0)
    torch.testing.assert_close(scales, sc_ref, rtol=0, atol=0)
    torch.testing.assert_close(qzeros, qz_ref, rtol=0, atol=0)
    torch.testing.assert_close(w, w_before, rtol=0, atol=0)

    # Dequantize must match the reference and reconstruct w closely.
    deq = tinyops.awq_dequantize(qweight, scales, qzeros)
    deq_ref = _ref_awq_dequant(qweight, scales, qzeros)
    assert deq.shape == (K, N) and deq.dtype == dtype
    torch.testing.assert_close(deq, deq_ref, rtol=0, atol=0)

    w_ref_deq = _ref_awq_dequant(qw_ref, sc_ref, qz_ref)
    torch.testing.assert_close(deq, w_ref_deq, rtol=0, atol=0)
    # Reconstruction error is bounded by one quantization step (half a step for
    # rounding, plus clamping at the group range ends).
    step = scales.float().repeat_interleave(K // scales.shape[0], dim=0)  # (K, N)
    err = (deq.float() - w.t().float()).abs()
    assert torch.all(err <= 1.5 * step + 1e-6), (err - 1.5 * step).max().item()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_quantize_awq_weight_zero_group(device, dtype):
    # All-zero channels: asymmetric -> scale >= 1e-5/15, zp = 0, q = 0;
    # symmetric -> zp = 8, q = 8; dequant must be exactly zero either way.
    w = torch.zeros(16, 32, dtype=dtype, device=device)
    w[3, 5] = 4.0
    w[3, 6] = -4.0
    for symmetric in (False, True):
        qweight, scales, qzeros = tinyops.quantize_awq_weight(w, 16, symmetric=symmetric)
        qw_ref, sc_ref, qz_ref = _ref_awq_quant(w, 16, symmetric)
        torch.testing.assert_close(qweight, qw_ref, rtol=0, atol=0)
        torch.testing.assert_close(scales, sc_ref, rtol=0, atol=0)
        torch.testing.assert_close(qzeros, qz_ref, rtol=0, atol=0)
        deq = tinyops.awq_dequantize(qweight, scales, qzeros)
        zero_cols = [n for n in range(16) if n != 3]
        torch.testing.assert_close(
            deq[:, zero_cols],
            torch.zeros(32, len(zero_cols), dtype=dtype, device=device),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(deq[:, 3].float(), w[3].float(), rtol=0.1, atol=0.1)
        assert scales[0, 3].item() > 0.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_quantize_awq_weight_clamp(device, dtype):
    # Extreme values exercise the q / zp clamping paths.
    torch.manual_seed(2)
    w = torch.empty(16, 32, dtype=torch.float32, device=device)
    w[:, :16] = torch.linspace(-100.0, 100.0, 16)
    w[:, 16:] = torch.linspace(-0.01, 0.01, 16)
    w = w.to(dtype)
    for symmetric in (False, True):
        qweight, scales, qzeros = tinyops.quantize_awq_weight(w, 16, symmetric=symmetric)
        qw_ref, sc_ref, qz_ref = _ref_awq_quant(w, 16, symmetric)
        torch.testing.assert_close(qweight, qw_ref, rtol=0, atol=0)
        torch.testing.assert_close(scales, sc_ref, rtol=0, atol=0)
        torch.testing.assert_close(qzeros, qz_ref, rtol=0, atol=0)
        # Every packed nibble is in [0, 15].
        unpacked = tinyops.unpack_int4(qweight)
        assert unpacked.min().item() >= 0 and unpacked.max().item() <= 15


@pytest.mark.parametrize("device", DEVICES)
def test_awq_dequantize_manual(device):
    # Hand-built AWQ tensors: G = 2, K = 4, N = 8.
    # qweight[k, 0]: nibble c holds q = k + c (mod 16) for column c.
    def _pack8(vals):
        packed = 0
        for c in range(8):
            packed |= (vals[c] & 0xF) << (4 * AWQ_ORDER[c])
        return packed - (1 << 32) if packed >= (1 << 31) else packed

    qweight = torch.zeros(4, 1, dtype=torch.int32)
    for k in range(4):
        qweight[k, 0] = _pack8([(k + c) & 0xF for c in range(8)])
    # qzeros[g, 0]: zp = 2 * g + (c & 1)
    qzeros = torch.zeros(2, 1, dtype=torch.int32)
    for g in range(2):
        qzeros[g, 0] = _pack8([(2 * g + (c & 1)) & 0xF for c in range(8)])
    scales = torch.arange(16, dtype=torch.float32).reshape(2, 8) * 0.1 + 0.5
    qweight, qzeros, scales = qweight.to(device), qzeros.to(device), scales.to(device)

    out = tinyops.awq_dequantize(qweight, scales, qzeros)
    assert out.shape == (4, 8) and out.dtype == torch.float32
    for k in range(4):
        g = k // 2
        for c in range(8):
            q = (k + c) & 0xF
            zp = 2 * g + (c & 1)
            expected = (q - zp) * scales[g, c].item()
            assert out[k, c].item() == pytest.approx(expected, rel=0, abs=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_awq_dequantize_empty_and_validation(device):
    # K == 0
    qw = torch.empty(0, 2, dtype=torch.int32, device=device)
    sc = torch.empty(0, 16, dtype=torch.float32, device=device)
    qz = torch.empty(0, 2, dtype=torch.int32, device=device)
    out = tinyops.awq_dequantize(qw, sc, qz)
    assert out.shape == (0, 16) and out.dtype == torch.float32

    qw = torch.zeros(8, 2, dtype=torch.int32, device=device)
    sc = torch.ones(2, 16, dtype=torch.float32, device=device)
    qz = torch.zeros(2, 2, dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="qweight must be int32"):
        tinyops.awq_dequantize(qw.to(torch.int64), sc, qz)
    with pytest.raises(RuntimeError, match="qweight must be 2-D"):
        tinyops.awq_dequantize(qw.reshape(-1), sc, qz)
    with pytest.raises(RuntimeError, match="scales N dim"):
        tinyops.awq_dequantize(qw, torch.ones(2, 8, dtype=torch.float32, device=device), qz)
    with pytest.raises(RuntimeError, match="qzeros must have shape"):
        tinyops.awq_dequantize(qw, sc, torch.zeros(2, 1, dtype=torch.int32, device=device))
    with pytest.raises(RuntimeError, match="divisible by the group count"):
        tinyops.awq_dequantize(
            qw, torch.ones(3, 16, dtype=torch.float32, device=device),
            torch.zeros(3, 2, dtype=torch.int32, device=device),
        )
    with pytest.raises(RuntimeError, match="scales must be float32, float16 or bfloat16"):
        tinyops.awq_dequantize(qw, sc.to(torch.int32), qz)
    if CUDA_AVAILABLE:
        other = "cuda:0" if device == "cpu" else "cpu"
        with pytest.raises(RuntimeError, match="same device"):
            tinyops.awq_dequantize(
                qw, sc, torch.zeros(2, 2, dtype=torch.int32, device=other)
            )


@pytest.mark.parametrize("device", DEVICES)
def test_quantize_awq_weight_validation(device):
    w = torch.randn(16, 32, device=device)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.quantize_awq_weight(w.to(torch.int32), 16)
    with pytest.raises(RuntimeError, match="must be 2-D"):
        tinyops.quantize_awq_weight(w.reshape(-1), 16)
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.quantize_awq_weight(w.t(), 16)
    with pytest.raises(RuntimeError, match="group_size must be positive"):
        tinyops.quantize_awq_weight(w, 0)
    with pytest.raises(RuntimeError, match="multiple of 8"):
        tinyops.quantize_awq_weight(torch.randn(10, 32, device=device), 16)
    with pytest.raises(RuntimeError, match="divisible by group_size"):
        tinyops.quantize_awq_weight(w, 12)


# ---------------------------------------------------------------------------
# quantize_per_token_group_int8
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("group_size", [32, 64, 128], ids=str)
def test_quantize_per_token_group_int8(device, dtype, group_size):
    torch.manual_seed(3)
    x = (torch.randn(17, 256, dtype=torch.float32, device=device) * 3.0).to(dtype)
    x_before = x.clone()

    q, scale = tinyops.quantize_per_token_group_int8(x, group_size)
    q_ref, scale_ref = _ref_quantize_group(x, group_size)
    assert q.shape == x.shape and q.dtype == torch.int8 and q.device == x.device
    assert scale.shape == (17, 256 // group_size)
    assert scale.dtype == torch.float32 and scale.device == x.device
    assert q.is_contiguous() and scale.is_contiguous()
    torch.testing.assert_close(scale, scale_ref, rtol=0, atol=0)
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_quantize_per_token_group_int8_zero_and_extreme(device):
    x = torch.zeros(3, 128, dtype=torch.float32, device=device)
    x[1, 5] = 2.0
    x[1, 64 + 7] = -1.0
    x[2, 0] = 1e-30
    q, scale = tinyops.quantize_per_token_group_int8(x, 64)
    q_ref, scale_ref = _ref_quantize_group(x, 64)
    torch.testing.assert_close(scale, scale_ref, rtol=0, atol=0)
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)
    # Zero groups.
    assert torch.all(q[0] == 0) and torch.all(scale[0] == 0)
    assert scale[1, 0].item() == pytest.approx(2.0 / 127.0)
    assert q[1, 5].item() == 127
    assert q[1, 64 + 7].item() == -127
    assert scale[2, 1].item() == 0.0 and torch.all(q[2, 64:] == 0)


@pytest.mark.parametrize("device", DEVICES)
def test_quantize_per_token_group_int8_empty_and_validation(device):
    x = torch.empty(0, 128, dtype=torch.float32, device=device)
    q, scale = tinyops.quantize_per_token_group_int8(x, 64)
    assert q.shape == (0, 128) and scale.shape == (0, 2)

    x0 = torch.empty(4, 0, dtype=torch.float32, device=device)
    q0, scale0 = tinyops.quantize_per_token_group_int8(x0, 64)
    assert q0.shape == (4, 0) and scale0.shape == (4, 0)

    x = torch.randn(4, 128, device=device)
    with pytest.raises(RuntimeError, match="must be 2-D"):
        tinyops.quantize_per_token_group_int8(x.reshape(2, 2, 128), 64)
    with pytest.raises(RuntimeError, match="group_size must be positive"):
        tinyops.quantize_per_token_group_int8(x, 0)
    with pytest.raises(RuntimeError, match="divisible by group_size"):
        tinyops.quantize_per_token_group_int8(x, 48)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        tinyops.quantize_per_token_group_int8(x.to(torch.int32), 64)
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.quantize_per_token_group_int8(x.t(), 64)


# ---------------------------------------------------------------------------
# namespace / stream / CUDA Graph
# ---------------------------------------------------------------------------
def test_torch_ops_namespace():
    x = torch.randint(0, 16, (4, 16), dtype=torch.int8)
    packed = torch.ops.tinyops.pack_int4(x)
    torch.testing.assert_close(packed, _ref_pack(x), rtol=0, atol=0)
    torch.testing.assert_close(torch.ops.tinyops.unpack_int4(packed), x, rtol=0, atol=0)

    w = torch.randn(16, 32)
    qw, sc, qz = torch.ops.tinyops.quantize_awq_weight(w, 16, False)
    qw_ref, sc_ref, qz_ref = _ref_awq_quant(w, 16, False)
    torch.testing.assert_close(qw, qw_ref, rtol=0, atol=0)
    torch.testing.assert_close(sc, sc_ref, rtol=0, atol=0)
    torch.testing.assert_close(qz, qz_ref, rtol=0, atol=0)
    out = torch.ops.tinyops.awq_dequantize(qw, sc, qz)
    torch.testing.assert_close(out, _ref_awq_dequant(qw, sc, qz), rtol=0, atol=0)

    xf = torch.randn(4, 64)
    q, s = torch.ops.tinyops.quantize_per_token_group_int8(xf, 32)
    q_ref, s_ref = _ref_quantize_group(xf, 32)
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)
    torch.testing.assert_close(s, s_ref, rtol=0, atol=0)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_awq_cuda_graph_capture_replay(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(4)
    static_w = (torch.randn(64, 128, dtype=torch.float32, device=device) * 2.0).to(dtype)
    static_x = (torch.randn(32, 128, dtype=torch.float32, device=device) * 2.0).to(dtype)
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            qw, sc, qz = tinyops.quantize_awq_weight(static_w, 64)
            _ = tinyops.awq_dequantize(qw, sc, qz)
            _ = tinyops.quantize_per_token_group_int8(static_x, 64)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_qw, g_sc, g_qz = tinyops.quantize_awq_weight(static_w, 64)
        g_deq = tinyops.awq_dequantize(g_qw, g_sc, g_qz)
        g_q, g_s = tinyops.quantize_per_token_group_int8(static_x, 64)

    for seed in (1, 2):
        torch.manual_seed(seed)
        static_w.copy_((torch.randn(64, 128, dtype=torch.float32, device=device) * 2.0).to(dtype))
        static_x.copy_((torch.randn(32, 128, dtype=torch.float32, device=device) * 2.0).to(dtype))
        graph.replay()
        qw_ref, sc_ref, qz_ref = _ref_awq_quant(static_w, 64, False)
        torch.testing.assert_close(g_qw, qw_ref, rtol=0, atol=0)
        torch.testing.assert_close(g_sc, sc_ref, rtol=0, atol=0)
        torch.testing.assert_close(g_qz, qz_ref, rtol=0, atol=0)
        torch.testing.assert_close(g_deq, _ref_awq_dequant(g_qw, g_sc, g_qz), rtol=0, atol=0)
        q_ref, s_ref = _ref_quantize_group(static_x, 64)
        torch.testing.assert_close(g_q, q_ref, rtol=0, atol=0)
        torch.testing.assert_close(g_s, s_ref, rtol=0, atol=0)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_awq_non_default_stream(dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(5)
    w = (torch.randn(64, 256, dtype=torch.float32, device=device) * 2.0).to(dtype)
    x = (torch.randn(33, 256, dtype=torch.float32, device=device) * 2.0).to(dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        qw, sc, qz = tinyops.quantize_awq_weight(w, 64, stream=stream)
        deq = tinyops.awq_dequantize(qw, sc, qz, stream=stream)
        q, s = tinyops.quantize_per_token_group_int8(x, 64, stream=stream)
    stream.synchronize()

    qw_ref, sc_ref, qz_ref = _ref_awq_quant(w, 64, False)
    torch.testing.assert_close(qw, qw_ref, rtol=0, atol=0)
    torch.testing.assert_close(sc, sc_ref, rtol=0, atol=0)
    torch.testing.assert_close(qz, qz_ref, rtol=0, atol=0)
    torch.testing.assert_close(deq, _ref_awq_dequant(qw, sc, qz), rtol=0, atol=0)
    q_ref, s_ref = _ref_quantize_group(x, 64)
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)
    torch.testing.assert_close(s, s_ref, rtol=0, atol=0)
