"""Tests for the explicit ``stream=`` argument on all Python op wrappers."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


# --------------------------------------------------------------------------- #
# Per-op case builders: each returns ``run(stream)`` which builds fresh inputs
# (with a fixed seed) and invokes the op with ``stream=stream``.
# --------------------------------------------------------------------------- #
def _case_adarmsnorm(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(4, 8, 16, device=device, dtype=torch.bfloat16)
        mod = torch.randn(4, 48, device=device, dtype=torch.bfloat16)
        return tinyops.adarmsnorm(x, mod, 1e-6, stream=stream)
    return run


def _case_apply_rope(device):
    def run(stream):
        torch.manual_seed(0)
        q = torch.randn(4, 2, 8, device=device, dtype=torch.bfloat16)
        k = torch.randn(4, 2, 8, device=device, dtype=torch.bfloat16)
        c = torch.randn(4, 4, device=device, dtype=torch.float32)
        cos = torch.cat([c, c], dim=-1)
        sin = torch.cat([c, c], dim=-1)
        return tinyops.apply_rope(q, k, cos, sin, stream=stream)
    return run


def _case_attention_decode(device):
    def run(stream):
        torch.manual_seed(0)
        q = torch.randn(1, 4, 64, device=device, dtype=torch.bfloat16)
        kc = torch.randn(4, 2, 8, 64, device=device, dtype=torch.bfloat16)
        vc = torch.randn(4, 2, 8, 64, device=device, dtype=torch.bfloat16)
        bt = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
        seq = torch.tensor([12], device=device, dtype=torch.int32)
        return tinyops.attention_decode(q, kc, vc, bt, seq, stream=stream)
    return run


def _case_attention_gdn(device):
    def run(stream):
        torch.manual_seed(0)
        q = torch.randn(1, 4, 2, 8, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 4, 2, 8, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 4, 4, 8, device=device, dtype=torch.bfloat16)
        a = torch.randn(1, 4, 4, device=device, dtype=torch.bfloat16)
        b = torch.randn(1, 4, 4, device=device, dtype=torch.bfloat16)
        a_log = torch.randn(4, device=device, dtype=torch.float32)
        dt_bias = torch.randn(4, device=device, dtype=torch.bfloat16)
        return tinyops.attention_gdn(q, k, v, a, b, a_log, dt_bias, stream=stream)
    return run


def _case_attention_prefill(device):
    def run(stream):
        torch.manual_seed(0)
        q = torch.randn(1, 4, 8, 32, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 2, 8, 32, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 2, 8, 32, device=device, dtype=torch.bfloat16)
        return tinyops.attention_prefill(q, k, v, stream=stream)
    return run


def _case_bilinear_pos_embed(device):
    def run(stream):
        torch.manual_seed(0)
        pos = torch.randn(16, 32, device=device, dtype=torch.bfloat16)
        idx = torch.randint(0, 16, (4, 5), device=device)
        w = torch.rand(4, 5, device=device)
        return tinyops.bilinear_pos_embed(pos, idx, w, stream=stream)
    return run


def _case_causal_conv(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(2, 6, 8, device=device, dtype=torch.bfloat16)
        weight = torch.randn(8, 1, 4, device=device, dtype=torch.bfloat16)
        return tinyops.causal_conv(x, weight, (2, 2, 4), stream=stream)
    return run


def _case_causal_conv_decode(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(2, 16, device=device, dtype=torch.bfloat16)
        state = torch.zeros(2, 16, 3, device=device, dtype=torch.bfloat16)
        weight = torch.randn(16, 1, 4, device=device, dtype=torch.bfloat16)
        return tinyops.causal_conv_decode(x, state, weight, (4, 4, 8), stream=stream)
    return run


def _case_causal_conv_ragged(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(6, 16, device=device, dtype=torch.bfloat16)
        weight = torch.randn(16, 1, 4, device=device, dtype=torch.bfloat16)
        cu = torch.tensor([0, 2, 6], device=device, dtype=torch.int32)
        return tinyops.causal_conv(x, weight, (4, 4, 8), stream=stream, cu_seqlens=cu)
    return run


def _case_deepstack_add(device):
    def run(stream):
        torch.manual_seed(0)
        hidden = torch.randn(2, 4, 16, device=device, dtype=torch.bfloat16)
        mask = torch.tensor(
            [[True, False, True, False], [False, True, False, False]], device=device
        )
        visual = torch.randn(3, 16, device=device, dtype=torch.bfloat16)
        return tinyops.deepstack_add(hidden, mask, visual, inplace=True, stream=stream)
    return run


def _case_embedding(device):
    def run(stream):
        torch.manual_seed(0)
        weight = torch.randn(32, 16, device=device, dtype=torch.bfloat16)
        indices = torch.randint(0, 32, (2, 5), device=device)
        return tinyops.embedding(weight, indices, stream=stream)
    return run


def _case_gated_activation(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
        return tinyops.gated_activation(x, "gelu", stream=stream)
    return run


def _case_gated_residual(device):
    def run(stream):
        torch.manual_seed(0)
        residual = torch.randn(2, 4, 8, device=device, dtype=torch.bfloat16)
        out = torch.randn(2, 4, 8, device=device, dtype=torch.bfloat16)
        gate = torch.randn(2, 1, 8, device=device, dtype=torch.bfloat16)
        return tinyops.gated_residual(residual, out, gate, stream=stream)
    return run


def _case_gelu(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
        return tinyops.gelu(x, stream=stream)
    return run


def _case_gelu_tanh(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
        return tinyops.gelu_tanh(x, stream=stream)
    return run


def _case_gemma_rmsnorm(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
        weight = torch.randn(64, device=device, dtype=torch.bfloat16)
        return tinyops.gemma_rmsnorm(x, weight, 1e-6, stream=stream)
    return run


def _case_l2_norm(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(4, 8, 16, device=device, dtype=torch.bfloat16)
        return tinyops.l2_norm(x, 1e-6, stream=stream)
    return run


def _case_layernorm(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
        weight = torch.randn(64, device=device, dtype=torch.bfloat16)
        bias = torch.randn(64, device=device, dtype=torch.bfloat16)
        return tinyops.layernorm(x, weight, bias, 1e-5, stream=stream)
    return run


def _case_linear(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
        weight = torch.randn(16, 32, device=device, dtype=torch.bfloat16)
        bias = torch.randn(16, device=device, dtype=torch.bfloat16)
        return tinyops.linear(x, weight, bias, stream=stream)
    return run


def _case_flow_update(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
        v = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
        return tinyops.flow_update(x, v, 0.1, stream=stream)
    return run


def _case_masked_embedding_lookup(device):
    def run(stream):
        torch.manual_seed(0)
        weight = torch.randn(32, 16, device=device, dtype=torch.bfloat16)
        indices = torch.randint(0, 32, (2, 5), device=device)
        mask = torch.tensor(
            [[True, False, True, False, False], [False, True, False, False, True]], device=device
        )
        source = torch.randn(4, 16, device=device, dtype=torch.bfloat16)
        return tinyops.masked_embedding_lookup(weight, indices, mask, source, stream=stream)
    return run


def _case_masked_scatter(device):
    def run(stream):
        torch.manual_seed(0)
        inp = torch.randn(2, 4, 16, device=device, dtype=torch.bfloat16)
        mask = torch.tensor(
            [[True, False, True, False], [False, True, False, False]], device=device
        )
        source = torch.randn(3, 16, device=device, dtype=torch.bfloat16)
        return tinyops.masked_scatter(inp, mask, source, stream=stream)
    return run


def _case_topk_softmax(device):
    def run(stream):
        torch.manual_seed(0)
        logits = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
        return tinyops.topk_softmax(logits, 4, stream=stream)
    return run


def _case_shared_expert_gate(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
        weight = torch.randn(64, device=device, dtype=torch.bfloat16)
        out = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
        return tinyops.shared_expert_gate(x, weight, out, stream=stream)
    return run


def _case_moe_permute(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(4, 16, device=device, dtype=torch.bfloat16)
        sorted_ids = torch.tensor([5, 0, 12, 3, 8, 11], dtype=torch.int32, device=device)
        return tinyops.moe_permute(x, sorted_ids, 3, stream=stream)
    return run


def _case_grouped_gemm(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(32, 16, device=device, dtype=torch.bfloat16)
        weight = torch.randn(3, 24, 16, device=device, dtype=torch.bfloat16)
        expert_ids = torch.tensor([0, 2, 1, 0], dtype=torch.int32, device=device)
        return tinyops.grouped_gemm(x, weight, expert_ids, 8, stream=stream)
    return run


def _case_grouped_gemm_w8a8(device):
    def run(stream):
        torch.manual_seed(0)
        x_q = torch.randint(-127, 128, (32, 32), dtype=torch.int8, device=device)
        x_scale = torch.rand(32, device=device) * 0.02 + 0.001
        w_q = torch.randint(-127, 128, (2, 24, 32), dtype=torch.int8, device=device)
        w_scale = torch.rand(2, 24, device=device) * 0.02 + 0.001
        expert_ids = torch.tensor([0, 1], dtype=torch.int32, device=device)
        return tinyops.grouped_gemm_w8a8(
            x_q, x_scale, w_q, w_scale, expert_ids, 16, stream=stream
        )
    return run


def _case_grouped_gemm_w4a8(device):
    def run(stream):
        torch.manual_seed(0)
        x = (torch.randn(32, 64, device=device) * 0.5).to(torch.bfloat16)
        w = (torch.randn(16, 64, device=device) * 0.5).to(torch.bfloat16)
        qw, sc, qz = tinyops.quantize_awq_weight(w, 32)
        x_q, x_scale = tinyops.quantize_per_token_group_int8(x, 32)
        qweight = torch.stack([qw, qw.flip(1).contiguous()], dim=0).contiguous()
        w_scales = torch.stack([sc.float().contiguous(), sc.float().contiguous()], dim=0)
        w_qzeros = torch.stack([qz, qz], dim=0).contiguous()
        expert_ids = torch.tensor([1, 0], dtype=torch.int32, device=device)
        return tinyops.grouped_gemm_w4a8(
            x_q, x_scale, qweight, w_scales, w_qzeros, expert_ids, 16, stream=stream
        )
    return run


def _case_moe_topk_sum(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(4, 3, 16, device=device, dtype=torch.bfloat16)
        weights = torch.rand(4, 3, device=device)
        return tinyops.moe_topk_sum(x, weights, stream=stream)
    return run


def _case_mrope_cos_sin(device):
    def run(stream):
        torch.manual_seed(0)
        pos = torch.randint(0, 32, (3, 1, 8), device=device)
        inv = 1.0 / (10000 ** (torch.arange(0, 16, 2, device=device, dtype=torch.float32) / 16))
        return tinyops.mrope_cos_sin(pos, inv, (4, 2, 2), 1.0, stream=stream)
    return run


def _case_patch_embed(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(8, 12, device=device, dtype=torch.bfloat16)
        weight = torch.randn(16, 12, device=device, dtype=torch.bfloat16)
        bias = torch.randn(16, device=device, dtype=torch.bfloat16)
        return tinyops.patch_embed(x, weight, bias, stream=stream)
    return run


def _case_rmsnorm(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
        weight = torch.randn(64, device=device, dtype=torch.bfloat16)
        return tinyops.rmsnorm(x, weight, 1e-5, stream=stream)
    return run


def _case_rmsnorm_silu_mul(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
        gate = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
        weight = torch.randn(64, device=device, dtype=torch.bfloat16)
        return tinyops.rmsnorm_silu_mul(x, gate, weight, 1e-6, stream=stream)
    return run


def _case_sigmoid_gate_mul(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
        gate = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
        return tinyops.sigmoid_gate_mul(x, gate, stream=stream)
    return run


def _case_sinusoidal_time_embed(device):
    def run(stream):
        torch.manual_seed(0)
        time = torch.rand(4, device=device, dtype=torch.bfloat16)
        return tinyops.sinusoidal_time_embed(time, 32, stream=stream)
    return run


def _case_silu(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
        return tinyops.silu(x, stream=stream)
    return run


def _case_silu_and_mul(device):
    def run(stream):
        torch.manual_seed(0)
        gate = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
        up = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
        return tinyops.silu_and_mul(gate, up, stream=stream)
    return run


def _case_cu_seqlens_from_grid(device):
    def run(stream):
        grid = torch.tensor([[1, 2, 2], [2, 2, 3]], dtype=torch.int32, device=device)
        return tinyops.cu_seqlens_from_grid(grid, stream=stream)
    return run


def _case_pack_rows(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(2, 6, 16, device=device, dtype=torch.bfloat16)
        mask = torch.tensor(
            [[False, True, True, False, True, False], [True, False, True, True, False, False]],
            device=device,
        )
        return tinyops.pack_rows(x, mask, stream=stream)
    return run


def _case_unpad(device):
    def run(stream):
        torch.manual_seed(0)
        packed = torch.randn(5, 16, device=device, dtype=torch.bfloat16)
        index = torch.tensor([1, 2, 4, 6, 9], device=device)
        return tinyops.unpad(packed, index, (2, 6), stream=stream)
    return run


def _case_vision_rope_cos_sin(device):
    def run(stream):
        torch.manual_seed(0)
        pos = torch.randint(0, 12, (8, 2), device=device)
        inv = 1.0 / (10000 ** (torch.arange(0, 36, 2, device=device, dtype=torch.float32) / 36))
        return tinyops.vision_rope_cos_sin(pos, inv, stream=stream)
    return run


CASES = {
    "adarmsnorm": _case_adarmsnorm,
    "apply_rope": _case_apply_rope,
    "attention_decode": _case_attention_decode,
    "attention_gdn": _case_attention_gdn,
    "attention_prefill": _case_attention_prefill,
    "bilinear_pos_embed": _case_bilinear_pos_embed,
    "causal_conv": _case_causal_conv,
    "causal_conv_decode": _case_causal_conv_decode,
    "causal_conv_ragged": _case_causal_conv_ragged,
    "cu_seqlens_from_grid": _case_cu_seqlens_from_grid,
    "deepstack_add": _case_deepstack_add,
    "embedding": _case_embedding,
    "flow_update": _case_flow_update,
    "gated_activation": _case_gated_activation,
    "gated_residual": _case_gated_residual,
    "gelu": _case_gelu,
    "gelu_tanh": _case_gelu_tanh,
    "gemma_rmsnorm": _case_gemma_rmsnorm,
    "l2_norm": _case_l2_norm,
    "layernorm": _case_layernorm,
    "linear": _case_linear,
    "masked_embedding_lookup": _case_masked_embedding_lookup,
    "masked_scatter": _case_masked_scatter,
    "moe_permute": _case_moe_permute,
    "moe_topk_sum": _case_moe_topk_sum,
    "grouped_gemm": _case_grouped_gemm,
    "grouped_gemm_w4a8": _case_grouped_gemm_w4a8,
    "grouped_gemm_w8a8": _case_grouped_gemm_w8a8,
    "mrope_cos_sin": _case_mrope_cos_sin,
    "pack_rows": _case_pack_rows,
    "patch_embed": _case_patch_embed,
    "rmsnorm": _case_rmsnorm,
    "rmsnorm_silu_mul": _case_rmsnorm_silu_mul,
    "shared_expert_gate": _case_shared_expert_gate,
    "sigmoid_gate_mul": _case_sigmoid_gate_mul,
    "silu": _case_silu,
    "sinusoidal_time_embed": _case_sinusoidal_time_embed,
    "silu_and_mul": _case_silu_and_mul,
    "topk_softmax": _case_topk_softmax,
    "unpad": _case_unpad,
    "vision_rope_cos_sin": _case_vision_rope_cos_sin,
}


def _assert_same(a, b):
    if isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_same(x, y)
    elif a is None:
        assert b is None
    else:
        assert a.shape == b.shape and a.dtype == b.dtype
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("name", sorted(CASES))
def test_explicit_stream_matches_default(name):
    device = torch.device("cuda:0")
    run = CASES[name](device)
    default_stream = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device=device)
    torch.cuda.synchronize()

    ref = run(None)
    torch.cuda.synchronize()
    # Create the inputs on ``side`` so they are ordered before the op without
    # any host synchronization, then pass ``stream=side`` explicitly.
    with torch.cuda.stream(side):
        out = run(side)
    # The explicit stream must not leak into the caller's current stream.
    assert torch.cuda.current_stream(device) == default_stream
    side.synchronize()
    torch.cuda.synchronize()
    _assert_same(out, ref)


def test_explicit_stream_is_really_used():
    """Timing events recorded on the given stream must bracket the kernel."""
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    x = torch.randn(4096, 2048, device=device, dtype=torch.float16)
    weight = torch.randn(2048, 2048, device=device, dtype=torch.float16)
    side = torch.cuda.Stream(device=device)
    torch.cuda.synchronize()

    # Warm up lazy loading / CUTLASS init.
    _ = tinyops.linear(x, weight, stream=side)
    side.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record(side)
    _ = tinyops.linear(x, weight, stream=side)
    end.record(side)
    torch.cuda.synchronize()
    with_kernel = start.elapsed_time(end)

    start.record(side)
    end.record(side)
    torch.cuda.synchronize()
    empty = start.elapsed_time(end)

    assert with_kernel > 0.05, f"kernel not enqueued on stream: {with_kernel} ms"
    assert with_kernel > empty * 5, (with_kernel, empty)


@pytest.mark.parametrize("name", ["silu", "linear", "attention_decode"])
def test_invalid_stream_raises(name):
    device = torch.device("cuda:0")
    run = CASES[name](device)
    with pytest.raises(TypeError, match="torch.cuda.Stream"):
        run(123)
    with pytest.raises(TypeError, match="torch.cuda.Stream"):
        run(torch.cuda.current_stream(device).cuda_stream)


def test_stream_kwarg_is_keyword_only():
    device = torch.device("cuda:0")
    x = torch.randn(4, 8, device=device)
    side = torch.cuda.Stream(device=device)
    with pytest.raises(TypeError):
        tinyops.silu(x, side)  # positional stream is rejected
