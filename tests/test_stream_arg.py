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


def _case_attention_decode_sink(device):
    def run(stream):
        torch.manual_seed(0)
        q = torch.randn(1, 4, 64, device=device, dtype=torch.bfloat16)
        kc = torch.randn(4, 2, 8, 64, device=device, dtype=torch.bfloat16)
        vc = torch.randn(4, 2, 8, 64, device=device, dtype=torch.bfloat16)
        bt = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
        seq = torch.tensor([12], device=device, dtype=torch.int32)
        sink = torch.randn(4, device=device, dtype=torch.float32)
        return tinyops.attention_decode(q, kc, vc, bt, seq, sink=sink, stream=stream)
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


def _case_attention_prefill_sink(device):
    def run(stream):
        torch.manual_seed(0)
        q = torch.randn(1, 4, 8, 32, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 2, 8, 32, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 2, 8, 32, device=device, dtype=torch.bfloat16)
        sink = torch.randn(4, device=device, dtype=torch.float32)
        return tinyops.attention_prefill(q, k, v, sink=sink, stream=stream)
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


def _case_gelu_and_mul(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
        return tinyops.gelu_and_mul(x, stream=stream)
    return run


def _case_gelu_tanh_and_mul(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
        return tinyops.gelu_tanh_and_mul(x, stream=stream)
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


def _case_grouped_gemma_rmsnorm(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(8, 256, device=device, dtype=torch.bfloat16)
        weight = torch.randn(256, device=device, dtype=torch.bfloat16)
        return tinyops.grouped_gemma_rmsnorm(x, weight, 64, 1e-6, stream=stream)
    return run


def _case_hc_mix(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
        w_down = (torch.randn(16, 64, device=device) * 0.1).to(torch.bfloat16)
        w_up = (torch.randn(64, 16, device=device) * 0.1).to(torch.bfloat16)
        return tinyops.hc_mix(x, w_down, w_up, 4, stream=stream)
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


def _case_moe_fused_gate(device):
    def run(stream):
        torch.manual_seed(0)
        scores = torch.randn(8, 16, device=device, dtype=torch.bfloat16)
        bias = torch.randn(16, device=device, dtype=torch.float32) * 0.1
        return tinyops.moe_fused_gate(
            scores, 4, bias=bias, scoring_func="sigmoid", num_expert_group=4, topk_group=2,
            stream=stream,
        )
    return run


def _case_router_gemv(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(4, 64, device=device, dtype=torch.bfloat16)
        w = torch.randn(32, 64, device=device, dtype=torch.bfloat16)
        return tinyops.router_gemv(x, w, stream=stream)
    return run


def _case_moe_permute_quant(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(4, 64, device=device, dtype=torch.bfloat16)
        ids = torch.tensor([5, 0, 12, 3, 8, 11, -1, 16], dtype=torch.int32, device=device)
        return tinyops.moe_permute_quant(x, ids, 3, group_size=32, stream=stream)
    return run


def _case_grouped_gemm_w4a16(device):
    def run(stream):
        torch.manual_seed(0)
        x = (torch.randn(32, 64, device=device) * 0.5).to(torch.bfloat16)
        w = (torch.randn(16, 64, device=device) * 0.5).to(torch.bfloat16)
        qw, sc, qz = tinyops.quantize_awq_weight(w, 32)
        qweight = torch.stack([qw, qw.flip(1).contiguous()], dim=0).contiguous()
        scales = torch.stack([sc, sc], dim=0).contiguous()
        qzeros = torch.stack([qz, qz], dim=0).contiguous()
        expert_ids = torch.tensor([1, 0], dtype=torch.int32, device=device)
        return tinyops.grouped_gemm_w4a16(
            x, qweight, scales, qzeros, expert_ids, 16, stream=stream
        )
    return run


def _case_fused_experts(device):
    def run(stream):
        torch.manual_seed(0)
        hidden = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
        w13 = torch.randn(4, 32, 32, device=device, dtype=torch.bfloat16) * 0.2
        w2 = torch.randn(4, 32, 16, device=device, dtype=torch.bfloat16) * 0.2
        weights, ids = tinyops.topk_softmax(torch.randn(8, 4, device=device), 2)
        return tinyops.fused_experts(hidden, w13, w2, weights, ids, block_m=8, stream=stream)
    return run


def _case_hc_combine(device):
    def run(stream):
        torch.manual_seed(0)
        hc, hs, rows = 4, 16, 8
        block = torch.randn(rows, hs, device=device, dtype=torch.bfloat16)
        residual = torch.randn(rows, hc * hs, device=device, dtype=torch.bfloat16)
        normed = torch.randn(rows, hc * hs, device=device, dtype=torch.bfloat16)
        inject = torch.randn(hc, hc * hs, device=device, dtype=torch.bfloat16) * 0.1
        return tinyops.hc_combine(block, residual, normed, inject, hc, stream=stream)
    return run


def _case_hc_combine_norm(device):
    def run(stream):
        torch.manual_seed(0)
        hc, hs, rows = 4, 16, 8
        block = torch.randn(rows, hs, device=device, dtype=torch.bfloat16)
        residual = torch.randn(rows, hc * hs, device=device, dtype=torch.bfloat16)
        normed = torch.randn(rows, hc * hs, device=device, dtype=torch.bfloat16)
        inject = torch.randn(hc, hc * hs, device=device, dtype=torch.bfloat16) * 0.1
        weight = torch.randn(hc * hs, device=device, dtype=torch.bfloat16) * 0.1
        return tinyops.hc_combine_norm(
            block, residual, normed, inject, weight, hc, 1e-6, stream=stream
        )
    return run


def _case_fused_hc_head(device):
    def run(stream):
        torch.manual_seed(0)
        hc, hs, rows = 4, 16, 8
        x = torch.randn(rows, hc, hs, device=device, dtype=torch.bfloat16)
        hc_fn = torch.randn(hc, hc * hs, device=device, dtype=torch.float32) * 0.05
        hc_scale = torch.tensor([0.5], device=device, dtype=torch.float32)
        hc_base = torch.randn(hc, device=device, dtype=torch.float32) * 0.1
        return tinyops.fused_hc_head(
            x, hc_fn, hc_scale, hc_base, 1e-6, 0.0, stream=stream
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


def _case_qwen4_ngram_hash(device):
    def run(stream):
        torch.manual_seed(0)
        contexts = torch.randint(0, 151936, (32, 3), dtype=torch.int64, device=device)
        mult = torch.tensor(
            [0x1A2B3C4D5E6F7789, 0x2B3C4D5E6F778899, 0x3C4D5E6F778899AB],
            dtype=torch.int64,
            device=device,
        )
        vocab = torch.full((16,), 20_000_000, dtype=torch.int64, device=device)
        offsets = torch.arange(16, dtype=torch.int64, device=device) * 20_000_000
        return tinyops.qwen4_ngram_hash(contexts, mult, vocab, offsets, 151645, stream=stream)
    return run


def _case_causal_conv_dilated(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(2, 6, 8, device=device, dtype=torch.bfloat16)
        weight = torch.randn(8, 1, 4, device=device, dtype=torch.bfloat16)
        return tinyops.causal_conv(x, weight, (2, 2, 4), dilation=3, stream=stream)
    return run


def _case_causal_conv_decode_dilated(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(2, 16, device=device, dtype=torch.bfloat16)
        state = torch.zeros(2, 16, 9, device=device, dtype=torch.bfloat16)
        weight = torch.randn(16, 1, 4, device=device, dtype=torch.bfloat16)
        return tinyops.causal_conv_decode(x, state, weight, (4, 4, 8), dilation=3, stream=stream)
    return run


def _case_qwen4_gate_value(device):
    def run(stream):
        torch.manual_seed(0)
        gate = torch.randn(8, 4, 1, device=device, dtype=torch.bfloat16)
        value = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
        return tinyops.qwen4_gate_value(gate, value, stream=stream)
    return run


def _case_qwen4_gate_reduce(device):
    def run(stream):
        torch.manual_seed(0)
        key = torch.randn(8, 4, 64, device=device, dtype=torch.bfloat16)
        query = torch.randn(8, 4, 64, device=device, dtype=torch.bfloat16)
        value = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
        return tinyops.qwen4_gate_reduce(key, query, value, stream=stream)
    return run


def _case_ngram_embedding_gather(device):
    def run(stream):
        torch.manual_seed(0)
        weight = torch.randn(64, 16, device=device, dtype=torch.bfloat16)
        ids = torch.randint(-2, 66, (16, 16), dtype=torch.int64, device=device)
        return tinyops.ngram_embedding_gather(weight, ids, 4, 60, 0.5, stream=stream)
    return run


def _case_ngram_embedding_gather_fp8(device):
    def run(stream):
        torch.manual_seed(0)
        weight = (torch.randn(64, 16, device=device) * 0.5).to(torch.float8_e4m3fn)
        ids = torch.randint(-2, 66, (16, 16), dtype=torch.int64, device=device)
        return tinyops.ngram_embedding_gather(weight, ids, 4, 60, 0.5, stream=stream)
    return run


def _case_ngram_embedding_gather_host_pinned(device):
    def run(stream):
        torch.manual_seed(0)
        weight = torch.randn(64, 16, dtype=torch.bfloat16).pin_memory()
        ids = torch.randint(-2, 66, (16, 16), dtype=torch.int64, device=device)
        return tinyops.ngram_embedding_gather(weight, ids, 4, 60, 0.5, stream=stream)
    return run


def _case_ngram_embedding_gather_host_pageable(device):
    def run(stream):
        torch.manual_seed(0)
        weight = torch.randn(64, 16, dtype=torch.bfloat16)
        ids = torch.randint(-2, 66, (16, 16), dtype=torch.int64, device=device)
        return tinyops.ngram_embedding_gather(weight, ids, 4, 60, 0.5, stream=stream)
    return run


def _case_short_conv_state(device):
    def run(stream):
        torch.manual_seed(0)
        state = torch.randn(4, 16, 9, device=device, dtype=torch.bfloat16)
        state[0].zero_()
        indices = torch.tensor([1, 2], dtype=torch.int64, device=device)
        x = torch.randn(2, 16, device=device, dtype=torch.bfloat16)
        return tinyops.short_conv_state(state, indices, x, stream=stream)
    return run


def _case_short_conv_varlen(device):
    def run(stream):
        torch.manual_seed(0)
        state = torch.randn(4, 16, 9, device=device, dtype=torch.bfloat16)
        state[0].zero_()
        weight = torch.randn(16, 1, 4, device=device, dtype=torch.bfloat16)
        x = torch.randn(5, 16, device=device, dtype=torch.bfloat16)
        si = torch.tensor([1, 2], dtype=torch.int64, device=device)
        cu = torch.tensor([0, 2, 5], dtype=torch.int64, device=device)
        req = torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64, device=device)
        off = torch.tensor([0, 1, 0, 1, 2], dtype=torch.int64, device=device)
        return tinyops.short_conv_varlen(x, weight, state, si, cu, req, off, 3, stream=stream)
    return run


def _case_short_conv_verify(device):
    def run(stream):
        torch.manual_seed(0)
        state = torch.randn(4, 16, 9, device=device, dtype=torch.bfloat16)
        state[0].zero_()
        weight = torch.randn(16, 1, 4, device=device, dtype=torch.bfloat16)
        x = torch.randn(6, 16, device=device, dtype=torch.bfloat16)
        residual = torch.randn(6, 16, device=device, dtype=torch.bfloat16)
        si = torch.tensor([1, 2], dtype=torch.int64, device=device)
        valid = torch.tensor([True, False, True, True, False, True], device=device)
        inter = torch.zeros(3, 3, 16, 9, device=device, dtype=torch.bfloat16)
        return tinyops.short_conv_verify(
            x, residual, weight, state, si, valid, 3, 3, intermediate=inter, stream=stream
        )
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


def _case_qsa_index_q_norm_rope_store(device):
    def run(stream):
        torch.manual_seed(0)
        tokens, nq, dim, rot = 2, 2, 16, 8
        qk = torch.randn(tokens, (nq + 1) * dim, device=device, dtype=torch.bfloat16)
        pos = torch.arange(tokens, device=device, dtype=torch.int64)
        cs = torch.randn(16, rot, device=device)
        axis = torch.zeros(rot // 2, device=device, dtype=torch.int32)
        w = torch.randn(dim, device=device, dtype=torch.bfloat16)
        loc = torch.arange(tokens, device=device, dtype=torch.int64)
        ks = torch.zeros(4, dim, device=device, dtype=torch.bfloat16)
        rp = torch.zeros(4, 3, device=device, dtype=torch.int64)
        return tinyops.qsa_index_q_norm_rope_store(
            qk, pos, cs, axis, w, loc, ks, rp, nq, rot, stream=stream
        )
    return run


def _case_qsa_index_k_compress_store(device):
    def run(stream):
        torch.manual_seed(0)
        dim, rot, ratio = 16, 8, 2
        ks = torch.randn(8, dim, device=device, dtype=torch.bfloat16)
        gl = torch.tensor([[0, 1], [2, 3]], device=device, dtype=torch.int64)
        rp = torch.zeros(8, 3, device=device, dtype=torch.int64)
        cs = torch.randn(16, rot, device=device)
        axis = torch.zeros(rot // 2, device=device, dtype=torch.int32)
        w = torch.randn(dim, device=device, dtype=torch.bfloat16)
        wl = torch.tensor([0, 1], device=device, dtype=torch.int64)
        comp = torch.zeros(4, dim, device=device, dtype=torch.bfloat16)
        return tinyops.qsa_index_k_compress_store(
            ks, gl, rp, cs, axis, w, wl, comp, ratio, rot, stream=stream
        )
    return run


def _case_qsa_mqa_logits(device):
    def run(stream):
        torch.manual_seed(0)
        q = torch.randn(2, 2, 16, device=device)
        k = torch.randn(8, 1, 16, device=device)
        rs = torch.tensor([0, 2], device=device, dtype=torch.int32)
        re = torch.tensor([4, 8], device=device, dtype=torch.int32)
        return tinyops.qsa_mqa_logits(q, k, rs, re, stream=stream)
    return run


def _case_qsa_mqa_logits_relative(device):
    def run(stream):
        torch.manual_seed(0)
        q = torch.randn(2, 2, 16, device=device)
        k = torch.randn(8, 1, 16, device=device)
        rs = torch.tensor([0, 2], device=device, dtype=torch.int32)
        re = torch.tensor([4, 8], device=device, dtype=torch.int32)
        return tinyops.qsa_mqa_logits_relative(q, k, rs, re, 4, stream=stream)
    return run


def _case_qsa_mqa_logits_decode(device):
    def run(stream):
        torch.manual_seed(0)
        q = torch.randn(2, 2, 16, device=device)
        kc = torch.randn(4, 4, 1, 16, device=device)
        pt = torch.zeros(2, 2, device=device, dtype=torch.int32)
        cl = torch.tensor([2, 6], device=device, dtype=torch.int32)
        return tinyops.qsa_mqa_logits_decode(q, kc, pt, cl, 8, stream=stream)
    return run


def _case_qsa_topk(device):
    def run(stream):
        torch.manual_seed(0)
        logits = torch.randn(2, 8, device=device)
        rs = torch.tensor([0, 2], device=device, dtype=torch.int32)
        re = torch.tensor([4, 8], device=device, dtype=torch.int32)
        return tinyops.qsa_topk(logits, rs, re, 3, stream=stream)
    return run


def _case_expand_qsa_block_indices(device):
    def run(stream):
        bi = torch.zeros(2, 2, device=device, dtype=torch.int32)
        qp = torch.tensor([1, 3], device=device, dtype=torch.int32)
        sl = torch.tensor([4, 8], device=device, dtype=torch.int32)
        return tinyops.expand_qsa_block_indices(bi, qp, sl, 2, 4, stream=stream)
    return run


def _case_gather_qsa_compressed_keys(device):
    def run(stream):
        torch.manual_seed(0)
        comp = torch.randn(8, 1, 16, device=device)
        table = torch.zeros(2, 4, device=device, dtype=torch.int32)
        cu = torch.tensor([0, 2, 4], device=device, dtype=torch.int32)
        return tinyops.gather_qsa_compressed_keys(comp, table, cu, 4, 2, 2, stream=stream)
    return run


def _case_pack_qsa_prefill_kv(device):
    def run(stream):
        torch.manual_seed(0)
        k = torch.randn(8, 1, 16, device=device, dtype=torch.bfloat16)
        v = torch.randn(8, 1, 16, device=device, dtype=torch.bfloat16)
        r2t = torch.zeros(2, 4, device=device, dtype=torch.int32)
        ri = torch.tensor([0, 1], device=device, dtype=torch.int32)
        cu = torch.tensor([0, 2, 4], device=device, dtype=torch.int32)
        return tinyops.pack_qsa_prefill_kv(k, v, r2t, ri, cu, 4, 2, stream=stream)
    return run


def _case_sparse_gqa_prefill(device):
    def run(stream):
        torch.manual_seed(0)
        q = torch.randn(3, 4, 16, device=device, dtype=torch.bfloat16)
        k = torch.randn(3, 2, 16, device=device, dtype=torch.bfloat16)
        v = torch.randn(3, 2, 16, device=device, dtype=torch.bfloat16)
        idx = torch.tensor([[0, 1], [0, 1], [2, 0]], device=device, dtype=torch.int32)
        cu = torch.tensor([0, 3], device=device, dtype=torch.int32)
        return tinyops.sparse_gqa_prefill(q, k, v, idx, cu, stream=stream)
    return run


def _case_sparse_gqa_decode(device):
    def run(stream):
        torch.manual_seed(0)
        q = torch.randn(2, 4, 16, device=device, dtype=torch.bfloat16)
        kc = torch.randn(8, 2, 16, device=device, dtype=torch.bfloat16)
        vc = torch.randn(8, 2, 16, device=device, dtype=torch.bfloat16)
        r2t = torch.arange(8, device=device, dtype=torch.int32).reshape(2, 4)
        rri = torch.tensor([0, 1], device=device, dtype=torch.int32)
        idx = torch.tensor([[0, 1], [0, 1]], device=device, dtype=torch.int32)
        sl = torch.tensor([2, 2], device=device, dtype=torch.int32)
        return tinyops.sparse_gqa_decode(q, kc, vc, r2t, rri, idx, sl, stream=stream)
    return run


def _case_fake_quant_compressed_kv(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(2, 32, device=device, dtype=torch.bfloat16)
        return tinyops.fake_quant_compressed_kv(x, stream=stream)
    return run


def _case_quantize_compressed_kv_fp4(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(2, 32, device=device, dtype=torch.bfloat16)
        return tinyops.quantize_compressed_kv_fp4(x, stream=stream)
    return run


def _case_dequant_compressed_kv_fp4(device):
    def run(stream):
        codes = torch.zeros(2, 16, device=device, dtype=torch.uint8)
        scales = torch.zeros(2, 2, device=device, dtype=torch.uint8)
        return tinyops.dequant_compressed_kv_fp4(codes, scales, stream=stream)
    return run


def _case_per_token_group_quant_fp8(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(2, 64, device=device, dtype=torch.bfloat16)
        return tinyops.per_token_group_quant_fp8(x, 32, stream=stream)
    return run


def _case_fp8_scaled_mm(device):
    def run(stream):
        torch.manual_seed(0)
        xq = torch.randn(2, 32, device=device).to(torch.float8_e4m3fn)
        wq = torch.randn(4, 32, device=device).to(torch.float8_e4m3fn)
        xs = torch.ones(2, device=device)
        ws = torch.ones(4, device=device)
        return tinyops.fp8_scaled_mm(xq, xs, wq, ws, stream=stream)
    return run


def _case_mxfp8_group_quant(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(2, 64, device=device, dtype=torch.bfloat16)
        return tinyops.mxfp8_group_quant(x, stream=stream)
    return run


def _case_mxfp8_dequantize(device):
    def run(stream):
        torch.manual_seed(0)
        q = torch.randn(2, 64, device=device).to(torch.float8_e4m3fn)
        scale = torch.full((2, 2), 127, device=device, dtype=torch.uint8)
        return tinyops.mxfp8_dequantize(q, scale, stream=stream)
    return run


def _case_fused_qk_gemma_rmsnorm_rope_gate(device):
    def run(stream):
        torch.manual_seed(0)
        tokens, nq, nk, dim, rot = 2, 2, 1, 16, 8
        qg = torch.randn(tokens, nq * 2 * dim, device=device, dtype=torch.bfloat16)
        k = torch.randn(tokens, nk * dim, device=device, dtype=torch.bfloat16)
        qw = torch.randn(dim, device=device, dtype=torch.bfloat16)
        kw = torch.randn(dim, device=device, dtype=torch.bfloat16)
        cs = torch.randn(16, rot, device=device)
        pos = torch.arange(tokens, device=device, dtype=torch.int64)
        return tinyops.fused_qk_gemma_rmsnorm_rope_gate(
            qg, k, qw, kw, cs, pos, 1e-6, nq, nk, dim, rot, stream=stream
        )
    return run


def _case_fused_hc_mix(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(2, 32, device=device, dtype=torch.bfloat16)
        nw = torch.randn(32, device=device, dtype=torch.bfloat16)
        wd = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
        wu = torch.randn(32, 4, device=device, dtype=torch.bfloat16)
        return tinyops.fused_hc_mix(x, nw, wd, wu, 2, stream=stream)
    return run


def _case_rope_norm_store_kv(device):
    def run(stream):
        torch.manual_seed(0)
        tokens, hq, hk, dim, rot = 2, 2, 1, 16, 8
        q = torch.randn(tokens, hq, dim, device=device, dtype=torch.bfloat16)
        k = torch.randn(tokens, hk, dim, device=device, dtype=torch.bfloat16)
        v = torch.randn(tokens, hk, dim, device=device, dtype=torch.bfloat16)
        cos = torch.randn(tokens, rot, device=device)
        sin = torch.randn(tokens, rot, device=device)
        kc = torch.zeros(2, hk, 4, dim, device=device, dtype=torch.bfloat16)
        vc = torch.zeros(2, hk, 4, dim, device=device, dtype=torch.bfloat16)
        bid = torch.tensor([0, 1], device=device, dtype=torch.int32)
        off = torch.tensor([0, 1], device=device, dtype=torch.int32)
        return tinyops.rope_norm_store_kv(q, k, v, cos, sin, kc, vc, bid, off, stream=stream)
    return run


def _case_fused_qkvzba_split_reshape_cat(device):
    def run(stream):
        torch.manual_seed(0)
        mixed_qkvz = torch.randn(2, 64, device=device, dtype=torch.bfloat16)
        mixed_ba = torch.randn(2, 8, device=device, dtype=torch.bfloat16)
        return tinyops.fused_qkvzba_split_reshape_cat(
            mixed_qkvz, mixed_ba, 2, 4, 8, 4, stream=stream
        )
    return run


def _case_fused_sampler(device):
    def run(stream):
        torch.manual_seed(0)
        logits = torch.randn(2, 16, device=device)
        gumbel = torch.randn(2, 16, device=device)
        return tinyops.fused_sampler(logits, None, 0.0, 1.0, 4, 0.0, gumbel, 0, stream=stream)
    return run


def _case_fused_add_rmsnorm(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
        r = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
        w = torch.randn(32, device=device, dtype=torch.bfloat16)
        return tinyops.fused_add_rmsnorm(x, r, w, stream=stream)
    return run


def _case_fused_qk_norm_rope(device):
    def run(stream):
        torch.manual_seed(0)
        q = torch.randn(4, 2, 32, device=device, dtype=torch.bfloat16)
        k = torch.randn(4, 1, 32, device=device, dtype=torch.bfloat16)
        qw = torch.randn(32, device=device, dtype=torch.bfloat16)
        kw = torch.randn(32, device=device, dtype=torch.bfloat16)
        cs = torch.randn(16, 32, device=device)
        pos = torch.arange(4, device=device, dtype=torch.int64)
        return tinyops.fused_qk_norm_rope(q, k, qw, kw, cs, pos, stream=stream)
    return run


def _case_fused_qk_norm_rope_append_paged_kv_cache(device):
    def run(stream):
        torch.manual_seed(0)
        q = torch.randn(4, 2, 32, device=device, dtype=torch.bfloat16)
        k = torch.randn(4, 1, 32, device=device, dtype=torch.bfloat16)
        v = torch.randn(4, 1, 32, device=device, dtype=torch.bfloat16)
        qw = torch.randn(32, device=device, dtype=torch.bfloat16)
        kw = torch.randn(32, device=device, dtype=torch.bfloat16)
        cs = torch.randn(16, 32, device=device)
        pos = torch.tensor([0, 1, 0, 1], device=device, dtype=torch.int32)
        b = torch.tensor([0, 0, 1, 1], device=device, dtype=torch.int32)
        k_cache = torch.zeros(4, 4, 1, 32, device=device, dtype=torch.bfloat16)
        v_cache = torch.zeros(4, 4, 1, 32, device=device, dtype=torch.bfloat16)
        ki = torch.tensor([1, 3], device=device, dtype=torch.int32)
        kp = torch.tensor([0, 1, 2], device=device, dtype=torch.int32)
        kl = torch.tensor([2, 2], device=device, dtype=torch.int32)
        q_out = tinyops.fused_qk_norm_rope_append_paged_kv_cache(
            q, k, v, qw, kw, cs, pos, b, k_cache, v_cache, ki, kp, kl, stream=stream
        )
        return q_out, k_cache, v_cache
    return run


def _case_fused_qk_rope_reshape_and_cache(device):
    def run(stream):
        torch.manual_seed(0)
        q = torch.randn(4, 2, 32, device=device, dtype=torch.bfloat16)
        k = torch.randn(4, 1, 32, device=device, dtype=torch.bfloat16)
        v = torch.randn(4, 1, 32, device=device, dtype=torch.bfloat16)
        cs = torch.randn(16, 32, device=device)
        slot = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int64)
        pos = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int64)
        k_cache = torch.zeros(4, 4, 1, 32, device=device, dtype=torch.bfloat16)
        v_cache = torch.zeros(4, 4, 1, 32, device=device, dtype=torch.bfloat16)
        q_out, k_out = tinyops.fused_qk_rope_reshape_and_cache(
            q, k, v, k_cache, v_cache, slot, pos, cs, stream=stream
        )
        return q_out, k_out, k_cache, v_cache
    return run


def _case_apply_rope_inplace_with_kvcache(device):
    def run(stream):
        torch.manual_seed(0)
        q = torch.randn(4, 2, 32, device=device, dtype=torch.bfloat16)
        k = torch.randn(4, 1, 32, device=device, dtype=torch.bfloat16)
        v = torch.randn(4, 1, 32, device=device, dtype=torch.bfloat16)
        cs = torch.randn(16, 32, device=device)
        pos = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int64)
        loc = torch.tensor([3, 1, 0, 2], device=device, dtype=torch.int64)
        k_cache = torch.zeros(8, 32, device=device, dtype=torch.bfloat16)
        v_cache = torch.zeros(8, 32, device=device, dtype=torch.bfloat16)
        tinyops.apply_rope_inplace_with_kvcache(
            q, k, v, k_cache, v_cache, cs, pos, loc, stream=stream
        )
        return q, k, k_cache, v_cache
    return run


def _case_fused_rmsnorm_silu(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
        w = torch.randn(32, device=device, dtype=torch.bfloat16)
        return tinyops.fused_rmsnorm_silu(x, w, stream=stream)
    return run


def _case_rmsnorm_sigmoid_gate(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
        gate = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
        return tinyops.rmsnorm_sigmoid_gate(x, gate, stream=stream)
    return run


def _case_gated_residual_rmsnorm(device):
    def run(stream):
        torch.manual_seed(0)
        branch = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
        residual = torch.randn(4, 32, device=device, dtype=torch.float32)
        weight = torch.randn(32, device=device, dtype=torch.bfloat16)
        alpha = torch.randn(32, device=device, dtype=torch.float32)
        beta = torch.randn(32, device=device, dtype=torch.float32)
        return tinyops.gated_residual_rmsnorm(
            branch, residual, weight, alpha, beta, stream=stream
        )
    return run


def _case_softmax(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
        return tinyops.softmax(x, stream=stream)
    return run


def _case_log_softmax(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
        return tinyops.log_softmax(x, stream=stream)
    return run


def _case_argmax(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
        return tinyops.argmax(x, stream=stream)
    return run


def _case_top_k(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
        return tinyops.top_k(x, 5, stream=stream)
    return run


def _case_top_k_renorm_probs(device):
    def run(stream):
        torch.manual_seed(0)
        p = torch.softmax(torch.randn(4, 32, device=device), dim=-1)
        return tinyops.top_k_renorm_probs(p, 5, stream=stream)
    return run


def _case_top_p_renorm_probs(device):
    def run(stream):
        torch.manual_seed(0)
        p = torch.softmax(torch.randn(4, 32, device=device), dim=-1)
        return tinyops.top_p_renorm_probs(p, 0.7, stream=stream)
    return run


def _case_min_p_renorm_prob(device):
    def run(stream):
        torch.manual_seed(0)
        p = torch.softmax(torch.randn(4, 32, device=device), dim=-1)
        return tinyops.min_p_renorm_prob(p, 0.2, stream=stream)
    return run


def _case_sampling_from_probs(device):
    def run(stream):
        torch.manual_seed(0)
        p = torch.softmax(torch.randn(4, 32, device=device), dim=-1)
        u = torch.tensor([0.1, 0.4, 0.6, 0.9], device=device, dtype=torch.float32)
        return tinyops.sampling_from_probs(p, u, stream=stream)
    return run


def _case_sampling_from_logits(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
        u = torch.tensor([0.1, 0.4, 0.6, 0.9], device=device, dtype=torch.float32)
        return tinyops.sampling_from_logits(x, u, 0.8, stream=stream)
    return run


def _case_row_logsumexp(device):
    def run(stream):
        torch.manual_seed(0)
        x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
        return tinyops.row_logsumexp(x, stream=stream)
    return run


def _case_chain_speculative_sampling(device):
    def run(stream):
        torch.manual_seed(0)
        dp = torch.softmax(torch.randn(2, 3, 17, device=device), dim=-1)
        tp = torch.softmax(torch.randn(2, 4, 17, device=device), dim=-1)
        ids = torch.tensor([[1, 2, 3], [4, 5, 6]], device=device, dtype=torch.int32)
        u = torch.tensor(
            [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]], device=device, dtype=torch.float32
        )
        return tinyops.chain_speculative_sampling(dp, ids, tp, u, stream=stream)
    return run


def _case_merge_state(device):
    def run(stream):
        torch.manual_seed(0)
        va = torch.randn(4, 2, 16, device=device, dtype=torch.bfloat16)
        sa = torch.randn(4, 2, device=device, dtype=torch.float32)
        vb = torch.randn(4, 2, 16, device=device, dtype=torch.bfloat16)
        sb = torch.randn(4, 2, device=device, dtype=torch.float32)
        return tinyops.merge_state(va, sa, vb, sb, stream=stream)
    return run


def _case_merge_state_in_place(device):
    def run(stream):
        torch.manual_seed(0)
        v = torch.randn(4, 2, 16, device=device, dtype=torch.bfloat16)
        s = torch.randn(4, 2, device=device, dtype=torch.float32)
        vo = torch.randn(4, 2, 16, device=device, dtype=torch.bfloat16)
        so = torch.randn(4, 2, device=device, dtype=torch.float32)
        mask = torch.tensor([True, False, True, True], device=device)
        tinyops.merge_state_in_place(v, s, vo, so, mask, stream=stream)
        return v, s
    return run


def _case_merge_states(device):
    def run(stream):
        torch.manual_seed(0)
        v = torch.randn(4, 3, 2, 16, device=device, dtype=torch.bfloat16)
        s = torch.randn(4, 3, 2, device=device, dtype=torch.float32)
        return tinyops.merge_states(v, s, stream=stream)
    return run


def _case_append_paged_kv_cache(device):
    def run(stream):
        torch.manual_seed(0)
        k_cache = torch.zeros(4, 4, 2, 16, device=device, dtype=torch.bfloat16)
        v_cache = torch.zeros(4, 4, 2, 16, device=device, dtype=torch.bfloat16)
        ak = torch.randn(3, 2, 16, device=device, dtype=torch.bfloat16)
        av = torch.randn(3, 2, 16, device=device, dtype=torch.bfloat16)
        b = torch.tensor([0, 0, 1], device=device, dtype=torch.int32)
        p = torch.tensor([0, 1, 0], device=device, dtype=torch.int32)
        ki = torch.tensor([1, 3, 0], device=device, dtype=torch.int32)
        kp = torch.tensor([0, 2, 3], device=device, dtype=torch.int32)
        kl = torch.tensor([2, 1], device=device, dtype=torch.int32)
        tinyops.append_paged_kv_cache(
            ak, av, b, p, (k_cache, v_cache), ki, kp, kl, "NHD", stream=stream
        )
        return k_cache, v_cache
    return run


def _case_reshape_and_cache_flash(device):
    def run(stream):
        torch.manual_seed(0)
        key = torch.randn(3, 2, 16, device=device, dtype=torch.bfloat16)
        value = torch.randn(3, 2, 16, device=device, dtype=torch.bfloat16)
        k_cache = torch.zeros(4, 4, 2, 16, device=device, dtype=torch.bfloat16)
        v_cache = torch.zeros(4, 4, 2, 16, device=device, dtype=torch.bfloat16)
        slots = torch.tensor([0, 5, -1], device=device, dtype=torch.int32)
        tinyops.reshape_and_cache_flash(key, value, k_cache, v_cache, slots, stream=stream)
        return k_cache, v_cache
    return run


CASES = {
    "adarmsnorm": _case_adarmsnorm,
    "apply_rope": _case_apply_rope,
    "attention_decode": _case_attention_decode,
    "attention_decode_sink": _case_attention_decode_sink,
    "attention_gdn": _case_attention_gdn,
    "attention_prefill": _case_attention_prefill,
    "attention_prefill_sink": _case_attention_prefill_sink,
    "bilinear_pos_embed": _case_bilinear_pos_embed,
    "causal_conv": _case_causal_conv,
    "causal_conv_decode": _case_causal_conv_decode,
    "causal_conv_decode_dilated": _case_causal_conv_decode_dilated,
    "causal_conv_dilated": _case_causal_conv_dilated,
    "causal_conv_ragged": _case_causal_conv_ragged,
    "cu_seqlens_from_grid": _case_cu_seqlens_from_grid,
    "deepstack_add": _case_deepstack_add,
    "embedding": _case_embedding,
    "flow_update": _case_flow_update,
    "fused_hc_head": _case_fused_hc_head,
    "gated_activation": _case_gated_activation,
    "gelu_and_mul": _case_gelu_and_mul,
    "gelu_tanh_and_mul": _case_gelu_tanh_and_mul,
    "gated_residual": _case_gated_residual,
    "gelu": _case_gelu,
    "gelu_tanh": _case_gelu_tanh,
    "gemma_rmsnorm": _case_gemma_rmsnorm,
    "grouped_gemma_rmsnorm": _case_grouped_gemma_rmsnorm,
    "hc_combine": _case_hc_combine,
    "hc_combine_norm": _case_hc_combine_norm,
    "hc_mix": _case_hc_mix,
    "l2_norm": _case_l2_norm,
    "layernorm": _case_layernorm,
    "linear": _case_linear,
    "masked_embedding_lookup": _case_masked_embedding_lookup,
    "masked_scatter": _case_masked_scatter,
    "moe_permute": _case_moe_permute,
    "moe_topk_sum": _case_moe_topk_sum,
    "moe_fused_gate": _case_moe_fused_gate,
    "moe_permute_quant": _case_moe_permute_quant,
    "router_gemv": _case_router_gemv,
    "grouped_gemm": _case_grouped_gemm,
    "grouped_gemm_w4a8": _case_grouped_gemm_w4a8,
    "grouped_gemm_w4a16": _case_grouped_gemm_w4a16,
    "grouped_gemm_w8a8": _case_grouped_gemm_w8a8,
    "fused_experts": _case_fused_experts,
    "mrope_cos_sin": _case_mrope_cos_sin,
    "pack_rows": _case_pack_rows,
    "patch_embed": _case_patch_embed,
    "qwen4_ngram_hash": _case_qwen4_ngram_hash,
    "qwen4_gate_value": _case_qwen4_gate_value,
    "qwen4_gate_reduce": _case_qwen4_gate_reduce,
    "ngram_embedding_gather": _case_ngram_embedding_gather,
    "ngram_embedding_gather_fp8": _case_ngram_embedding_gather_fp8,
    "ngram_embedding_gather_host_pinned": _case_ngram_embedding_gather_host_pinned,
    "ngram_embedding_gather_host_pageable": _case_ngram_embedding_gather_host_pageable,
    "short_conv_state": _case_short_conv_state,
    "short_conv_varlen": _case_short_conv_varlen,
    "short_conv_verify": _case_short_conv_verify,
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
    "qsa_index_q_norm_rope_store": _case_qsa_index_q_norm_rope_store,
    "qsa_index_k_compress_store": _case_qsa_index_k_compress_store,
    "qsa_mqa_logits": _case_qsa_mqa_logits,
    "qsa_mqa_logits_relative": _case_qsa_mqa_logits_relative,
    "qsa_mqa_logits_decode": _case_qsa_mqa_logits_decode,
    "qsa_topk": _case_qsa_topk,
    "expand_qsa_block_indices": _case_expand_qsa_block_indices,
    "gather_qsa_compressed_keys": _case_gather_qsa_compressed_keys,
    "pack_qsa_prefill_kv": _case_pack_qsa_prefill_kv,
    "sparse_gqa_prefill": _case_sparse_gqa_prefill,
    "sparse_gqa_decode": _case_sparse_gqa_decode,
    "fake_quant_compressed_kv": _case_fake_quant_compressed_kv,
    "quantize_compressed_kv_fp4": _case_quantize_compressed_kv_fp4,
    "dequant_compressed_kv_fp4": _case_dequant_compressed_kv_fp4,
    "per_token_group_quant_fp8": _case_per_token_group_quant_fp8,
    "fp8_scaled_mm": _case_fp8_scaled_mm,
    "mxfp8_group_quant": _case_mxfp8_group_quant,
    "mxfp8_dequantize": _case_mxfp8_dequantize,
    "fused_qk_gemma_rmsnorm_rope_gate": _case_fused_qk_gemma_rmsnorm_rope_gate,
    "fused_hc_mix": _case_fused_hc_mix,
    "rope_norm_store_kv": _case_rope_norm_store_kv,
    "fused_qkvzba_split_reshape_cat": _case_fused_qkvzba_split_reshape_cat,
    "fused_sampler": _case_fused_sampler,
    "fused_add_rmsnorm": _case_fused_add_rmsnorm,
    "fused_rmsnorm_silu": _case_fused_rmsnorm_silu,
    "rmsnorm_sigmoid_gate": _case_rmsnorm_sigmoid_gate,
    "gated_residual_rmsnorm": _case_gated_residual_rmsnorm,
    "fused_qk_norm_rope": _case_fused_qk_norm_rope,
    "fused_qk_norm_rope_append_paged_kv_cache":
        _case_fused_qk_norm_rope_append_paged_kv_cache,
    "apply_rope_inplace_with_kvcache": _case_apply_rope_inplace_with_kvcache,
    "fused_qk_rope_reshape_and_cache": _case_fused_qk_rope_reshape_and_cache,
    "softmax": _case_softmax,
    "log_softmax": _case_log_softmax,
    "argmax": _case_argmax,
    "top_k": _case_top_k,
    "top_k_renorm_probs": _case_top_k_renorm_probs,
    "top_p_renorm_probs": _case_top_p_renorm_probs,
    "min_p_renorm_prob": _case_min_p_renorm_prob,
    "sampling_from_probs": _case_sampling_from_probs,
    "sampling_from_logits": _case_sampling_from_logits,
    "row_logsumexp": _case_row_logsumexp,
    "chain_speculative_sampling": _case_chain_speculative_sampling,
    "merge_state": _case_merge_state,
    "merge_state_in_place": _case_merge_state_in_place,
    "merge_states": _case_merge_states,
    "append_paged_kv_cache": _case_append_paged_kv_cache,
    "reshape_and_cache_flash": _case_reshape_and_cache_flash,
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
