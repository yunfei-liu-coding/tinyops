"""Operator implementations exposed through PyTorch."""
from __future__ import annotations

from .adarmsnorm import adarmsnorm
from .add_gemma_rmsnorm import add_gemma_rmsnorm
from .apply_rope import apply_rope
from .attention_decode import attention_decode
from .attention_gdn import attention_gdn
from .attention_prefill import attention_prefill
from .awq import (
    awq_dequantize,
    awq_gemv_cpu,
    awq_moe_cpu,
    awq_moe_cpu_assign,
    awq_moe_hybrid_cpu,
    pack_int4,
    quantize_awq_weight,
    unpack_int4,
)
from .bilinear_pos_embed import bilinear_pos_embed
from .causal_conv import causal_conv, causal_conv_decode
from .cu_seqlens_from_grid import cu_seqlens_from_grid
from .deepstack_add import deepstack_add
from .embedding import embedding
from .flow_update import flow_update
from .fp8 import (
    fp8_scaled_mm,
    fp8_scaled_mm_quant,
    fp8_scaled_mm_quant_silu_mul,
    mxfp8_dequantize,
    mxfp8_group_quant,
    per_token_group_quant_fp8,
)
from .dflash2 import (
    dflash2_block_write_kv,
    dflash2_conv_add_norm,
    dflash2_grouped_conv,
    dflash2_selector_walk,
)
from .fused_extras import (
    batch_copy,
    kv_cache_write_pos,
    linear_w8a8_swiglu_quant,
    moe_finalize_shared,
    silu_and_mul_quant_split,
)
from .fused_hc_head import fused_hc_head
from .fused_norm import (
    fused_add_rmsnorm,
    fused_qk_norm_rope,
    fused_rmsnorm_silu,
    gated_residual_rmsnorm,
    rmsnorm_sigmoid_gate,
)
from .fused_qk_rope_kv import fused_qk_norm_rope_append_paged_kv_cache
from .fused_qwen4 import (
    fused_hc_mix,
    fused_qk_gemma_rmsnorm_rope_gate,
    fused_qkvzba_split_reshape_cat,
    fused_sampler,
    rope_norm_store_kv,
)
from .qsa import (
    dequant_compressed_kv_fp4,
    expand_qsa_block_indices,
    fake_quant_compressed_kv,
    gather_qsa_compressed_keys,
    pack_qsa_prefill_kv,
    qsa_index_k_compress_store,
    qsa_index_q_norm_rope_store,
    qsa_mqa_logits,
    qsa_mqa_logits_decode,
    qsa_mqa_logits_relative,
    qsa_topk,
    quantize_compressed_kv_fp4,
    sparse_gqa_decode,
    sparse_gqa_prefill,
)
from .gated_activation import gelu_and_mul, gelu_tanh_and_mul, gated_activation
from .gated_residual import gated_residual
from .gelu import gelu
from .gelu_tanh import gelu_tanh
from .gemma_rmsnorm import gemma_rmsnorm
from .grouped_gemma_rmsnorm import grouped_gemma_rmsnorm
from .hc_combine import hc_combine, hc_combine_norm
from .hc_mix import fused_hc_mix_int8, hc_mix, hc_mix_int8
from .gemma_rmsnorm_quant import add_gemma_rmsnorm_quant, gemma_rmsnorm_quant
from .l2_norm import l2_norm
from .layernorm import layernorm
from .linear import linear
from .linear_w4a16 import linear_w4a16
from .linear_w4a8 import linear_w4a8
from .linear_w8a8 import linear_w8a8
from .masked_embedding_lookup import masked_embedding_lookup
from .masked_scatter import masked_scatter
from .merge_state import merge_state, merge_state_in_place, merge_states
from .moe import (
    fused_experts,
    grouped_gemm,
    grouped_gemm_w4a8,
    grouped_gemm_w4a16,
    grouped_gemm_w8a8,
    moe_align_block_size,
    moe_fused_gate,
    moe_permute,
    moe_permute_quant,
    moe_sum_reduce,
    moe_topk_sum,
    router_gemv,
    shared_expert_gate,
    topk_softmax,
)
from .moe_cache import (
    moe_cache_fill,
    moe_cache_remap,
    spill_moe_finalize,
    spill_moe_register,
    spill_moe_ring,
)
from .mrope_cos_sin import mrope_cos_sin
from .pack_rows import pack_rows, unpad
from .paged_kv_write import paged_kv_write
from .paged_kv_cache import append_paged_kv_cache, reshape_and_cache_flash
from .patch_embed import patch_embed
from .qwen4_ngram_hash import qwen4_ngram_hash
from .qwen4_gate import qwen4_gate_reduce, qwen4_gate_value
from .ngram_embedding_gather import ngram_embedding_gather
from .short_conv import short_conv_state, short_conv_varlen, short_conv_verify
from .quantize import (
    dequantize,
    quantize_per_channel,
    quantize_per_token,
    quantize_per_token_group_int8,
)
from .sampling import (
    argmax,
    chain_speculative_sampling,
    log_softmax,
    min_p_renorm_prob,
    row_logsumexp,
    sampling_from_logits,
    sampling_from_probs,
    softmax,
    top_k,
    top_k_renorm_probs,
    top_p_renorm_probs,
)
from .fused_qk_rope_cache import fused_qk_rope_reshape_and_cache
from .rope_kvcache import apply_rope_inplace_with_kvcache
from .rmsnorm import rmsnorm
from .rmsnorm_silu_mul import rmsnorm_silu_mul
from .rmsnorm_silu_mul_quant import rmsnorm_silu_mul_quant
from .sigmoid_gate_mul import sigmoid_gate_mul
from .sigmoid_gate_mul_quant import sigmoid_gate_mul_quant
from .silu import silu
from .silu_and_mul import silu_and_mul
from .silu_and_mul_quant import silu_and_mul_quant
from .sinusoidal_time_embed import sinusoidal_time_embed
from .vision_rope_cos_sin import vision_rope_cos_sin

__all__ = [
    "adarmsnorm",
    "add_gemma_rmsnorm",
    "add_gemma_rmsnorm_quant",
    "apply_rope",
    "attention_decode",
    "attention_gdn",
    "attention_prefill",
    "awq_dequantize",
    "awq_gemv_cpu",
    "awq_moe_cpu",
    "awq_moe_cpu_assign",
    "awq_moe_hybrid_cpu",
    "bilinear_pos_embed",
    "causal_conv",
    "causal_conv_decode",
    "cu_seqlens_from_grid",
    "deepstack_add",
    "embedding",
    "flow_update",
    "fp8_scaled_mm",
    "fp8_scaled_mm_quant",
    "fp8_scaled_mm_quant_silu_mul",
    "mxfp8_dequantize",
    "mxfp8_group_quant",
    "per_token_group_quant_fp8",
    "fused_hc_head",
    "fused_add_rmsnorm",
    "fused_qk_norm_rope",
    "fused_qk_norm_rope_append_paged_kv_cache",
    "fused_rmsnorm_silu",
    "rmsnorm_sigmoid_gate",
    "gated_residual_rmsnorm",
    "fused_hc_mix",
    "fused_qk_gemma_rmsnorm_rope_gate",
    "fused_qkvzba_split_reshape_cat",
    "fused_sampler",
    "rope_norm_store_kv",
    "dequant_compressed_kv_fp4",
    "expand_qsa_block_indices",
    "fake_quant_compressed_kv",
    "gather_qsa_compressed_keys",
    "pack_qsa_prefill_kv",
    "qsa_index_k_compress_store",
    "qsa_index_q_norm_rope_store",
    "qsa_mqa_logits",
    "qsa_mqa_logits_decode",
    "qsa_mqa_logits_relative",
    "qsa_topk",
    "quantize_compressed_kv_fp4",
    "sparse_gqa_decode",
    "sparse_gqa_prefill",
    "gated_activation",
    "gelu_and_mul",
    "gelu_tanh_and_mul",
    "gated_residual",
    "gelu",
    "gelu_tanh",
    "gemma_rmsnorm",
    "gemma_rmsnorm_quant",
    "grouped_gemma_rmsnorm",
    "hc_combine",
    "hc_combine_norm",
    "hc_mix",
    "hc_mix_int8",
    "fused_hc_mix_int8",
    "l2_norm",
    "layernorm",
    "linear",
    "linear_w4a16",
    "linear_w4a8",
    "linear_w8a8",
    "masked_embedding_lookup",
    "masked_scatter",
    "merge_state",
    "merge_state_in_place",
    "merge_states",
    "moe_align_block_size",
    "moe_cache_fill",
    "moe_cache_remap",
    "spill_moe_finalize",
    "spill_moe_register",
    "spill_moe_ring",
    "moe_permute",
    "moe_sum_reduce",
    "moe_topk_sum",
    "grouped_gemm",
    "grouped_gemm_w4a8",
    "grouped_gemm_w4a16",
    "grouped_gemm_w8a8",
    "moe_fused_gate",
    "moe_permute_quant",
    "router_gemv",
    "fused_experts",
    "mrope_cos_sin",
    "pack_rows",
    "shared_expert_gate",
    "topk_softmax",
    "pack_int4",
    "paged_kv_write",
    "append_paged_kv_cache",
    "reshape_and_cache_flash",
    "patch_embed",
    "qwen4_ngram_hash",
    "qwen4_gate_value",
    "qwen4_gate_reduce",
    "ngram_embedding_gather",
    "short_conv_state",
    "short_conv_varlen",
    "short_conv_verify",
    "dequantize",
    "quantize_awq_weight",
    "quantize_per_channel",
    "quantize_per_token",
    "quantize_per_token_group_int8",
    "softmax",
    "log_softmax",
    "argmax",
    "top_k",
    "top_k_renorm_probs",
    "top_p_renorm_probs",
    "min_p_renorm_prob",
    "sampling_from_probs",
    "sampling_from_logits",
    "row_logsumexp",
    "chain_speculative_sampling",
    "apply_rope_inplace_with_kvcache",
    "fused_qk_rope_reshape_and_cache",
    "rmsnorm",
    "rmsnorm_silu_mul",
    "rmsnorm_silu_mul_quant",
    "sigmoid_gate_mul",
    "sigmoid_gate_mul_quant",
    "silu",
    "silu_and_mul",
    "silu_and_mul_quant",
    "linear_w8a8_swiglu_quant",
    "sinusoidal_time_embed",
    "unpack_int4",
    "unpad",
    "vision_rope_cos_sin",
]
