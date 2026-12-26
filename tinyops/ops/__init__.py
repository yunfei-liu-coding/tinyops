"""Operator implementations exposed through PyTorch."""
from __future__ import annotations

from .adarmsnorm import adarmsnorm
from .apply_rope import apply_rope
from .attention_decode import attention_decode
from .attention_gdn import attention_gdn
from .attention_prefill import attention_prefill
from .awq import awq_dequantize, pack_int4, quantize_awq_weight, unpack_int4
from .bilinear_pos_embed import bilinear_pos_embed
from .causal_conv import causal_conv, causal_conv_decode
from .cu_seqlens_from_grid import cu_seqlens_from_grid
from .deepstack_add import deepstack_add
from .embedding import embedding
from .flow_update import flow_update
from .gated_activation import gated_activation
from .gated_residual import gated_residual
from .gelu import gelu
from .gelu_tanh import gelu_tanh
from .gemma_rmsnorm import gemma_rmsnorm
from .l2_norm import l2_norm
from .layernorm import layernorm
from .linear import linear
from .linear_w4a16 import linear_w4a16
from .linear_w4a8 import linear_w4a8
from .linear_w8a8 import linear_w8a8
from .masked_embedding_lookup import masked_embedding_lookup
from .masked_scatter import masked_scatter
from .mrope_cos_sin import mrope_cos_sin
from .pack_rows import pack_rows, unpad
from .patch_embed import patch_embed
from .quantize import (
    dequantize,
    quantize_per_channel,
    quantize_per_token,
    quantize_per_token_group_int8,
)
from .rmsnorm import rmsnorm
from .rmsnorm_silu_mul import rmsnorm_silu_mul
from .sigmoid_gate_mul import sigmoid_gate_mul
from .silu import silu
from .silu_and_mul import silu_and_mul
from .silu_and_mul_quant import silu_and_mul_quant
from .sinusoidal_time_embed import sinusoidal_time_embed
from .vision_rope_cos_sin import vision_rope_cos_sin

__all__ = [
    "adarmsnorm",
    "apply_rope",
    "attention_decode",
    "attention_gdn",
    "attention_prefill",
    "awq_dequantize",
    "bilinear_pos_embed",
    "causal_conv",
    "causal_conv_decode",
    "cu_seqlens_from_grid",
    "deepstack_add",
    "embedding",
    "flow_update",
    "gated_activation",
    "gated_residual",
    "gelu",
    "gelu_tanh",
    "gemma_rmsnorm",
    "l2_norm",
    "layernorm",
    "linear",
    "linear_w4a16",
    "linear_w4a8",
    "linear_w8a8",
    "masked_embedding_lookup",
    "masked_scatter",
    "mrope_cos_sin",
    "pack_rows",
    "pack_int4",
    "patch_embed",
    "dequantize",
    "quantize_awq_weight",
    "quantize_per_channel",
    "quantize_per_token",
    "quantize_per_token_group_int8",
    "rmsnorm",
    "rmsnorm_silu_mul",
    "sigmoid_gate_mul",
    "silu",
    "silu_and_mul",
    "silu_and_mul_quant",
    "sinusoidal_time_embed",
    "unpack_int4",
    "unpad",
    "vision_rope_cos_sin",
]
