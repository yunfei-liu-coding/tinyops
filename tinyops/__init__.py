"""tinyops: a small CUDA/CPU operator library exposed through PyTorch."""
from __future__ import annotations

from .ops import (
    adarmsnorm,
    apply_rope,
    attention_gdn,
    causal_conv,
    embedding,
    gated_activation,
    gated_residual,
    gelu,
    gelu_tanh,
    gemma_rmsnorm,
    l2_norm,
    layernorm,
    linear,
    rmsnorm,
    rmsnorm_silu_mul,
    sigmoid_gate_mul,
    silu,
    silu_and_mul,
)

__all__ = [
    "adarmsnorm",
    "apply_rope",
    "attention_gdn",
    "causal_conv",
    "embedding",
    "gated_activation",
    "gated_residual",
    "gelu",
    "gelu_tanh",
    "gemma_rmsnorm",
    "l2_norm",
    "layernorm",
    "linear",
    "rmsnorm",
    "rmsnorm_silu_mul",
    "sigmoid_gate_mul",
    "silu",
    "silu_and_mul",
]
