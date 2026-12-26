"""tinyops: a small CUDA/CPU operator library exposed through PyTorch."""
from __future__ import annotations

from .ops import (
    adarmsnorm,
    apply_rope,
    embedding,
    gated_activation,
    gelu,
    gelu_tanh,
    gemma_rmsnorm,
    layernorm,
    rmsnorm,
    rmsnorm_silu_mul,
    silu,
    silu_and_mul,
)

__all__ = [
    "adarmsnorm",
    "apply_rope",
    "embedding",
    "gated_activation",
    "gelu",
    "gelu_tanh",
    "gemma_rmsnorm",
    "layernorm",
    "rmsnorm",
    "rmsnorm_silu_mul",
    "silu",
    "silu_and_mul",
]
