"""Fused gated RMSNorm + per-token int8 quantization."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def rmsnorm_silu_mul_quant(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gated RMSNorm followed by symmetric per-token int8 quantization.

    Equivalent to ``quantize_per_token(rmsnorm_silu_mul(x, gate, weight, eps))``:
    the normalized row is rounded to ``x.dtype`` before computing the scale and
    the quantized values, matching the two separate operators.

    Returns a tuple ``(q, scale)``: ``q`` is ``int8`` with ``x``'s shape,
    ``scale`` is ``float32`` with shape ``x.shape[:-1]``.
    """
    return call_with_stream(
        stream, _ext.get_namespace().rmsnorm_silu_mul_quant, x, gate, weight, eps
    )
