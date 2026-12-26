"""Fused Gemma RMSNorm + per-token int8 quantization."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def gemma_rmsnorm_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gemma RMSNorm followed by symmetric per-token int8 quantization.

    Equivalent to ``quantize_per_token(gemma_rmsnorm(x, weight, eps))``: the
    normalized row is rounded to ``x.dtype`` before computing the scale and the
    quantized values, matching the two separate operators.

    Returns a tuple ``(q, scale)``: ``q`` is ``int8`` with ``x``'s shape,
    ``scale`` is ``float32`` with shape ``x.shape[:-1]``.
    """
    return call_with_stream(
        stream, _ext.get_namespace().gemma_rmsnorm_quant, x, weight, eps
    )


def add_gemma_rmsnorm_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    inplace: bool = False,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Residual add + Gemma RMSNorm + per-token int8 quantization in one pass.

    Equivalent to ``residual_out = x + residual`` followed by
    ``gemma_rmsnorm_quant(residual_out, weight, eps)``.

    Returns a tuple ``(residual_out, q, scale)``: ``residual_out`` has ``x``'s
    shape/dtype, ``q`` is ``int8`` with ``x``'s shape, ``scale`` is ``float32``
    with shape ``x.shape[:-1]``. With ``inplace=True``, ``residual`` is updated
    in place and returned as ``residual_out`` (no residual allocation).
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().add_gemma_rmsnorm_quant,
        x,
        residual,
        weight,
        eps,
        inplace,
    )
