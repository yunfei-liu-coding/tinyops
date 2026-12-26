"""Fused sigmoid output gating + per-token int8 quantization."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def sigmoid_gate_mul_quant(
    x: torch.Tensor,
    gate: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sigmoid output gating followed by symmetric per-token int8 quantization.

    Equivalent to ``quantize_per_token(sigmoid_gate_mul(x, gate))``: the gated
    row ``x * sigmoid(gate)`` is rounded to ``x.dtype`` before computing the
    scale and the quantized values, matching the two separate operators.

    Returns a tuple ``(q, scale)``: ``q`` is ``int8`` with ``x``'s shape,
    ``scale`` is ``float32`` with shape ``x.shape[:-1]``.
    """
    return call_with_stream(
        stream, _ext.get_namespace().sigmoid_gate_mul_quant, x, gate
    )
