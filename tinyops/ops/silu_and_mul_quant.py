"""Fused SwiGLU activation + per-token int8 quantization."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def silu_and_mul_quant(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute ``y = silu(gate) * up`` and quantize it per token to int8.

    The activation uses the same rounding boundary as :func:`silu_and_mul`
    (silu output rounded back to the input dtype before multiplying by ``up``),
    so the result equals ``quantize_per_token(silu_and_mul(gate, up))`` while
    avoiding the intermediate floating-point tensor.

    Returns a tuple ``(q, scale)``: ``q`` is ``int8`` with ``gate``'s shape,
    ``scale`` is ``float32`` with shape ``gate.shape[:-1]``.
    """
    return call_with_stream(
        stream, _ext.get_namespace().silu_and_mul_quant, gate, up
    )
