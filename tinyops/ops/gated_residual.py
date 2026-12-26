"""Gated residual: ``y = residual + out * gate`` (like ``torch.addcmul``)."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def gated_residual(
    residual: torch.Tensor,
    out: torch.Tensor,
    gate: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Compute ``residual + out * gate`` with broadcastable shapes.

    Equivalent to ``torch.addcmul(residual, out, gate)`` (value=1), used for the
    pi0.5 action-expert residual gating where ``gate`` may be broadcast over
    leading dimensions (e.g. ``(B, 1, H)`` against ``(B, S, H)``).

    Parameters
    ----------
    residual : torch.Tensor
        Contiguous tensor on CPU or CUDA with dtype float32, float16 or bfloat16.
    out : torch.Tensor
        Contiguous tensor, same dtype and device as ``residual``, broadcastable with it.
    gate : torch.Tensor
        Contiguous tensor, same dtype and device as ``residual``, broadcastable with it.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``residual``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the broadcast shape, dtype and device of ``residual``.
    """
    return call_with_stream(stream, _ext.get_namespace().gated_residual, residual, out, gate)
