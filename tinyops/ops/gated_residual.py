"""Gated residual: ``y = residual + out * gate`` (like ``torch.addcmul``)."""
from __future__ import annotations

import torch

from .. import _ext


def gated_residual(
    residual: torch.Tensor, out: torch.Tensor, gate: torch.Tensor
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

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the broadcast shape, dtype and device of ``residual``.
    """
    return _ext.get_namespace().gated_residual(residual, out, gate)
