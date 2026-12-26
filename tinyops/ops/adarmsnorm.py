"""Adaptive RMSNorm with ``(scale, shift, gate)`` modulation."""
from __future__ import annotations

import torch

from .. import _ext


def adarmsnorm(
    x: torch.Tensor,
    modulation: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply AdaRMSNorm to ``x`` with a precomputed modulation tensor.

    ``modulation`` has last dimension ``3 * hidden`` and is split into
    ``scale, shift, gate = chunk(modulation, 3, dim=-1)``::

        normed = x * rsqrt(mean(x^2, dim=-1) + eps)
        out    = (normed * (1 + scale) + shift).to(x.dtype)
        gate   = gate.to(x.dtype)

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor of shape ``(..., hidden)`` on CPU or CUDA with dtype
        float32, float16 or bfloat16.
    modulation : torch.Tensor
        Contiguous tensor of shape ``(..., 3 * hidden)``, same dtype and device as
        ``x``. Its leading rows broadcast across consecutive groups of ``x`` rows
        (``x_rows / modulation_rows``), e.g. ``x=(B, S, D)`` with
        ``modulation=(1, 3D)`` or ``(B, 3D)``.
    eps : float
        Small constant added to the mean of squares before ``rsqrt``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(out, gate)``: ``out`` has the same shape/dtype/device as ``x``; ``gate``
        has shape ``modulation.shape[:-1] + (hidden,)`` with the same dtype/device
        as ``x``.
    """
    return _ext.get_namespace().adarmsnorm(x, modulation, eps)
