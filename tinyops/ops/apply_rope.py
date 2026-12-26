"""NeoX rotate-half RoPE applied to Q/K with precomputed ``cos`` / ``sin``."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate ``q`` and ``k`` with precomputed cos/sin tables.

    Applies the NeoX rotate-half convention::

        out = x * cos + rotate_half(x) * sin,  rotate_half([a, b]) = [-b, a]

    ``cos`` and ``sin`` have shape ``q.shape[:-2] + (rotary_dim,)`` with each half
    duplicated along the last dim (``[c0..c_{R/2-1}, c0..c_{R/2-1}]``), matching
    ``gather_cos_sin`` in phyai. ``rotary_dim`` may be smaller than ``head_dim``
    (partial rotary, e.g. Qwen3.5 ``rotary_dim=64, head_dim=256``): only the
    leading ``rotary_dim`` channels are rotated and the trailing channels are
    passed through unchanged. They may have a different floating dtype from
    ``q`` / ``k`` (e.g. fp32 cos/sin with bf16 q/k); rotation is computed in fp32.

    Parameters
    ----------
    q : torch.Tensor
        Contiguous tensor of shape ``(..., Hq, D)`` on CPU or CUDA with dtype
        float32, float16 or bfloat16.
    k : torch.Tensor
        Contiguous tensor of shape ``(..., Hk, D)``, same leading dims and dtype as ``q``.
    cos : torch.Tensor
        Contiguous tensor of shape ``(..., R)`` with the same leading dims as ``q``
        and even ``0 < R <= D``.
    sin : torch.Tensor
        Contiguous tensor of shape ``(..., R)``, same shape and dtype as ``cos``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``q``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(q_out, k_out)`` newly allocated, same shapes/dtypes/devices as ``q`` / ``k``.
    """
    return call_with_stream(stream, _ext.get_namespace().apply_rope, q, k, cos, sin)
