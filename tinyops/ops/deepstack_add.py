"""DeepStack masked add onto visual-token positions."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def deepstack_add(
    hidden_states: torch.Tensor,
    mask: torch.Tensor,
    visual_embeds: torch.Tensor,
    *,
    inplace: bool = False,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Add DeepStack features onto the visual-token rows of ``hidden_states``.

    Equivalent to ``hidden_states[mask] += visual_embeds`` (with ``mask`` a
    per-row or row-constant bool mask), computed in fp32 with a single output
    rounding.

    Parameters
    ----------
    hidden_states : torch.Tensor
        Contiguous tensor ``(..., H)`` on CPU or CUDA with dtype float32,
        float16 or bfloat16.
    mask : torch.Tensor
        Contiguous bool tensor of shape ``hidden_states.shape[:-1]`` or
        ``hidden_states.shape`` (row-constant mask).
    visual_embeds : torch.Tensor
        Contiguous 2-D tensor ``(num_selected, H)`` with the same dtype and
        device as ``hidden_states``.
    inplace : bool
        When True update ``hidden_states`` in place and return it; otherwise
        return a modified clone.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``hidden_states``.

    Returns
    -------
    torch.Tensor
        The updated tensor.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().deepstack_add,
        hidden_states,
        mask,
        visual_embeds,
        bool(inplace),
    )
