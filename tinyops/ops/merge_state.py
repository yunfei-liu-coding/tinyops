"""Cascade / speculative attention state merging (flashinfer-compatible)."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def merge_state(
    v_a: torch.Tensor,
    s_a: torch.Tensor,
    v_b: torch.Tensor,
    s_b: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Merge two partial attention ``(V, S)`` states.

    ``s_a`` / ``s_b`` are base-2 logsumexp values (float32, shape ``(S, H)``);
    ``v_a`` / ``v_b`` are attention outputs (float32/float16/bfloat16, shape
    ``(S, H, D)``). Returns ``(v_merged, s_merged)`` with the same shapes as
    ``v_a`` and ``s_a``.
    """
    return call_with_stream(stream, _ext.get_namespace().merge_state, v_a, s_a, v_b, s_b)


def merge_state_in_place(
    v: torch.Tensor,
    s: torch.Tensor,
    v_other: torch.Tensor,
    s_other: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Merge ``(v_other, s_other)`` into ``(v, s)`` in place.

    ``mask`` is an optional contiguous bool/int32/int64 tensor of shape ``(S,)``;
    rows where ``mask == 0`` are left unchanged.
    """
    call_with_stream(
        stream, _ext.get_namespace().merge_state_in_place, v, s, v_other, s_other, mask
    )


def merge_states(
    v: torch.Tensor,
    s: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Merge ``K`` partial attention states along dim 1.

    ``v`` is ``(S, K, H, D)`` and ``s`` is ``(S, K, H)`` base-2 logsumexp fp32.
    Returns ``(v_merged (S, H, D), s_merged fp32 (S, H))``.
    """
    return call_with_stream(stream, _ext.get_namespace().merge_states, v, s)
