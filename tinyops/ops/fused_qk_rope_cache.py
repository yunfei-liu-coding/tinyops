"""Fused QK RoPE + reshape_and_cache store (sglang semantics)."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def fused_qk_rope_reshape_and_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    is_neox: bool = True,
    flash_layout: bool = True,
    rotary_dim: Optional[int] = None,
    offs: Optional[torch.Tensor] = None,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused QK RoPE + reshape_and_cache store.

    Rotates the first ``rotary_dim`` channels of every head of ``q``
    (``(T, Hq, D)``) and ``k`` (``(T, Hk, D)``) with
    ``cos_sin[positions[t] + (offs[t] if offs is not None else 0)]``. ``cos_sin``
    is fp32 ``(cap, cols)`` with either compact layout ``cols == rotary_dim``
    (``[cos(R/2) | sin(R/2)]``) or full layout ``cols == 2 * rotary_dim``
    (``[cos(R) | sin(R)]``). Returns the rotated ``(q_out, k_out)`` and stores
    the rotated (divided by ``k_scale``) ``k`` together with the raw (divided by
    ``v_scale``) ``v`` into the paged caches at the flat slot
    ``slot_mapping[t]``; negative slots are skipped. ``flash_layout=True`` uses
    4-D NHD caches ``(num_blocks, block_size, Hk, D)``; ``flash_layout=False``
    uses the vLLM-style 5-D ``key_cache`` ``(num_blocks, Hk, D / x, block_size,
    x)`` with ``value_cache`` either 4-D ``(num_blocks, Hk, D, block_size)`` or
    5-D shuffle ``(num_blocks, Hk, block_size / x, D, x)``. Cache dtype may
    match ``q`` or be ``float8_e4m3fn``. ``rotary_dim`` defaults to ``D``.
    """
    if rotary_dim is None:
        rotary_dim = q.shape[-1]
    return call_with_stream(
        stream,
        _ext.get_namespace().fused_qk_rope_reshape_and_cache,
        q,
        k,
        v,
        key_cache,
        value_cache,
        slot_mapping,
        positions,
        cos_sin,
        k_scale,
        v_scale,
        is_neox,
        flash_layout,
        rotary_dim,
        offs,
    )
