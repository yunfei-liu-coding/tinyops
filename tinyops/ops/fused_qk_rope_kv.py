"""Fused QK RMSNorm + RoPE + paged KV cache append."""
from __future__ import annotations

from typing import Optional, Union

import torch

from .. import _ext
from ._stream import call_with_stream


def fused_qk_norm_rope_append_paged_kv_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    batch_indices: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    eps: float = 1e-6,
    is_neox_style: bool = True,
    rotary_dim: Optional[int] = None,
    kv_layout: Union[str, int] = "NHD",
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Fused per-head QK RMSNorm + RoPE + paged KV cache append (one launch).

    Applies the ``fused_qk_norm_rope`` rounding semantics to every head of
    ``q`` / ``k`` (``(T, Hq, D)`` / ``(T, Hk, D)``) and writes the rotated
    ``k`` together with the raw ``v`` (``(T, Hk, D)``) into ``k_cache`` /
    ``v_cache`` using the ``append_paged_kv_cache`` slot mapping: for token
    ``t`` with request ``b = batch_indices[t]`` and ``pos = positions[t]`` the
    destination page is ``kv_indices[kv_indptr[b] + pos // page_size]`` and the
    slot inside the page is ``pos % page_size``. ``positions`` also indexes
    ``cos_sin_cache`` (fp32 ``(cap, rotary_dim)`` laid out as
    ``[cos(rot/2) | sin(rot/2)]``). ``k_cache`` / ``v_cache`` are 4-D
    ``(pages, page_size, Hk, D)`` for ``"NHD"`` or ``(pages, Hk, page_size, D)``
    for ``"HND"`` (last dim contiguous, dtype same as ``q``); they are updated
    in place. ``rotary_dim`` defaults to ``D``. Returns ``q_out``
    ``(T, Hq, D)``.
    """
    if isinstance(kv_layout, str):
        layout_name = kv_layout.upper()
        if layout_name == "NHD":
            layout = 0
        elif layout_name == "HND":
            layout = 1
        else:
            raise ValueError(f"kv_layout must be 'NHD' or 'HND', got {kv_layout!r}")
    elif isinstance(kv_layout, int) and not isinstance(kv_layout, bool):
        layout = kv_layout
    else:
        raise TypeError(f"kv_layout must be 'NHD', 'HND', 0 or 1, got {type(kv_layout).__name__}")
    if rotary_dim is None:
        rotary_dim = q.shape[-1]
    return call_with_stream(
        stream,
        _ext.get_namespace().fused_qk_norm_rope_append_paged_kv_cache,
        q,
        k,
        v,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        batch_indices,
        k_cache,
        v_cache,
        kv_indices,
        kv_indptr,
        kv_last_page_len,
        eps,
        is_neox_style,
        rotary_dim,
        layout,
    )
