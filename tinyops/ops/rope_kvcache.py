"""Fused inplace RoPE + flat KV cache store (sglang semantics)."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def apply_rope_inplace_with_kvcache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    is_neox: bool = True,
    rope_dim: Optional[int] = None,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Fused inplace RoPE + flat KV cache store.

    Applies RoPE (NeoX rotate-half when ``is_neox=True``, GPT-J interleaved
    otherwise) to the first ``rope_dim`` channels of every head of ``q``
    (``(T, Hq, D)``) and ``k`` (``(T, Hk, D)``) in place, using
    ``cos_sin_cache[positions[t]]`` (fp32 ``(cap, rope_dim)`` laid out as
    ``[cos(R/2) | sin(R/2)]``). The rotated ``k`` and the raw ``v``
    (``(T, Hk, D)``) are also written into the flat caches ``k_cache`` /
    ``v_cache`` (``(cache_size, Hk * D)``) at row ``out_loc[t]``. ``rope_dim``
    defaults to ``D``; channels beyond ``rope_dim`` are left untouched and
    copied to the cache as-is. Returns ``None``; ``q``, ``k``, ``k_cache`` and
    ``v_cache`` are updated in place.
    """
    if rope_dim is None:
        rope_dim = q.shape[-1]
    call_with_stream(
        stream,
        _ext.get_namespace().apply_rope_inplace_with_kvcache,
        q,
        k,
        v,
        k_cache,
        v_cache,
        cos_sin_cache,
        positions,
        out_loc,
        is_neox,
        rope_dim,
    )
