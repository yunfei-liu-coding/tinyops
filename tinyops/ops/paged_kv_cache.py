"""Paged KV cache writes: flashinfer ``append_paged_kv_cache`` and
sglang/vLLM ``reshape_and_cache_flash``."""
from __future__ import annotations

from typing import Optional, Tuple, Union

import torch

from .. import _ext
from ._stream import call_with_stream


def append_paged_kv_cache(
    append_key: torch.Tensor,
    append_value: torch.Tensor,
    batch_indices: torch.Tensor,
    positions: torch.Tensor,
    paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    kv_layout: Union[str, int] = "NHD",
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Append ragged K/V tokens into a paged KV cache (flashinfer semantics).

    ``append_key`` / ``append_value`` are ``(nnz, H, D)`` contiguous tensors.
    ``paged_kv_cache`` is either a ``(k_cache, v_cache)`` pair of 4-D tensors
    (NHD: ``(pages, page_size, H, D)``; HND: ``(pages, H, page_size, D)``) or a
    single 5-D tensor ``(pages, 2, ...)``. For token ``i`` with request
    ``b = batch_indices[i]`` and ``pos = positions[i]``, the destination page is
    ``kv_indices[kv_indptr[b] + pos // page_size]`` and the slot within the page
    is ``pos % page_size``.
    """
    if isinstance(paged_kv_cache, (tuple, list)):
        if len(paged_kv_cache) != 2:
            raise ValueError(
                "paged_kv_cache must be a (k_cache, v_cache) pair or a single 5-D tensor"
            )
        k_cache, v_cache = paged_kv_cache
    else:
        if paged_kv_cache.dim() != 5 or paged_kv_cache.size(1) != 2:
            raise ValueError(
                "a single paged_kv_cache tensor must have shape (pages, 2, ...), got "
                f"{tuple(paged_kv_cache.shape)}"
            )
        k_cache = paged_kv_cache.select(1, 0)
        v_cache = paged_kv_cache.select(1, 1)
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
    call_with_stream(
        stream,
        _ext.get_namespace().append_paged_kv_cache,
        append_key,
        append_value,
        batch_indices,
        positions,
        k_cache,
        v_cache,
        kv_indices,
        kv_indptr,
        kv_last_page_len,
        layout,
    )


def _resolve_scale(scale: Union[float, int, torch.Tensor, None]) -> float:
    if scale is None:
        return 1.0
    if isinstance(scale, torch.Tensor):
        if scale.numel() != 1:
            raise ValueError(f"scale tensor must have exactly one element, got {scale.numel()}")
        return float(scale.item())
    return float(scale)


def reshape_and_cache_flash(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    swa_slot_mapping: Optional[torch.Tensor] = None,
    k_scale: Union[float, int, torch.Tensor, None] = None,
    v_scale: Union[float, int, torch.Tensor, None] = None,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Write token-major K/V into a paged cache via ``slot_mapping``.

    ``key`` / ``value`` are ``(T, H, D)`` contiguous tensors;
    ``key_cache`` / ``value_cache`` are ``(num_blocks, block_size, H, D)`` (last
    dim contiguous, arbitrary strides). ``slot_mapping`` maps each token to a
    flat slot ``block * block_size + offset``; negative slots are skipped. When
    ``swa_slot_mapping`` is given, slots are first remapped through it (then
    negative entries are skipped). ``k_scale`` / ``v_scale`` divide the values
    before casting into the cache (useful for float8 cache dtypes).
    """
    call_with_stream(
        stream,
        _ext.get_namespace().reshape_and_cache_flash,
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        swa_slot_mapping,
        _resolve_scale(k_scale),
        _resolve_scale(v_scale),
    )
