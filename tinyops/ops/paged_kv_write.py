"""Batched scatter write of per-layer K/V tokens into paged KV caches."""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from .. import _ext
from ._stream import call_with_stream


def paged_kv_write(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    ks: Sequence[torch.Tensor],
    vs: Sequence[torch.Tensor],
    block_ids: torch.Tensor,
    offsets: torch.Tensor,
    *,
    layer_ids: Optional[Sequence[int]] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Scatter-write several layers' K/V tokens into paged KV caches at once.

    For every entry ``i`` and token ``t``::

        phys = block_ids[t]; off = offsets[t]
        k_cache[layer_ids[i], phys, :, off, :] = ks[i][t]
        v_cache[layer_ids[i], phys, :, off, :] = vs[i][t]

    Equivalent to ``k_cache[lid][block_ids, :, offsets, :] = k`` and the same
    for ``v`` for each entry, but K and V of every layer are copied by a single
    kernel launch, so a forward step can defer all full-attention layers' cache
    writes and flush them once at the end of the step.

    Parameters
    ----------
    k_cache, v_cache : torch.Tensor
        Contiguous ``(num_layers, num_blocks, Hk, block_size, D)`` tensors on
        CPU or CUDA with dtype float32, float16 or bfloat16; updated in place.
    ks, vs : sequence of torch.Tensor
        Contiguous ``(T, Hk, D)`` per-layer K / V tensors with the cache's
        dtype and device; all entries share ``T``.
    block_ids, offsets : torch.Tensor
        Contiguous int32 / int64 ``(T,)`` per-token physical block ids and
        slots inside the block (CUDA performs no per-element bounds check, for
        CUDA Graph compatibility).
    layer_ids : sequence of int, optional
        Cache layer index for every ``ks`` / ``vs`` entry (values in
        ``[0, num_layers)``); defaults to ``0, 1, ..., len(ks) - 1``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``k_cache``.
    """
    if layer_ids is None:
        layer_ids = list(range(len(ks)))
    call_with_stream(
        stream,
        _ext.get_namespace().paged_kv_write,
        k_cache,
        v_cache,
        list(ks),
        list(vs),
        list(layer_ids),
        block_ids,
        offsets,
    )
