"""Paged-KV GQA decode attention with split-K."""
from __future__ import annotations

import math
from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def attention_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    sm_scale: Optional[float] = None,
    k_new: Optional[torch.Tensor] = None,
    v_new: Optional[torch.Tensor] = None,
    sink: Optional[torch.Tensor] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Paged KV-cache decode attention with GQA and split-K.

    Computes ``out[b, hq] = softmax(sm_scale * q[b, hq] @ K^T) @ V`` over the
    first ``seq_lens[b]`` tokens of sequence ``b``. Token ``j`` of sequence
    ``b`` is stored in physical block ``block_table[b, j // block_size]`` at
    slot ``j % block_size``; query head ``hq`` reads KV head
    ``hq // (Hq // Hk)``. The caller is expected to have already written the
    current token's K/V into the cache (``seq_lens`` includes it).

    Alternatively pass ``k_new`` / ``v_new`` (the current token of every
    sequence): token ``seq_lens[b] - 1`` is then read from those tensors and
    the cache only needs to hold tokens ``[0, seq_lens[b] - 1)``. This lets a
    caller defer the cache scatter write of the current step to a later kernel
    (see :func:`paged_kv_write`) without losing the current token in attention.

    Split ranges are derived from the device ``seq_lens`` and the number of
    splits from the static cache capacity (``block_table.shape[1] *
    block_size``), so the same call replays under CUDA Graph capture with
    varying sequence lengths.

    Parameters
    ----------
    q : torch.Tensor
        Contiguous tensor ``(B, Hq, D)`` on CPU or CUDA with dtype float32,
        float16 or bfloat16; ``D`` in ``{32, 64, 128, 256}``.
    k_cache, v_cache : torch.Tensor
        Contiguous tensors ``(num_blocks, Hk, block_size, D)`` with the same
        dtype and device as ``q``.
    block_table : torch.Tensor
        Contiguous int32 / int64 tensor ``(B, max_blocks)`` mapping logical
        blocks to physical block ids (values must be in ``[0, num_blocks)``;
        no per-element bounds check, for CUDA Graph compatibility).
    seq_lens : torch.Tensor
        Contiguous int32 / int64 tensor ``(B,)`` with the number of valid KV
        tokens per sequence (must be ``<= max_blocks * block_size``).
    sm_scale : float, optional
        Scale applied to ``q @ k^T`` before softmax, defaults to ``1 / sqrt(D)``.
    k_new, v_new : torch.Tensor, optional
        Contiguous ``(B, Hk, D)`` current-token K/V with the same dtype and
        device as ``q``; must be given together. When set, the cache holds
        tokens ``[0, seq_lens[b] - 1)`` and ``seq_lens[b]`` must be ``>= 1``.
    sink : torch.Tensor, optional
        Contiguous float32 tensor ``(Hq,)`` of attention-sink logits (natural
        log scale). The sink is a virtual key that contributes
        ``exp(sink[hq])`` to the softmax denominator but has no value, so
        ``out = sum_j exp(s_j) v_j / (sum_j exp(s_j) + exp(sink[hq]))``.
        It is merged once after all keys of a row (including in split-K).
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``q``.

    Returns
    -------
    torch.Tensor
        Newly allocated tensor with ``q``'s shape, dtype and device.
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    return call_with_stream(
        stream,
        _ext.get_namespace().attention_decode,
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        float(sm_scale),
        k_new,
        v_new,
        sink,
    )
