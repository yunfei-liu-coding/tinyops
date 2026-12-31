"""Causal / non-causal GQA attention prefill (padded & ragged)."""
from __future__ import annotations

import math
from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def attention_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = True,
    sm_scale: Optional[float] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    sink: Optional[torch.Tensor] = None,
    k_cache: Optional[torch.Tensor] = None,
    v_cache: Optional[torch.Tensor] = None,
    block_tables: Optional[torch.Tensor] = None,
    prefix_lens: Optional[torch.Tensor] = None,
    kv_splits: int = 0,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Scaled dot-product attention prefill with GQA and online softmax.

    Supports padded 4-D inputs ``(batch, Hq, Sq, D)`` / ``(batch, Hk, Sk, D)``
    and ragged 3-D inputs ``(Tq, Hq, D)`` / ``(Tk, Hk, D)`` with
    ``cu_seqlens_q`` (and optional ``cu_seqlens_k``). Query heads are grouped
    contiguously: ``kv_head = q_head // (Hq // Hk)``.

    When ``is_causal`` is True, key ``j`` (local to its sequence) is visible to
    query ``i`` iff ``j <= i + (k_len - q_len)`` (bottom-right aligned when the
    query and key lengths differ).

    Parameters
    ----------
    q, k, v : torch.Tensor
        Contiguous tensors on CPU or CUDA with the same dtype
        (float32 / float16 / bfloat16) and head_dim in {32, 64, 72, 128, 256}.
    is_causal : bool
        Apply a causal mask (default True).
    sm_scale : float, optional
        Scale applied to ``q @ k^T`` before softmax, defaults to ``1 / sqrt(D)``.
    cu_seqlens_q : torch.Tensor, optional
        int32/int64 ``(batch + 1,)`` cumulative query offsets for ragged 3-D
        inputs (must be None for padded 4-D inputs).
    cu_seqlens_k : torch.Tensor, optional
        Optional int32/int64 ``(batch + 1,)`` cumulative key/value offsets for
        ragged inputs; defaults to ``cu_seqlens_q``.
    sink : torch.Tensor, optional
        Contiguous float32 tensor ``(Hq,)`` of attention-sink logits (natural
        log scale). The sink joins the softmax denominator as one extra logit
        with a zero value:
        ``out = sum_j exp(s_j) v_j / (sum_j exp(s_j) + exp(sink[hq]))``.
    k_cache, v_cache : torch.Tensor, optional
        Paged KV cache ``(num_blocks, Hk, block_size, D)`` with the same dtype
        and device as ``q``. Requires ragged 3-D ``q`` with ``cu_seqlens_q``,
        ``block_tables`` and ``prefix_lens``, and ``cu_seqlens_k=None``. For
        sequence ``b`` key ``j`` is read from the cache when
        ``j < prefix_lens[b]`` (block ``block_tables[b, j // block_size]``,
        offset ``j % block_size``) and from the suffix rows ``k`` / ``v``
        afterwards (suffix rows align 1:1 with the query rows of the sequence).
    block_tables : torch.Tensor, optional
        int32/int64 ``(B, max_blocks)`` physical block ids per sequence.
    prefix_lens : torch.Tensor, optional
        int32/int64 ``(B,)`` cached prefix token count per sequence.
    kv_splits : int, optional
        Number of KV-tile splits (>1 enables split-K over KV tiles, paged ragged
        inputs only). Partials are combined by a reduction kernel; useful for
        short suffix queries over long cached prefixes where the default grid
        has too few CTAs to fill the GPU.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``q``.

    Returns
    -------
    torch.Tensor
        Attention output with the same shape, dtype and device as ``q``.
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    return call_with_stream(
        stream,
        _ext.get_namespace().attention_prefill,
        q,
        k,
        v,
        bool(is_causal),
        float(sm_scale),
        cu_seqlens_q,
        cu_seqlens_k,
        sink,
        k_cache,
        v_cache,
        block_tables,
        prefix_lens,
        int(kv_splits),
    )
