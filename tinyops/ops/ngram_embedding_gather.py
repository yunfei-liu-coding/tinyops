"""Qwen4 PLE n-gram embedding gather + scale + flatten."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def _can_stage_host(weight: torch.Tensor, ids: torch.Tensor, vocab_start: int, vocab_end: int) -> bool:
    return (
        weight.device.type == "cpu"
        and ids.device.type == "cuda"
        and not weight.is_pinned()
        and not torch.cuda.is_current_stream_capturing()
        and weight.is_contiguous()
        and weight.dim() == 2
        and weight.size(1) > 0
        and ids.is_contiguous()
        and ids.dim() >= 1
        and ids.size(-1) > 0
        and ids.dtype in (torch.int32, torch.int64)
        and vocab_start >= 0
        and vocab_end >= vocab_start
        and vocab_end - vocab_start <= weight.size(0)
    )


def _gather_from_pageable_host(
    weight: torch.Tensor,
    ids: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
    weight_scale: float,
) -> torch.Tensor:
    """Stage this shard's distinct rows of a pageable/mmap table through pinned memory.

    Mirrors sglang's ``Qwen4ExpPinnedHostEmbedding._stage_rows`` for the
    file-backed offload backend: ids are copied to the host once, only the
    referenced rows are gathered into pinned memory and transferred to the
    device, and ids are remapped into that compact table (out-of-shard ids map
    to -1 and still produce zero rows).
    """
    flat_ids = ids.reshape(-1)
    ids_host = flat_ids.to(device="cpu", dtype=torch.int64)
    in_range = (ids_host >= vocab_start) & (ids_host < vocab_end)
    local = ids_host[in_range] - vocab_start
    if local.numel():
        rows, inverse = torch.unique(local, return_inverse=True)
    else:
        rows = torch.zeros(1, dtype=torch.int64)
        inverse = torch.empty(0, dtype=torch.int64)
    # Stage raw bytes so any table dtype (including float8_e4m3fn) round-trips.
    staged_host = weight.view(torch.uint8).index_select(0, rows).pin_memory()
    local_ids = torch.full_like(ids_host, -1)
    if inverse.numel():
        local_ids[in_range] = inverse
    local_ids = local_ids.reshape(ids.shape)

    # Blocking copies keep the temporary pinned buffers alive until the copy
    # completes; the gather kernel then runs on the current (target) stream.
    staged = staged_host.to(device=ids.device).view(weight.dtype)
    local_ids_dev = local_ids.pin_memory().to(device=ids.device)
    return _ext.get_namespace().ngram_embedding_gather(
        staged, local_ids_dev, 0, int(rows.numel()), float(weight_scale)
    )


def _dispatch(
    weight: torch.Tensor,
    ids: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
    weight_scale: float,
) -> torch.Tensor:
    if _can_stage_host(weight, ids, vocab_start, vocab_end):
        return _gather_from_pageable_host(weight, ids, vocab_start, vocab_end, weight_scale)
    return _ext.get_namespace().ngram_embedding_gather(
        weight, ids, int(vocab_start), int(vocab_end), float(weight_scale)
    )


def ngram_embedding_gather(
    weight: torch.Tensor,
    ids: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
    weight_scale: float = 1.0,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Gather n-gram head embeddings, mask TP out-of-shard ids, scale and flatten.

    Equivalent to sglang's Qwen4 PLE lookup::

        embeddings = ngram_embedding(lookup_ids)            # (..., heads, head_dim)
        embeddings = embeddings * ngram_embedding.weight_scale
        embeddings = embeddings.flatten(start_dim=-2)       # (..., heads * head_dim)

    where ids outside this rank's TP shard ``[vocab_start, vocab_end)`` produce
    an all-zero row, and in-range ids read ``weight[id - vocab_start]``. The
    multiply is done in fp32 and rounded once to the output dtype.

    Offloaded host tables
    ---------------------
    ``weight`` may live on the CPU while ``ids`` are on CUDA:

    - **pinned host table** (``weight.is_pinned()``): the CUDA kernel reads rows
      directly through UVA (zero-copy), no staging, CUDA Graph compatible;
    - **pageable / file-backed mmap table**: only the distinct in-shard rows
      referenced by ``ids`` are gathered on the host, moved through pinned
      memory and remapped into a compact device table (one host sync, intended
      for prefill-sized gathers; not usable inside CUDA Graph capture).

    With CPU ids the table may be any CPU tensor (including a ``torch.from_file``
    mmap view) and the output is a CPU tensor.

    Parameters
    ----------
    weight : torch.Tensor
        Contiguous ``(num_rows, head_dim)`` embedding table on CPU or CUDA
        (float32, float16, bfloat16 or float8_e4m3fn). ``num_rows`` must be at
        least ``vocab_end - vocab_start`` (padding rows are allowed).
    ids : torch.Tensor
        Contiguous int32/int64 tensor on CPU or CUDA (CUDA ids allow a CPU
        offloaded table) with at least 1 dimension; the last dimension is the
        number of heads.
    vocab_start : int
        Inclusive start of this rank's global vocab shard (>= 0).
    vocab_end : int
        Exclusive end of this rank's global vocab shard (>= ``vocab_start``).
    weight_scale : float
        Per-tensor dequantization / scaling factor applied to every gathered
        element (default 1.0).
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream.

    Returns
    -------
    torch.Tensor
        A newly allocated contiguous tensor with shape
        ``ids.shape[:-1] + (heads * head_dim,)`` on ``ids.device``. The dtype is
        ``bfloat16`` for a ``float8_e4m3fn`` table (dequantized, matching
        sglang's ``output_dtype=torch.bfloat16``) and ``weight.dtype`` otherwise.
    """
    return call_with_stream(
        stream, _dispatch, weight, ids, vocab_start, vocab_end, weight_scale
    )
