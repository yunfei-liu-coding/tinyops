"""Qwen4 PLE n-gram hash: 3-token context window -> 16 int64 embedding ids."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def qwen4_ngram_hash(
    contexts: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos_token_id: int,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Hash 3-token context windows into Qwen4 PLE n-gram embedding ids.

    Matches sglang's ``kernels/ops/embeddings/qwen4_ngram.py::fused_qwen4_ngram_hash``
    and ``Qwen4ExpNGramEmbedding._hash_contexts`` (fixed 3-token window, 8 heads
    per n-gram, 16 heads total)::

        p1 = eos if t1 == eos else t1
        p2 = eos if (t0 == eos or t1 == eos) else t0
        mixed2 = (t2 * multipliers[0]) ^ (p1 * multipliers[1])   # heads 0..7
        mixed3 = mixed2 ^ (p2 * multipliers[2])                  # heads 8..15
        id[h]  = torch.remainder(mixed, vocab_sizes[h]) + offsets[h]

    Products and xor wrap modulo 2^64 (int64 two's complement). ``remainder``
    follows PyTorch's non-negative modulo semantics, so every id lies in
    ``[offsets[h], offsets[h] + vocab_sizes[h])``.

    Parameters
    ----------
    contexts : torch.Tensor
        Contiguous int64 tensor of shape ``(tokens, 3)`` on CPU or CUDA holding
        the ``(t0, t1, t2)`` history windows (oldest to newest).
    multipliers : torch.Tensor
        Contiguous int64 tensor of shape ``(3,)`` on the same device as
        ``contexts`` (per-position splitmix64-derived odd multipliers).
    vocab_sizes : torch.Tensor
        Contiguous int64 tensor of shape ``(16,)`` on the same device; every
        value must be positive (validated on CPU, not synced on CUDA).
    offsets : torch.Tensor
        Contiguous int64 tensor of shape ``(16,)`` on the same device.
    eos_token_id : int
        End-of-sequence token id; history positions at or before an EOS are
        replaced by it.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream.

    Returns
    -------
    torch.Tensor
        A newly allocated int64 tensor of shape ``(tokens, 16)`` on
        ``contexts``' device.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().qwen4_ngram_hash,
        contexts,
        multipliers,
        vocab_sizes,
        offsets,
        int(eos_token_id),
    )
