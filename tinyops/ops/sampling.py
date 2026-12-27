"""Logits post-processing and sampling pipeline wrappers."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def softmax(x: torch.Tensor, *, stream: Optional[torch.cuda.Stream] = None) -> torch.Tensor:
    """Row-wise softmax over the last dim; returns fp32 with x's shape."""
    return call_with_stream(stream, _ext.get_namespace().softmax, x)


def log_softmax(x: torch.Tensor, *, stream: Optional[torch.cuda.Stream] = None) -> torch.Tensor:
    """Row-wise log-softmax over the last dim; returns fp32 with x's shape."""
    return call_with_stream(stream, _ext.get_namespace().log_softmax, x)


def argmax(x: torch.Tensor, *, stream: Optional[torch.cuda.Stream] = None) -> torch.Tensor:
    """Row-wise argmax over the last dim; returns int32 (rows,), ties -> smaller index."""
    return call_with_stream(stream, _ext.get_namespace().argmax, x)


def top_k(
    x: torch.Tensor, k: int, *, stream: Optional[torch.cuda.Stream] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Row-wise top-k (descending, ties -> smaller index).

    Returns ``(values fp32 (rows, k), indices int32 (rows, k))``.
    """
    return call_with_stream(stream, _ext.get_namespace().top_k, x, k)


def top_k_renorm_probs(
    probs: torch.Tensor, topk: int, *, stream: Optional[torch.cuda.Stream] = None
) -> torch.Tensor:
    """Keep top-k probabilities per row, zero others, renormalize.

    ``topk >= V`` returns a copy of ``probs``.
    """
    return call_with_stream(stream, _ext.get_namespace().top_k_renorm_probs, probs, topk)


def top_p_renorm_probs(
    probs: torch.Tensor, topp: float, *, stream: Optional[torch.cuda.Stream] = None
) -> torch.Tensor:
    """Top-p (nucleus) renormalization over the last dim.

    Keeps the shortest descending prefix whose cumulative probability reaches
    ``topp`` (ties broken by smaller index), zeroes the rest and renormalizes.
    ``topp <= 0`` or ``topp >= 1`` returns a copy of ``probs``.
    """
    return call_with_stream(stream, _ext.get_namespace().top_p_renorm_probs, probs, topp)


def min_p_renorm_prob(
    probs: torch.Tensor, min_p: float, *, stream: Optional[torch.cuda.Stream] = None
) -> torch.Tensor:
    """Min-p renormalization: keep ``p >= min_p * max(p)`` and renormalize.

    ``min_p <= 0`` returns a copy of ``probs``.
    """
    return call_with_stream(stream, _ext.get_namespace().min_p_renorm_prob, probs, min_p)


def sampling_from_probs(
    probs: torch.Tensor,
    uniform_samples: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Deterministic inverse-CDF sampling from probabilities.

    ``uniform_samples`` is contiguous fp32 with one value per row (numel == rows).
    Returns int32 ``(rows, 1)``.
    """
    return call_with_stream(
        stream, _ext.get_namespace().sampling_from_probs, probs, uniform_samples
    )


def sampling_from_logits(
    logits: torch.Tensor,
    uniform_samples: torch.Tensor,
    temperature: float = 1.0,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Temperature softmax + inverse-CDF sampling from logits.

    ``temperature <= 0`` selects deterministic argmax. Returns int32 ``(rows, 1)``.
    """
    return call_with_stream(
        stream, _ext.get_namespace().sampling_from_logits, logits, uniform_samples, temperature
    )
