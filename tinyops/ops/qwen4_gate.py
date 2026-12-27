"""Qwen4 PLE gated-value activations (qwen4_gate_value / qwen4_gate_reduce)."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def qwen4_gate_value(
    gate: torch.Tensor,
    value: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Broadcast a scalar gate per (token, stream) and scale the value row.

    Matches sglang's ``kernels/ops/elementwise/qwen4_gate.py::qwen4_gate_value``
    with the input dtype as the rounding dtype (bfloat16 in sglang)::

        g           = gate[t, c, 0]
        magnitude   = max(|g|, 1e-6)                  # not rounded (as in sglang)
        root        = round(sqrt(magnitude))
        transformed = round(root * sign(g))
        activated   = round(sigmoid(transformed))
        out[t, c, h] = cast(activated * value[t, h])

    ``round`` is a round-trip through the input dtype (round-to-nearest-even);
    for float32 it is the identity.

    Parameters
    ----------
    gate : torch.Tensor
        Contiguous ``(tokens, hc, 1)`` tensor on CPU or CUDA (float32, float16
        or bfloat16).
    value : torch.Tensor
        Contiguous ``(tokens, hidden)`` tensor with the same dtype and device
        as ``gate``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream.

    Returns
    -------
    torch.Tensor
        A newly allocated contiguous ``(tokens, hc, hidden)`` tensor with the
        same dtype and device as ``gate``.
    """
    return call_with_stream(stream, _ext.get_namespace().qwen4_gate_value, gate, value)


def qwen4_gate_reduce(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Dot-product gate over ``hidden`` followed by gated value scaling.

    Matches sglang's ``kernels/ops/elementwise/qwen4_gate.py::qwen4_gate_reduce``
    with the input dtype as the rounding dtype (bfloat16 in sglang)::

        product    = round(key[t, c, h] * query[t, c, h])   # per element
        gate       = round(sum_h product)                   # fp32 accumulation
        gate       = round(gate * hidden ** -0.5)
        magnitude  = round(max(|gate|, 1e-6))
        root       = round(sqrt(magnitude))
        transformed= round(root * sign(gate))
        activated  = round(sigmoid(transformed))
        out[t, c, h] = cast(activated * value[t, h])

    Parameters
    ----------
    key : torch.Tensor
        Contiguous ``(tokens, hc, hidden)`` tensor on CPU or CUDA (float32,
        float16 or bfloat16).
    query : torch.Tensor
        Contiguous tensor with the same shape, dtype and device as ``key``.
    value : torch.Tensor
        Contiguous ``(tokens, hidden)`` tensor with the same dtype and device
        as ``key``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream.

    Returns
    -------
    torch.Tensor
        A newly allocated contiguous ``(tokens, hc, hidden)`` tensor with the
        same dtype and device as ``key``.
    """
    return call_with_stream(
        stream, _ext.get_namespace().qwen4_gate_reduce, key, query, value
    )
