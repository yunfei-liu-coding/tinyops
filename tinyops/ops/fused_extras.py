"""Qwen4 decode-path fused helpers (SwiGLU+quant split, MoE finalize, paged KV write)."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def silu_and_mul_quant_split(
    gate_up: torch.Tensor,
    inter: int,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """SwiGLU + per-token int8 quantization from a concatenated ``(..., 2*inter)`` tensor.

    Equivalent to ``silu_and_mul_quant(gate_up[..., :inter], gate_up[..., inter:])``
    without materializing the two contiguous halves.
    """
    return call_with_stream(
        stream, _ext.get_namespace().silu_and_mul_quant_split, gate_up, int(inter)
    )


def linear_w8a8_swiglu_quant(
    x: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    sw: torch.Tensor,
    max_buf: torch.Tensor,
    counter: torch.Tensor,
    inter: int,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused W8A8 gate_up GEMV + SwiGLU + per-token int8 quantize.

    ``x`` is ``(M, K)`` with ``1 <= M <= 8``; ``wq`` int8 ``(2*inter, K)`` and
    ``ws`` float32 ``(2*inter,)``. ``sw`` (float32 ``(>=M, inter)``), ``max_buf``
    and ``counter`` (int32 ``(>=M,)``, zero-initialized) are persistent
    workspaces reset by the kernel itself.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().linear_w8a8_swiglu_quant,
        x,
        wq,
        ws,
        sw,
        max_buf,
        counter,
        int(inter),
    )


def moe_finalize_shared(
    down: torch.Tensor,
    topk_weights: torch.Tensor,
    shared: torch.Tensor,
    x: torch.Tensor,
    gate_w: torch.Tensor,
    topk: int,
    num_tokens: int,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Fused MoE epilogue: assignment-order routed sum + shared-expert gate + add."""
    return call_with_stream(
        stream,
        _ext.get_namespace().moe_finalize_shared,
        down,
        topk_weights,
        shared,
        x,
        gate_w,
        int(topk),
        int(num_tokens),
    )


def kv_cache_write_pos(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    positions: torch.Tensor,
    block_size: int,
    seq_lens: Optional[torch.Tensor] = None,
    seq_len: int = -1,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Paged KV scatter write from token positions (identity block table)."""
    call_with_stream(
        stream,
        _ext.get_namespace().kv_cache_write_pos,
        k,
        v,
        k_cache,
        v_cache,
        positions,
        int(block_size),
        seq_lens,
        int(seq_len),
    )


def batch_copy(
    dst: list[torch.Tensor],
    src: list[torch.Tensor],
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Copy a batch of contiguous, 16-byte-aligned tensors in one kernel."""
    call_with_stream(stream, _ext.get_namespace().batch_copy, dst, src)
