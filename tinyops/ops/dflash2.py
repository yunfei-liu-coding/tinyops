"""DFlash2 draft-model fused helpers."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def dflash2_grouped_conv(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    num_groups: int,
    group_size: int,
    taps: int,
    delta_offset: int = 0,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Dynamic grouped depthwise causal conv over a draft block (single kernel)."""
    return call_with_stream(
        stream,
        _ext.get_namespace().dflash2_grouped_conv,
        x,
        delta,
        base,
        int(num_groups),
        int(group_size),
        int(taps),
        int(delta_offset),
    )


def dflash2_conv_add_norm(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    num_groups: int,
    group_size: int,
    taps: int,
    eps: float,
    delta_offset: int = 0,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused grouped conv + residual add + RMSNorm: returns ``(h, updated)``."""
    return call_with_stream(
        stream,
        _ext.get_namespace().dflash2_conv_add_norm,
        x,
        delta,
        base,
        residual,
        norm_weight,
        int(num_groups),
        int(group_size),
        int(taps),
        float(eps),
        int(delta_offset),
    )


def dflash2_selector_walk(
    unary: torch.Tensor,
    cand_ids: torch.Tensor,
    h_sel: torch.Tensor,
    pred_q: torch.Tensor,
    pred_scale: torch.Tensor,
    succ_q: torch.Tensor,
    succ_scale: torch.Tensor,
    anchor: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Fused greedy candidate-selector walk; returns int64 ``(num_pred,)`` tokens."""
    return call_with_stream(
        stream,
        _ext.get_namespace().dflash2_selector_walk,
        unary,
        cand_ids,
        h_sel,
        pred_q,
        pred_scale,
        succ_q,
        succ_scale,
        anchor,
    )


def dflash2_block_write_kv(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    prefix_t: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Write a draft block's K/V rows into the draft cache at ``prefix_t[0] + b``."""
    call_with_stream(
        stream,
        _ext.get_namespace().dflash2_block_write_kv,
        k_cache,
        v_cache,
        k_blk,
        v_blk,
        prefix_t,
    )
