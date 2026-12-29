"""GPU LRU slot cache for host-resident MoE experts."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def moe_cache_remap(
    ids: torch.Tensor,
    expert_slot: torch.Tensor,
    slot_expert: torch.Tensor,
    slot_stamp: torch.Tensor,
    ctl: torch.Tensor,
    job_expert: torch.Tensor,
    job_slot: torch.Tensor,
    stats: Optional[torch.Tensor] = None,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Map expert ids to GPU cache slots and update the LRU cache state.

    ``ids`` is a contiguous 1-D CUDA int32/int64 tensor with at most ``slots``
    elements. The cache state tensors are updated in place; every distinct
    requested expert is either a hit or accepted into a slot. Returns a newly
    allocated int32 tensor of slot ids with the same length as ``ids``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().moe_cache_remap,
        ids,
        expert_slot,
        slot_expert,
        slot_stamp,
        ctl,
        job_expert,
        job_slot,
        stats,
    )


def moe_cache_fill(
    host_gate_up_qweight: torch.Tensor,
    host_gate_up_scales: torch.Tensor,
    host_down_qweight: torch.Tensor,
    host_down_scales: torch.Tensor,
    gate_up_qweight: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_qweight: torch.Tensor,
    down_scales: torch.Tensor,
    job_expert: torch.Tensor,
    job_slot: torch.Tensor,
    ctl: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Fetch the missing experts recorded by :func:`moe_cache_remap` into GPU slots.

    Host weight tensors must be contiguous pinned CPU memory in GPU AWQ layout
    ``(E, K, N // 8)`` int32 + ``(E, N)`` float32 scales; GPU slot tensors use
    the same per-slot layout with leading dimension ``S``.
    """
    call_with_stream(
        stream,
        _ext.get_namespace().moe_cache_fill,
        host_gate_up_qweight,
        host_gate_up_scales,
        host_down_qweight,
        host_down_scales,
        gate_up_qweight,
        gate_up_scales,
        down_qweight,
        down_scales,
        job_expert,
        job_slot,
        ctl,
    )
