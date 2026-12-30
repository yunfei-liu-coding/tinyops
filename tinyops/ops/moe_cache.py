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


def spill_moe_register(
    host_gate_up_qweight: torch.Tensor,
    host_gate_up_scales: torch.Tensor,
    host_down_qweight: torch.Tensor,
    host_down_scales: torch.Tensor,
    ids_host: torch.Tensor,
    x_host: torch.Tensor,
    w_host: torch.Tensor,
    assign_host: torch.Tensor,
    hidden: int,
    inter: int,
    topk: int,
    max_rows: int,
) -> int:
    """Register a layer for spill MoE; returns an opaque layer token."""
    return call_with_stream(
        None,
        _ext.get_namespace().spill_moe_register,
        host_gate_up_qweight,
        host_gate_up_scales,
        host_down_qweight,
        host_down_scales,
        ids_host,
        x_host,
        w_host,
        assign_host,
        int(hidden),
        int(inter),
        int(topk),
        int(max_rows),
    )


def spill_moe_ring(
    token: int,
    ids: torch.Tensor,
    x: torch.Tensor,
    weights: torch.Tensor,
    slot_table: torch.Tensor,
    mapped_out: torch.Tensor,
    weights_out: torch.Tensor,
    stats: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """GPU ring kernel: classify top-k ids, stage inputs to pinned host, signal CPU."""
    call_with_stream(
        stream,
        _ext.get_namespace().spill_moe_ring,
        int(token),
        ids,
        x,
        weights,
        slot_table,
        mapped_out,
        weights_out,
        stats,
    )


def spill_moe_finalize(
    down: torch.Tensor,
    weights: torch.Tensor,
    orig_weights: torch.Tensor,
    shared: torch.Tensor,
    x: torch.Tensor,
    gate_w: torch.Tensor,
    token: int,
    topk: int,
    num_tokens: int,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """GPU fused finalize: wait for the CPU worker, sum top-k in order, gate shared."""
    return call_with_stream(
        stream,
        _ext.get_namespace().spill_moe_finalize,
        down,
        weights,
        orig_weights,
        shared,
        x,
        gate_w,
        int(token),
        int(topk),
        int(num_tokens),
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
    plane_mask: int = 3,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Fetch the missing experts recorded by :func:`moe_cache_remap` into GPU slots.

    Host weight tensors must be contiguous pinned CPU memory in GPU AWQ layout
    ``(E, K, N // 8)`` int32 + ``(E, N)`` float32 scales; GPU slot tensors use
    the same per-slot layout with leading dimension ``S``. ``plane_mask``
    selects the planes to copy: 1 = gate_up only, 2 = down only, 3 = both.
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
        int(plane_mask),
    )
