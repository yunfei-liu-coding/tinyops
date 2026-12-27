"""Qwen4 fused operators (QK norm+RoPE+gate, mHC boundary, KV store, GDN split, sampler)."""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def fused_qk_gemma_rmsnorm_rope_gate(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    has_gate: bool = True,
    mrope_axis_map: Optional[torch.Tensor] = None,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Fused QK GemmaRMSNorm + partial NeoX RoPE + gate deinterleave.

    Mirrors sglang ``fused_qk_gemma_rmsnorm_rope_gate``. ``q_gate`` is
    ``(T, num_q_heads * (1 + has_gate) * D)``; each query head slice is
    Gemma-normalized (``x * rsqrt(mean(x^2) + eps) * (1 + w)``), rotated over
    ``rotary_dim`` with per-axis M-RoPE positions, and the optional trailing
    gate slice is copied unchanged. Returns ``(q_out, k_out, gate_out)`` where
    ``gate_out`` is ``None`` when ``has_gate=False``.
    """
    result: List[torch.Tensor] = call_with_stream(
        stream,
        _ext.get_namespace().fused_qk_gemma_rmsnorm_rope_gate,
        q_gate,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        eps,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        has_gate,
        mrope_axis_map,
    )
    q_out, k_out = result[0], result[1]
    gate_out = result[2] if len(result) > 2 else None
    return q_out, k_out, gate_out


def fused_hc_mix(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    eps: float = 1e-6,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused mHC boundary: grouped GemmaRMSNorm followed by ``hc_mix``.

    Equivalent to ``hc_mix(grouped_gemma_rmsnorm(x, norm_weight, hidden, eps),
    w_down, w_up, hc)``; returns ``(normed, mixed)`` so callers can reuse the
    normalized streams.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().fused_hc_mix,
        x,
        norm_weight,
        w_down,
        w_up,
        hc,
        eps,
    )


def rope_norm_store_kv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_ids: torch.Tensor,
    offsets: torch.Tensor,
    q_weight: Optional[torch.Tensor] = None,
    k_weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    qk_norm_policy: int = 0,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused RoPE + optional QK RMSNorm + paged KV cache write.

    ``q`` is ``(T, Hq, D)``, ``k``/``v`` are ``(T, Hk, D)``; ``cos``/``sin`` are
    fp32 ``(T, R)`` or ``(T, 1, R)`` (rotate-half, ``R <= D``). ``qk_norm_policy``
    is 0 (none), 1 (RoPE then RMSNorm) or 2 (RMSNorm then RoPE). Rotated
    (optionally normalized) ``k`` and raw ``v`` are written into
    ``k_cache``/``v_cache`` ``(num_blocks, Hk, block_size, D)`` at
    ``[block_ids[t], :, offsets[t], :]`` (optionally scaled into fp8). Returns
    ``(q_out, k_out)``.
    """
    result: List[torch.Tensor] = call_with_stream(
        stream,
        _ext.get_namespace().rope_norm_store_kv,
        q,
        k,
        v,
        cos,
        sin,
        k_cache,
        v_cache,
        block_ids,
        offsets,
        q_weight,
        k_weight,
        eps,
        qk_norm_policy,
        k_scale,
        v_scale,
    )
    return result[0], result[1]


def fused_qkvzba_split_reshape_cat(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused GDN in_proj split/reshape/cat for the interleaved checkpoint layout.

    Mirrors sglang ``fused_qkvzba_split_reshape_cat``. Returns
    ``(mixed_qkv, z, b, a)``.
    """
    result: List[torch.Tensor] = call_with_stream(
        stream,
        _ext.get_namespace().fused_qkvzba_split_reshape_cat,
        mixed_qkvz,
        mixed_ba,
        num_heads_qk,
        num_heads_v,
        head_qk,
        head_v,
    )
    return result[0], result[1], result[2], result[3]


def fused_sampler(
    logits: torch.Tensor,
    penalty_mask: Optional[torch.Tensor] = None,
    repetition_penalty: float = 0.0,
    temperature: float = 1.0,
    topk: int = 0,
    topp: float = 0.0,
    gumbel_noise: Optional[torch.Tensor] = None,
    seed: int = 0,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Fused sampling: repetition penalty -> temperature -> top-k -> top-p -> sample.

    ``logits`` is ``(B, V)``; ``penalty_mask`` is an optional uint8
    ``(B, ceil(V / 8))`` history bitmask (required when ``repetition_penalty >
    0``). ``temperature <= 0`` selects deterministic argmax; ``topk`` in
    ``(0, V)`` truncates to the k highest scores; ``topp`` in ``(0, 1)`` applies
    nucleus filtering on the softmax over survivors; sampling uses the
    Gumbel-max trick with the provided fp32 ``gumbel_noise`` or deterministic
    hash noise from ``seed``. Returns int32 ``(B, 1)``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().fused_sampler,
        logits,
        penalty_mask,
        repetition_penalty,
        temperature,
        topk,
        topp,
        gumbel_noise,
        seed,
    )
