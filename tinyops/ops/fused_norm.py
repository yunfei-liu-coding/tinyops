"""Fused residual-add RMSNorm and fused QK RMSNorm + RoPE wrappers."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused residual add + RMSNorm.

    ``residual_out = cast_T(float(x) + float(residual))`` and
    ``normed = cast_T(s * rsqrt(mean(s^2) + eps) * weight)`` where ``s`` is the
    unrounded fp32 sum (matching sglang's ``fused_add_rmsnorm``). ``x`` and
    ``residual`` have identical shapes ``(..., D)``; ``weight`` is ``(D,)``.
    Returns ``(normed, residual_out)``.
    """
    return call_with_stream(
        stream, _ext.get_namespace().fused_add_rmsnorm, x, residual, weight, eps
    )


def fused_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float = 1e-6,
    is_neox_style: bool = True,
    rotary_dim: Optional[int] = None,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused QK RMSNorm + RoPE (matching sglang ``fused_qk_norm_rope``).

    ``q`` is ``(T, Hq, D)``, ``k`` is ``(T, Hk, D)``; each head is normalized
    with ``x * rsqrt(mean(x^2) + eps) * weight`` (rounded to the input dtype),
    then the first ``rotary_dim`` channels are rotated with
    ``cos_sin_cache[positions]`` (fp32 ``[cos(rot/2) | sin(rot/2)]``) in NeoX
    rotate-half or GPT-J interleaved style. ``rotary_dim`` defaults to ``D``.
    Returns ``(q_out, k_out)``.
    """
    if rotary_dim is None:
        rotary_dim = q.shape[-1]
    return call_with_stream(
        stream,
        _ext.get_namespace().fused_qk_norm_rope,
        q,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        eps,
        is_neox_style,
        rotary_dim,
    )


def fused_rmsnorm_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Fused RMSNorm followed by SiLU: ``silu(x * rsqrt(mean(x^2)+eps) * weight)``."""
    return call_with_stream(stream, _ext.get_namespace().fused_rmsnorm_silu, x, weight, eps)


def rmsnorm_sigmoid_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1e-5,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Per-row RMSNorm followed by sigmoid gate:
    ``x * rsqrt(mean(x^2)+eps) * sigmoid(gate)``.
    """
    return call_with_stream(stream, _ext.get_namespace().rmsnorm_sigmoid_gate, x, gate, eps)


def gated_residual_rmsnorm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    weight: Optional[torch.Tensor],
    alpha: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-6,
    gain_center: float = 0.0,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Gated residual RMSNorm (flashinfer-compatible).

    ``v = branch * (weight + gain_center)`` when ``weight`` is provided (else
    ``v = branch``), then
    ``out = alpha * residual + beta * (v * rsqrt(mean(v^2) + eps))``.
    ``alpha`` / ``beta`` are float32 ``(H,)``; output has ``residual``'s dtype.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().gated_residual_rmsnorm,
        branch,
        residual,
        weight,
        alpha,
        beta,
        eps,
        gain_center,
    )
