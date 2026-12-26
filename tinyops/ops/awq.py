"""AWQ int4 weight format: nibble pack/unpack, quantization and dequantization."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def pack_int4(
    x: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Pack int4 values (stored in int8 / uint8) into AWQ int32 format.

    The last dimension ``K`` must be a multiple of 8; each group of 8
    consecutive values becomes one int32 using AWQ's nibble order: output
    column ``c`` (0..7) lives in nibble ``(c & 1) * 4 + (c >> 1)``. Only the
    low 4 bits of each input value are used.

    Returns an ``int32`` tensor of shape ``x.shape[:-1] + (K // 8,)``.
    """
    return call_with_stream(stream, _ext.get_namespace().pack_int4, x)


def unpack_int4(
    packed: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Unpack AWQ int32 nibbles back to int8 values in ``[0, 15]``.

    Inverse of :func:`pack_int4`: returns an ``int8`` tensor of shape
    ``packed.shape[:-1] + (8 * packed.shape[-1],)`` in the original order.
    """
    return call_with_stream(stream, _ext.get_namespace().unpack_int4, packed)


def quantize_awq_weight(
    w: torch.Tensor,
    group_size: int = 128,
    *,
    symmetric: bool = False,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2-D weight ``(N, K)`` into the AWQ int4 format.

    Per group ``g`` (``group_size`` input channels) and output channel ``n``,
    computed in fp32 with the scale rounded to ``w``'s dtype before use::

        asymmetric: scale = max(max - min, 1e-5) / 15
                    zp    = clamp(round(-min / scale), 0, 15)
        symmetric : scale = max(max(|min|, |max|), 1e-8) / 7
                    zp    = 8
        q = clamp(round(w / scale) + zp, 0, 15)

    Parameters
    ----------
    w : torch.Tensor
        Contiguous 2-D ``(N, K)`` tensor (float32 / float16 / bfloat16) on CPU
        or CUDA; ``N % 8 == 0`` and ``K % group_size == 0``.
    group_size : int
        Number of input channels sharing one scale / zero point (default 128).
    symmetric : bool
        Use symmetric quantization (zero point fixed at 8).

    Returns
    -------
    tuple of torch.Tensor
        ``(qweight, scales, qzeros)`` with shapes ``(K, N // 8)`` int32,
        ``(K // group_size, N)`` (``w``'s dtype) and ``(K // group_size, N // 8)``
        int32.
    """
    return call_with_stream(
        stream, _ext.get_namespace().quantize_awq_weight, w, group_size, symmetric
    )


def awq_dequantize(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Dequantize AWQ int4 weights: ``out[k, n] = (q[k, n] - zp[k // G, n]) * scale``.

    Parameters
    ----------
    qweight : torch.Tensor
        Contiguous ``int32`` tensor ``(K, N // 8)``.
    scales : torch.Tensor
        Contiguous ``(K // G, N)`` tensor (float32 / float16 / bfloat16) on the
        same device; the group size ``G`` is inferred as ``K // scales.shape[0]``.
    qzeros : torch.Tensor
        Contiguous ``int32`` tensor ``(K // G, N // 8)`` on the same device.

    Returns
    -------
    torch.Tensor
        Newly allocated ``(K, N)`` tensor with ``scales``' dtype.
    """
    return call_with_stream(
        stream, _ext.get_namespace().awq_dequantize, qweight, scales, qzeros
    )
