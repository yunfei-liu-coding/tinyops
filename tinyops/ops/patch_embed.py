"""Vision patch embedding: non-overlapping Conv3d / Conv2d lowered to GEMM."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def patch_embed(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Patchify an image / video tensor with a non-overlapping Conv kernel.

    Because ``kernel_size == stride`` the convolution is an exact patch
    flattening followed by a linear projection (delegated to :func:`linear`).

    Three layouts are accepted:

    - **flattened patches** ``x (N, K)`` or ``x (N, C, kT, kH, kW)`` with
      ``weight (out, K)`` or ``weight (out, C, kT, kH, kW)`` -> ``(N, out)``;
      this matches Qwen3-VL ``patch_embed`` (Conv3d ``2 x 16 x 16``).
    - **2-D images** ``x (B, C, H, W)`` with ``weight (out, C, kh, kw)`` and
      ``H % kh == 0, W % kw == 0`` -> ``(B, (H / kh) * (W / kw), out)``
      (im2col on CUDA then GEMM; matches SigLIP ``14 x 14`` stride ``14``).

    Parameters
    ----------
    x : torch.Tensor
        Contiguous float32 / float16 / bfloat16 tensor on CPU or CUDA.
    weight : torch.Tensor
        Contiguous tensor with the same dtype and device as ``x``.
    bias : torch.Tensor, optional
        Contiguous ``(out,)`` bias with the same dtype and device as ``x``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``x``.

    Returns
    -------
    torch.Tensor
        Newly allocated patch features.
    """
    return call_with_stream(stream, _ext.get_namespace().patch_embed, x, weight, bias)
