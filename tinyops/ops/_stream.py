"""Explicit CUDA stream support for the Python operator wrappers."""
from __future__ import annotations

from typing import Any, Callable, Optional, TypeVar

import torch

T = TypeVar("T")


def call_with_stream(
    stream: Optional[torch.cuda.Stream],
    fn: Callable[..., T],
    *args: Any,
    **kwargs: Any,
) -> T:
    """Invoke ``fn(*args, **kwargs)`` on ``stream`` (``None`` = current stream).

    The C++ kernels enqueue on ``at::cuda::getCurrentCUDAStream()``, so switching
    the current stream around the call is enough. ``stream`` must belong to the
    same CUDA device as the input tensors.
    """
    if stream is None:
        return fn(*args, **kwargs)
    if not isinstance(stream, torch.cuda.Stream):
        raise TypeError(
            f"stream must be a torch.cuda.Stream or None, got {type(stream).__name__}"
        )
    with torch.cuda.stream(stream):
        return fn(*args, **kwargs)
