"""Shared arithmetic policy for scientific tensor calculations."""

from contextlib import contextmanager

import torch


@contextmanager
def _full_precision(device: torch.device):
    """Disable autocast and reduced-precision matmul, restoring settings on exit.

    PyTorch's matmul precision setting is process-wide. Do not call concurrently
    with other threads that change it or depend on a different precision policy.
    """
    backend = torch.backends.cuda.matmul if device.type == "cuda" else torch.backends.mkldnn.matmul
    previous = backend.fp32_precision
    try:
        backend.fp32_precision = "ieee"
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            yield
    finally:
        backend.fp32_precision = previous
