"""Position aggregation for the margin derivative in Eq. (3)."""

import torch

NDEC = 32


def window_gradient(grad, items):
    """Sum already-weighted candidate gradients over actual input positions.

    Both collators right-pad teacher-forced sequences. Each item is a pair
    (unpadded token IDs, prompt length). Slice before the FP32 reduction so
    padding and response positions after the window cannot contribute.
    """
    if grad.ndim != 3 or len(items) != grad.shape[0]:
        raise ValueError("Expected one [positions, channels] gradient per candidate")
    total = grad.new_zeros(grad.shape[-1], dtype=torch.float32)
    for row, (ids, prompt_len) in zip(grad, items, strict=True):
        if not 0 < prompt_len <= len(ids) <= row.shape[0]:
            raise ValueError("Inconsistent prompt or sequence length")
        end = min(len(ids), prompt_len + NDEC)
        total.add_(row[:end].sum(dim=0, dtype=torch.float32))
    return total
