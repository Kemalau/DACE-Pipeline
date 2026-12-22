"""Teacher-forced edits on right-padded examples, independent of hook call count."""

from .attribution import NDEC
from .protocol import DOSE

RETENTION_SCALE = -DOSE


def retention_edit(x, vector, items):
    """Apply a pre-scaled channel vector on each prompt and up to NDEC answer inputs."""
    if len(items) != x.shape[0]:
        raise ValueError("Retention batch size mismatch")
    edited = x.clone()
    for row, (tokens, prompt_len) in zip(edited, items, strict=True):
        if not 0 < prompt_len <= len(tokens) <= x.shape[1]:
            raise ValueError("Inconsistent retention sequence length")
        end = min(len(tokens), prompt_len + NDEC)
        row[:end] = (row[:end].float() + vector).to(x.dtype)
    return edited
