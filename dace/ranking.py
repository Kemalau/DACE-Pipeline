"""Per-coordinate scores. Rows are prompts, columns are flattened MLP channels."""

import numpy as np


def scores_for(delta, gradient):
    if delta.shape != gradient.shape or delta.ndim != 2 or not delta.size:
        raise ValueError("Expected paired nonempty matrices")
    product = delta * gradient
    if not np.isfinite(product).all():
        raise ValueError("Non-finite discovery values")

    return {"dace": np.maximum(product.mean(0), 0) * (product > 0).mean(0) ** 2}


def top_positive(scores, k):
    """Break ties by flattened coordinate and never pad with zero scores."""
    if not 1 <= k <= scores.size or not np.isfinite(scores).all():
        raise ValueError("Invalid k or non-finite scores")
    indices = np.argsort(-scores, kind="stable")[:k]
    if scores[indices[-1]] <= 0:
        raise ValueError("Not enough positive coordinates. Reduce --k.")
    return indices
