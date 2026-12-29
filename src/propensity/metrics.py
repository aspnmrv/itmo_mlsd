"""Daily ranking and probability metrics shared by baseline and ML experiments."""

import math

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


def tie_keys(user_ids):
    """Deterministic SplitMix64 hash; independent of labels and row order."""
    x = np.asarray(user_ids, dtype=np.uint64) + np.uint64(42)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def evaluate(y, scores, user_ids, probabilities=None):
    """Evaluate one date. Top K is exactly ceil(fraction*n), ties use hashed IDs."""
    y = np.asarray(y, dtype=np.int8)
    scores = np.asarray(scores, dtype=float)
    ids = np.asarray(user_ids)
    if not len(y) or len(y) != len(scores) or len(y) != len(ids):
        raise ValueError("Empty or unequal input lengths")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Labels must be binary and scores finite")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Expected one observation per user per date")
    rate = float(y.mean())
    result = {
        "rows": len(y),
        "positives": int(y.sum()),
        "target_rate": rate,
        "ap": float(average_precision_score(y, scores)) if y.sum() else None,
        "roc_auc": float(roc_auc_score(y, scores)) if 0 < y.sum() < len(y) else None,
    }
    order = np.lexsort((ids, tie_keys(ids), -scores))
    for fraction in (0.05, 0.10):
        k = math.ceil(len(y) * fraction)
        precision = float(y[order[:k]].mean())
        name = str(int(100 * fraction))
        result[f"precision_at_{name}pct"] = precision
        result[f"lift_at_{name}pct"] = precision / rate if rate else None
        result[f"selected_{name}pct"] = k
    if probabilities is not None:
        p = np.asarray(probabilities, dtype=float)
        if p.shape != y.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError("Invalid probabilities")
        result.update(
            log_loss=float(log_loss(y, p, labels=[0, 1])),
            brier=float(brier_score_loss(y, p)),
            mean_probability=float(p.mean()),
        )
    return result
