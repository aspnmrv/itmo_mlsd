"""Train-only empirical recency probabilities and recency ranking."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from propensity.data import KEYS, SPLITS, TARGETS

GROUP_LABELS = ["1", "2–3", "4–7", "8–14"]
UPPER_BOUNDS = [1, 3, 7, 14]
PRIOR_STRENGTH = 20.0


def recency_groups(recency):
    values = np.asarray(recency, dtype=float)
    if not np.isfinite(values).all() or np.any((values < 1) | (values > 14)):
        raise ValueError("Recency must be in 1..14 days")
    return np.searchsorted(UPPER_BOUNDS, values, side="left")


def load_date(data_dir: Path, split: str, day) -> pl.DataFrame:
    path = data_dir / split / str(day)
    features = pl.read_parquet(
        path / "features.parquet", columns=[*KEYS, "recency_days"]
    )
    labels = pl.read_parquet(path / "targets.parquet")
    frame = features.join(labels, on=KEYS, how="inner", validate="1:1").sort("user_id")
    if frame.height != features.height or frame.height != labels.height:
        raise ValueError("Feature/label keys differ")
    return frame


class EmpiricalRecency:
    """Fixed EDA groups, rates smoothed toward the train prior (20 pseudo-examples)."""

    def __init__(self):
        self.artifact = None

    def fit(self, data_dir: Path):
        counts = np.zeros(4, dtype=np.int64)
        positives = {target: np.zeros(4, dtype=np.int64) for target in TARGETS}
        for day in SPLITS["train"]:
            frame = load_date(data_dir, "train", day)
            groups = recency_groups(frame["recency_days"].to_numpy())
            counts += np.bincount(groups, minlength=4)
            for target in TARGETS:
                positives[target] += np.bincount(
                    groups, weights=frame[target].to_numpy(), minlength=4
                ).astype(np.int64)
        if not counts.sum():
            raise ValueError("Empty train split")
        priors = {t: float(positives[t].sum() / counts.sum()) for t in TARGETS}
        self.artifact = {
            "version": 1,
            "train_dates": [str(d) for d in SPLITS["train"]],
            "group_labels": GROUP_LABELS,
            "upper_bounds": UPPER_BOUNDS,
            "prior_strength": PRIOR_STRENGTH,
            "counts": counts.tolist(),
            "priors": priors,
            "positives": {t: positives[t].tolist() for t in TARGETS},
            "probabilities": {
                t: (
                    (positives[t] + PRIOR_STRENGTH * priors[t])
                    / (counts + PRIOR_STRENGTH)
                ).tolist()
                for t in TARGETS
            },
        }
        return self

    def predict(self, recency, target):
        if self.artifact is None:
            raise ValueError("Model is not fitted")
        return np.asarray(self.artifact["probabilities"][target])[
            recency_groups(recency)
        ]

    def save(self, path: Path):
        path.write_text(json.dumps(self.artifact, indent=2, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: Path):
        model = cls()
        model.artifact = json.loads(path.read_text())
        if model.artifact["upper_bounds"] != UPPER_BOUNDS:
            raise ValueError("Unsupported recency groups")
        return model
