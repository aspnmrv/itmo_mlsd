"""Shared loading, daily sampling and monotone probability calibration."""

from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from propensity.data import KEYS, TARGETS
from propensity.metrics import tie_keys


def load_full_date(data: Path, split: str, day) -> pl.DataFrame:
    directory = data / split / str(day)
    x = pl.read_parquet(directory / "features.parquet")
    y = pl.read_parquet(directory / "targets.parquet")
    frame = x.join(y, on=KEYS, how="inner", validate="1:1").sort("user_id")
    if frame.height != x.height or frame.height != y.height:
        raise ValueError("Feature/target keys differ")
    return frame


def training_mask(ids, day):
    """Approximately 20% daily; date-specific hash, no access to targets."""
    mixed = np.asarray(ids, dtype=np.uint64) ^ np.uint64(day.toordinal() * 1_000_003)
    return tie_keys(mixed) % np.uint64(5) == 0


def get_feature_names(frame):
    return [c for c in frame.columns if c not in [*KEYS, *TARGETS]]


def fit_sigmoid(raw, y):
    """Fit sigmoid(a*logit+b), a>0, via bounded convex binary log loss."""
    z = np.asarray(raw, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(y) != len(z) or len(np.unique(y)) != 2:
        raise ValueError("Calibration needs both classes and matching arrays")

    def objective(params):
        a, b = params
        logits = a * z + b
        residual = expit(logits) - y
        return (
            np.mean(np.logaddexp(0, logits) - y * logits),
            np.array([np.mean(residual * z), np.mean(residual)]),
        )

    fit = minimize(
        objective,
        [1.0, 0.0],
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.01, 20.0), (-20.0, 20.0)],
        options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not fit.success:
        raise RuntimeError(f"Calibration failed: {fit.message}")
    return {"slope": float(fit.x[0]), "intercept": float(fit.x[1])}


def apply_sigmoid(raw, params):
    return expit(params["slope"] * np.asarray(raw) + params["intercept"])
