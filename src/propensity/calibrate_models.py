"""Choose calibration with user-disjoint folds, freeze models before test."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, log_loss

from propensity.baselines import EmpiricalRecency
from propensity.data import SPLITS, TARGETS
from propensity.metrics import tie_keys
from propensity.modeling import apply_sigmoid, fit_sigmoid, load_full_date
from propensity.paths import models_dir, reports_dir


def main():
    root = Path(__file__).resolve().parents[2]
    reports = reports_dir(root)
    data = root / "data/processed/hw3"
    metadata = json.loads((reports / "model_selection.json").read_text())
    if (reports / "test_daily.csv").exists():
        raise RuntimeError(
            "Test already evaluated; do not recalibrate against known test"
        )
    features = metadata["features"]
    models = {}
    for target in TARGETS:
        path = models_dir(root) / f"{target}.cbm"
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == metadata["selection"][target]["model_sha256"]
        )
        models[target] = CatBoostClassifier()
        models[target].load_model(path)
    empirical = EmpiricalRecency.load(reports / "empirical_recency_sampled.json")
    chunks = []
    for day in SPLITS["calibration"]:
        frame = load_full_date(data, "calibration", day)
        values = {"user_id": frame["user_id"].to_numpy(), "date": str(day)}
        for target in TARGETS:
            values[target] = frame[target].to_numpy()
            values[f"{target}_catboost"] = models[target].predict(
                frame.select(features).to_numpy(),
                prediction_type="RawFormulaVal",
                thread_count=4,
            )
            values[f"{target}_empirical"] = logit(
                empirical.predict(frame["recency_days"].to_numpy(), target)
            )
        chunks.append(pd.DataFrame(values))
    calibration = pd.concat(chunks, ignore_index=True)
    folds = tie_keys(calibration.user_id.to_numpy()) % np.uint64(3)
    selected = {}
    cv_rows = []
    for family in ("catboost", "empirical"):
        selected[family] = {}
        for target in TARGETS:
            raw = calibration[f"{target}_{family}"].to_numpy()
            y = calibration[target].to_numpy()
            oof = np.empty(len(y))
            for fold in range(3):
                train = folds != fold
                holdout = ~train
                params = fit_sigmoid(raw[train], y[train])
                oof[holdout] = apply_sigmoid(raw[holdout], params)
            rows = []
            for day in calibration.date.unique():
                mask = calibration.date.to_numpy() == day
                p_raw = expit(raw[mask])
                row = {
                    "family": family,
                    "target": target,
                    "date": day,
                    "raw_log_loss": log_loss(y[mask], p_raw, labels=[0, 1]),
                    "oof_log_loss": log_loss(y[mask], oof[mask], labels=[0, 1]),
                    "raw_brier": brier_score_loss(y[mask], p_raw),
                    "oof_brier": brier_score_loss(y[mask], oof[mask]),
                }
                rows.append(row)
                cv_rows.append(row)
            mean = pd.DataFrame(rows).select_dtypes("number").mean()
            enabled = bool(
                mean.oof_log_loss <= 0.995 * mean.raw_log_loss
                and mean.oof_brier <= mean.raw_brier
            )
            params = (
                fit_sigmoid(raw, y) if enabled else {"slope": 1.0, "intercept": 0.0}
            )
            selected[family][target] = {
                "enabled": enabled,
                **params,
                "oof_log_loss_gain": float(1 - mean.oof_log_loss / mean.raw_log_loss),
            }
            print(
                f"{family} {target}: calibration={enabled}, OOF LogLoss gain={1 - mean.oof_log_loss / mean.raw_log_loss:.2%}",
                flush=True,
            )
    pd.DataFrame(cv_rows).to_csv(reports / "calibration_cv.csv", index=False)
    frozen = {
        "models": metadata["selection"],
        "features": features,
        "calibrators": selected,
        "empirical_sha256": hashlib.sha256(
            (reports / "empirical_recency_sampled.json").read_bytes()
        ).hexdigest(),
        "plan_sha256": hashlib.sha256(
            (reports / "model_experiment_plan.json").read_bytes()
        ).hexdigest(),
        "calibration_dates": [str(d) for d in SPLITS["calibration"]],
        "calibration_validation": "3 folds by hashed user_id, same users never in fit and holdout; same dates in both, not a future temporal estimate",
        "test_evaluated": False,
    }
    (reports / "frozen_models.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print("Frozen configuration saved before accessing test", flush=True)


if __name__ == "__main__":
    main()
