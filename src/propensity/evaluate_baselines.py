"""Fit on train, evaluate only validation: python -m propensity.evaluate_baselines."""

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from propensity.baselines import (
    GROUP_LABELS,
    EmpiricalRecency,
    load_date,
    recency_groups,
)
from propensity.data import SPLITS, TARGETS, code_hash
from propensity.metrics import evaluate
from propensity.paths import reports_dir


def main():
    root = Path(__file__).resolve().parents[2]
    data = root / "data/processed/hw3"
    reports = reports_dir(root)
    manifest = json.loads((reports / "data_manifest.json").read_text())
    if manifest["code_sha256"] != code_hash():
        raise ValueError(
            "Data preparation code changed; rebuild data before evaluation"
        )
    start = time.perf_counter()
    model = EmpiricalRecency().fit(data)
    fit_seconds = time.perf_counter() - start
    artifact_path = reports / "empirical_recency.json"
    model.save(artifact_path)
    restored = EmpiricalRecency.load(artifact_path)
    for t in TARGETS:
        np.testing.assert_array_equal(
            model.predict(np.arange(1, 15), t), restored.predict(np.arange(1, 15), t)
        )
    records, calibration, timings = [], [], []
    for day in SPLITS["validation"]:
        tick = time.perf_counter()
        frame = load_date(data, "validation", day)
        read_seconds = time.perf_counter() - tick
        ids = frame["user_id"].to_numpy()
        recency = frame["recency_days"].to_numpy()
        groups = recency_groups(recency)
        tick = time.perf_counter()
        rank = -recency
        predictions = {t: model.predict(recency, t) for t in TARGETS}
        predict_seconds = time.perf_counter() - tick
        metric_start = time.perf_counter()
        for target in TARGETS:
            y = frame[target].to_numpy()
            p = predictions[target]
            for name, scores, probabilities in [
                ("recency_ranking", rank, None),
                ("empirical_recency", p, p),
                (
                    "constant_train_rate",
                    np.full(len(y), model.artifact["priors"][target]),
                    np.full(len(y), model.artifact["priors"][target]),
                ),
            ]:
                records.append(
                    {
                        "model": name,
                        "target": target,
                        "prediction_date": str(day),
                        **evaluate(y, scores, ids, probabilities),
                    }
                )
            for group, label in enumerate(GROUP_LABELS):
                mask = groups == group
                calibration.append(
                    {
                        "target": target,
                        "prediction_date": str(day),
                        "recency_group": label,
                        "rows": int(mask.sum()),
                        "positives": int(y[mask].sum()),
                        "predicted_probability": float(p[mask][0])
                        if mask.any()
                        else None,
                        "observed_rate": float(y[mask].mean()) if mask.any() else None,
                    }
                )
        timings.append(
            {
                "prediction_date": str(day),
                "rows": frame.height,
                "read_join_seconds": read_seconds,
                "predict_four_targets_seconds": predict_seconds,
                "metrics_seconds": time.perf_counter() - metric_start,
            }
        )
        print(f"validation {day}: {frame.height:,} users", flush=True)
    daily = pd.DataFrame(records)
    daily.to_csv(reports / "baseline_validation_daily.csv", index=False)
    metrics = [
        "ap",
        "roc_auc",
        "precision_at_5pct",
        "precision_at_10pct",
        "lift_at_5pct",
        "lift_at_10pct",
        "log_loss",
        "brier",
        "mean_probability",
        "target_rate",
    ]
    summary = daily.groupby(["model", "target"], sort=False)[metrics].agg(
        ["mean", "std", "min", "max"]
    )
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(
        reports / "baseline_validation_summary.csv", index=False
    )
    pd.DataFrame(calibration).to_csv(
        reports / "baseline_calibration_by_group.csv", index=False
    )
    pd.DataFrame(timings).to_csv(reports / "baseline_timings.csv", index=False)
    run = {
        "fit_seconds": fit_seconds,
        "total_seconds": time.perf_counter() - start,
        "evaluated_split": "validation",
        "test_evaluated": False,
        "calibration_split_used": False,
        "selection": "fixed EDA groups [1,3,7,14]; prior strength 20, no validation tuning",
        "top_k": "ceil(n*fraction); equal scores ordered by SplitMix64(user_id+42), then user_id",
        "summary": "unweighted mean/std/min/max of daily metrics; std is not a confidence interval",
        "probability_metrics": "only empirical_recency and constant_train_rate; raw -recency is not a probability",
        "data_code_sha256": manifest["code_sha256"],
        "code_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                Path(__file__).with_name("baselines.py"),
                Path(__file__).with_name("metrics.py"),
            ]
        },
        "python": platform.python_version(),
    }
    (reports / "baseline_run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(summary[["ap_mean", "lift_at_10pct_mean", "brier_mean"]].to_string())


if __name__ == "__main__":
    main()
