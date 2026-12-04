"""Train and choose models using validation only; never reads test partitions."""

import gc
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, Pool

from propensity.baselines import (
    GROUP_LABELS,
    PRIOR_STRENGTH,
    UPPER_BOUNDS,
    recency_groups,
)
from propensity.data import SPLITS, TARGETS, code_hash
from propensity.metrics import evaluate
from propensity.modeling import get_feature_names, load_full_date, training_mask
from propensity.paths import data_dir, models_dir, reports_dir

PARAMS = dict(
    iterations=160,
    learning_rate=0.08,
    loss_function="Logloss",
    random_seed=42,
    thread_count=4,
    border_count=64,
    l2_leaf_reg=5,
    boosting_type="Plain",
    allow_writing_files=False,
)


def main():
    root = Path(__file__).resolve().parents[2]
    reports = reports_dir(root)
    data = data_dir(root)
    models = models_dir(root)
    models.mkdir(parents=True, exist_ok=True)
    if (reports / "test_daily.csv").exists():
        raise RuntimeError(
            "Final test already evaluated; do not overwrite selected models"
        )
    manifest = json.loads((reports / "data_manifest.json").read_text())
    if manifest["code_sha256"] != code_hash():
        raise ValueError("Rebuild prepared data after changing feature code")
    plan = {
        "candidates": [{"depth": 4, **PARAMS}, {"depth": 6, **PARAMS}],
        "selection": "largest mean daily validation AP, then Lift@10%, then shallower depth",
        "train_sampling": "20% hash sample separately for each date, no label stratification",
        "evaluation_sampling": "full population each date",
        "calibration_selection": "3 user-disjoint folds within calibration; apply sigmoid if mean daily OOF LogLoss improves >=0.5% and Brier does not increase",
        "test_gate": "each target: AP and Lift@10% >=1.05 times strongest recency baseline; LogLoss and Brier <=1.01 times selected empirical baseline",
        "test_policy": "split correction after review; February test previously inspected in hw3; unchanged candidates and selection rules, no tuning on test",
    }
    (reports / "model_experiment_plan.json").write_text(
        json.dumps(plan, indent=2) + "\n"
    )
    started = time.perf_counter()
    chunks = []
    sample_rows = []
    for day in SPLITS["train"]:
        frame = load_full_date(data, "train", day)
        frame = frame.filter(pl.Series(training_mask(frame["user_id"].to_numpy(), day)))
        sample_rows.append(
            {
                "prediction_date": str(day),
                "rows": frame.height,
                **{f"{t}_positives": frame[t].sum() for t in TARGETS},
                **{f"{t}_rate": frame[t].mean() for t in TARGETS},
            }
        )
        chunks.append(frame)
    train = pl.concat(chunks)
    del chunks, frame
    gc.collect()
    features = get_feature_names(train)
    x = np.ascontiguousarray(train.select(features).to_numpy(), dtype=np.float32)
    ys = {t: train[t].to_numpy() for t in TARGETS}
    groups = recency_groups(train["recency_days"].to_numpy())
    counts = np.bincount(groups, minlength=4)
    positives = {
        t: np.bincount(groups, weights=ys[t], minlength=4).astype(int) for t in TARGETS
    }
    priors = {t: float(ys[t].mean()) for t in TARGETS}
    artifact = {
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
                (positives[t] + PRIOR_STRENGTH * priors[t]) / (counts + PRIOR_STRENGTH)
            ).tolist()
            for t in TARGETS
        },
    }
    (reports / "empirical_recency_sampled.json").write_text(
        json.dumps(artifact, indent=2) + "\n"
    )
    pd.DataFrame(sample_rows).to_csv(
        reports / "training_sample_summary.csv", index=False
    )
    train_rows = train.height
    del train, groups
    gc.collect()
    records = []
    selection = {}
    importance = []
    fit_times = []
    print(
        f"Training sample: {train_rows:,} rows, matrix {x.nbytes / 2**20:.1f} MiB",
        flush=True,
    )
    for target in TARGETS:
        pool = Pool(x, ys[target], feature_names=features, thread_count=4)
        candidates = []
        for depth in (4, 6):
            tick = time.perf_counter()
            model = CatBoostClassifier(depth=depth, **PARAMS)
            model.fit(pool, verbose=40)
            elapsed = time.perf_counter() - tick
            path = models / f"{target}_depth{depth}.cbm"
            model.save_model(path)
            candidate_records = []
            for day in SPLITS["validation"]:
                frame = load_full_date(data, "validation", day)
                raw = model.predict(
                    frame.select(features).to_numpy(),
                    prediction_type="RawFormulaVal",
                    thread_count=4,
                )
                from scipy.special import expit

                result = {
                    "target": target,
                    "depth": depth,
                    "prediction_date": str(day),
                    **evaluate(
                        frame[target].to_numpy(),
                        raw,
                        frame["user_id"].to_numpy(),
                        expit(raw),
                    ),
                }
                candidate_records.append(result)
                records.append(result)
            ap = float(np.mean([r["ap"] for r in candidate_records]))
            lift = float(np.mean([r["lift_at_10pct"] for r in candidate_records]))
            candidates.append((ap, lift, -depth, path, model))
            fit_times.append({"target": target, "depth": depth, "fit_seconds": elapsed})
            print(
                f"{target} depth={depth}: validation AP={ap:.5f}, Lift@10%={lift:.3f}, fit={elapsed:.1f}s",
                flush=True,
            )
        best = max(candidates, key=lambda c: c[:3])
        chosen = best[4]
        selected_path = models / f"{target}.cbm"
        chosen.save_model(selected_path)
        restored = CatBoostClassifier()
        restored.load_model(selected_path)
        np.testing.assert_allclose(
            chosen.predict_proba(x[:100]), restored.predict_proba(x[:100])
        )
        selection[target] = {
            "depth": -best[2],
            "iterations": 160,
            "validation_ap": best[0],
            "validation_lift_at_10pct": best[1],
            "model_sha256": hashlib.sha256(selected_path.read_bytes()).hexdigest(),
        }
        for feature, value in zip(
            features, chosen.get_feature_importance(), strict=True
        ):
            importance.append(
                {"target": target, "feature": feature, "importance": float(value)}
            )
        pd.DataFrame(records).to_csv(
            reports / "catboost_validation_daily.csv", index=False
        )
        del pool, candidates, chosen, model, restored
        gc.collect()
    metadata = {
        "features": features,
        "selection": selection,
        "params": PARAMS,
        "train_rows": train_rows,
        "train_seconds": time.perf_counter() - started,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "data_code_sha256": manifest["code_sha256"],
        "test_evaluated": False,
    }
    (reports / "model_selection.json").write_text(json.dumps(metadata, indent=2) + "\n")
    pd.DataFrame(importance).to_csv(reports / "feature_importance.csv", index=False)
    pd.DataFrame(fit_times).to_csv(reports / "model_fit_timings.csv", index=False)
    print("Selected models saved; test not evaluated", flush=True)


if __name__ == "__main__":
    main()
