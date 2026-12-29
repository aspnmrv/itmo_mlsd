"""One final test evaluation of frozen models, with diagnostics and no fitting."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.special import expit, logit

from propensity.baselines import GROUP_LABELS, EmpiricalRecency, recency_groups
from propensity.data import SPLITS, TARGETS
from propensity.metrics import evaluate, tie_keys
from propensity.modeling import apply_sigmoid, load_full_date
from propensity.paths import data_dir, models_dir, reports_dir


def main():
    root = Path(__file__).resolve().parents[2]
    reports = reports_dir(root)
    data = data_dir(root)
    if (reports / "test_daily.csv").exists():
        raise RuntimeError(
            "Test report already exists. Read it; do not rerun model selection."
        )
    frozen_path = reports / "frozen_models.json"
    frozen = json.loads(frozen_path.read_text())
    assert (
        hashlib.sha256(
            (reports / "model_experiment_plan.json").read_bytes()
        ).hexdigest()
        == frozen["plan_sha256"]
    )
    assert (
        hashlib.sha256(
            (reports / "empirical_recency_sampled.json").read_bytes()
        ).hexdigest()
        == frozen["empirical_sha256"]
    )
    features = frozen["features"]
    models = {}
    for target in TARGETS:
        path = models_dir(root) / f"{target}.cbm"
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == frozen["models"][target]["model_sha256"]
        )
        models[target] = CatBoostClassifier()
        models[target].load_model(path)
    empirical = EmpiricalRecency.load(reports / "empirical_recency_sampled.json")
    empirical_full = EmpiricalRecency.load(reports / "empirical_recency.json")
    records = []
    bins = []
    segments = []
    errors = []
    times = []
    consistency = []
    edges = np.array([0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
    start = time.perf_counter()
    for day in SPLITS["test"]:
        tick = time.perf_counter()
        frame = load_full_date(data, "test", day)
        x = frame.select(features).to_numpy()
        ids = frame["user_id"].to_numpy()
        recency = frame["recency_days"].to_numpy()
        read_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        raw = {
            t: models[t].predict(x, prediction_type="RawFormulaVal", thread_count=4)
            for t in TARGETS
        }
        probs = {
            t: apply_sigmoid(raw[t], frozen["calibrators"]["catboost"][t])
            for t in TARGETS
        }
        inference_seconds = time.perf_counter() - tick
        for target in TARGETS:
            y = frame[target].to_numpy()
            ep = empirical.predict(recency, target)
            ep_selected = apply_sigmoid(
                logit(ep), frozen["calibrators"]["empirical"][target]
            )
            variants = [
                ("recency_ranking", -recency, None),
                ("empirical_raw", ep, ep),
                ("empirical_selected", ep, ep_selected),
                (
                    "empirical_full_train",
                    empirical_full.predict(recency, target),
                    empirical_full.predict(recency, target),
                ),
                ("catboost_raw", raw[target], expit(raw[target])),
                ("catboost_selected", raw[target], probs[target]),
            ]
            for name, score, p in variants:
                records.append(
                    {
                        "model": name,
                        "target": target,
                        "prediction_date": str(day),
                        **evaluate(y, score, ids, p),
                    }
                )
                if p is not None:
                    bucket = np.clip(
                        np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2
                    )
                    for b in range(len(edges) - 1):
                        mask = bucket == b
                        if mask.any():
                            bins.append(
                                {
                                    "model": name,
                                    "target": target,
                                    "prediction_date": str(day),
                                    "bin_left": edges[b],
                                    "bin_right": edges[b + 1],
                                    "rows": int(mask.sum()),
                                    "positives": int(y[mask].sum()),
                                    "probability_sum": float(p[mask].sum()),
                                }
                            )
            order = np.lexsort((ids, tie_keys(ids), -raw[target]))
            selected = np.zeros(len(y), dtype=bool)
            selected[order[: int(np.ceil(0.1 * len(y)))]] = True
            groups = recency_groups(recency)
            for g, label in enumerate(GROUP_LABELS):
                mask = groups == g
                segments.append(
                    {
                        "target": target,
                        "prediction_date": str(day),
                        "recency_group": label,
                        "rows": int(mask.sum()),
                        "positives": int(y[mask].sum()),
                        "selected": int((selected & mask).sum()),
                        "true_positive": int((selected & mask & (y == 1)).sum()),
                        "false_positive": int((selected & mask & (y == 0)).sum()),
                        "false_negative": int((~selected & mask & (y == 1)).sum()),
                        "probability_sum": float(probs[target][mask].sum()),
                    }
                )
            # Anonymized examples for inspection, no user IDs or raw event data.
            for kind, mask, reverse in [
                ("FP_top10", selected & (y == 0), True),
                ("FN_top10", ~selected & (y == 1), False),
            ]:
                candidates = np.where(mask)[0]
                ranked = candidates[np.argsort(probs[target][candidates])]
                if reverse:
                    ranked = ranked[::-1]
                for i in ranked[:2]:
                    errors.append(
                        {
                            "target": target,
                            "prediction_date": str(day),
                            "error": kind,
                            "probability": float(probs[target][i]),
                            **{
                                f: float(frame[f][int(i)])
                                for f in [
                                    "recency_days",
                                    "days_since_last_purchase",
                                    "events_7d",
                                    "purchases_30d",
                                    "active_days_30d",
                                ]
                            },
                        }
                    )
        consistency.append(
            {
                "prediction_date": str(day),
                "rows": len(ids),
                "purchase_7_gt_14": int(
                    (probs["purchase_7d"] > probs["purchase_14d"]).sum()
                ),
                "return_7_gt_14": int((probs["return_7d"] > probs["return_14d"]).sum()),
                "purchase_gt_return_7": int(
                    (probs["purchase_7d"] > probs["return_7d"]).sum()
                ),
                "purchase_gt_return_14": int(
                    (probs["purchase_14d"] > probs["return_14d"]).sum()
                ),
            }
        )
        times.append(
            {
                "prediction_date": str(day),
                "rows": len(ids),
                "read_seconds": read_seconds,
                "four_models_inference_seconds": inference_seconds,
            }
        )
        print(
            f"test {day}: {len(ids):,} users, inference {inference_seconds:.3f}s",
            flush=True,
        )
    daily = pd.DataFrame(records)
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
    # Gate rules were written before training in model_experiment_plan.json.
    gates = []
    for target in TARGETS:
        ml = summary.loc[("catboost_selected", target)]
        baselines = summary.loc[
            (["recency_ranking", "empirical_raw", "empirical_full_train"], target), :
        ]
        prob = summary.loc[("empirical_selected", target)]
        ap_gain = ml.ap_mean / baselines.ap_mean.max() - 1
        lift_gain = ml.lift_at_10pct_mean / baselines.lift_at_10pct_mean.max() - 1
        gates.append(
            {
                "target": target,
                "ap_relative_gain": ap_gain,
                "lift10_relative_gain": lift_gain,
                "log_loss_ratio": ml.log_loss_mean / prob.log_loss_mean,
                "brier_ratio": ml.brier_mean / prob.brier_mean,
                "passed": bool(
                    ap_gain >= 0.05
                    and lift_gain >= 0.05
                    and ml.log_loss_mean <= 1.01 * prob.log_loss_mean
                    and ml.brier_mean <= 1.01 * prob.brier_mean
                ),
            }
        )
    daily.to_csv(reports / "test_daily.csv", index=False)
    summary.reset_index().to_csv(reports / "test_summary.csv", index=False)
    pd.DataFrame(bins).to_csv(reports / "test_calibration_bins.csv", index=False)
    pd.DataFrame(segments).to_csv(reports / "test_segments.csv", index=False)
    pd.DataFrame(errors).to_csv(reports / "test_error_examples.csv", index=False)
    pd.DataFrame(times).to_csv(reports / "test_timings.csv", index=False)
    pd.DataFrame(consistency).to_csv(
        reports / "test_probability_consistency.csv", index=False
    )
    pd.DataFrame(gates).to_csv(reports / "test_acceptance.csv", index=False)
    # SHAP uses a fixed validation sample and is diagnostic only.
    sample = load_full_date(data, "validation", SPLITS["validation"][0]).sample(
        n=1000, seed=42
    )
    pool = Pool(
        sample.select(features).to_numpy(), feature_names=features, thread_count=4
    )
    shap_rows = []
    for target in TARGETS:
        values = models[target].get_feature_importance(
            pool, type="ShapValues", thread_count=4
        )[:, :-1]
        for name, value in zip(features, np.abs(values).mean(axis=0), strict=True):
            shap_rows.append(
                {"target": target, "feature": name, "mean_abs_shap": float(value)}
            )
    pd.DataFrame(shap_rows).to_csv(reports / "shap_summary.csv", index=False)
    (reports / "test_run.json").write_text(
        json.dumps(
            {
                "frozen_config_sha256": hashlib.sha256(
                    frozen_path.read_bytes()
                ).hexdigest(),
                "evaluated_dates": [str(d) for d in SPLITS["test"]],
                "seconds": time.perf_counter() - start,
                "interpretation": "15 overlapping daily horizons; descriptive offline evidence, no independent-day significance claim",
                "test_used_for_tuning": False,
                "test_previously_evaluated_in": "hw3",
                "rerun_reason": "Correct validation/calibration label overlap after review",
            },
            indent=2,
        )
        + "\n"
    )
    print(pd.DataFrame(gates).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
