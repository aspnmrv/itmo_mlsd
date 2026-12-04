"""Independently verify sampled features and labels against raw event rows."""

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from propensity.data import MONTHS, WINDOWS
from propensity.paths import reports_dir


def main():
    root = Path(__file__).resolve().parents[2]
    # Three dates cover initial partial history, validation and the last test horizon.
    checks = [
        ("train", "2019-11-01"),
        ("validation", "2020-01-01"),
        ("test", "2020-02-15"),
    ]
    samples = []
    for split, ds in checks:
        path = root / "data/processed/hw3" / split / ds
        features = pl.read_parquet(path / "features.parquet").sample(n=100, seed=42)
        labels = pl.read_parquet(path / "targets.parquet")
        samples.append(features.join(labels, on=["user_id", "prediction_date"]))
    sample = pl.concat(samples)
    ids = sample["user_id"].unique()
    raw = (
        pl.scan_csv(
            [root / "data/raw" / f"{m}.csv" for m in MONTHS],
            schema_overrides={"user_id": pl.Int64, "user_session": pl.String},
        )
        .filter(pl.col("user_id").is_in(ids.implode()))
        .select(
            "user_id",
            "user_session",
            "event_type",
            pl.col("event_time").str.slice(0, 10).str.to_date().alias("day"),
        )
        .collect()
        .to_dicts()
    )
    by_user = {}
    for e in raw:
        by_user.setdefault(e["user_id"], []).append(e)
    errors = []
    checked = 0
    for row in sample.to_dicts():
        t = row["prediction_date"]
        events = by_user[row["user_id"]]
        hist = [e for e in events if t - timedelta(days=90) <= e["day"] < t]
        expected = {"recency_days": (t - max(e["day"] for e in hist)).days}
        purchases = [e["day"] for e in hist if e["event_type"] == "purchase"]
        expected["days_since_last_purchase"] = (
            (t - max(purchases)).days if purchases else 91
        )
        expected["no_purchase_history"] = int(not purchases)
        expected["weekday"] = t.weekday()
        for w in WINDOWS:
            window = [e for e in hist if e["day"] >= t - timedelta(days=w)]
            expected[f"events_{w}d"] = len(window)
            expected[f"sessions_{w}d"] = len(
                {
                    (e["day"], e["user_session"])
                    for e in window
                    if e["user_session"] is not None
                }
            )
            expected[f"active_days_{w}d"] = len({e["day"] for e in window})
            for typ, col in [
                ("view", "views"),
                ("cart", "carts"),
                ("purchase", "purchases"),
            ]:
                expected[f"{col}_{w}d"] = sum(e["event_type"] == typ for e in window)
        for h in (7, 14):
            future = [e for e in events if t <= e["day"] < t + timedelta(days=h)]
            expected[f"return_{h}d"] = int(bool(future))
            expected[f"purchase_{h}d"] = int(
                any(e["event_type"] == "purchase" for e in future)
            )
        for w in (60, 90):
            expected[f"observed_days_{w}d"] = min(w, (t - date(2019, 10, 1)).days)
            expected[f"incomplete_{w}d"] = int((t - date(2019, 10, 1)).days < w)
        for name in ("events", "purchases"):
            expected[f"{name}_daily_trend"] = (
                expected[f"{name}_7d"] / 7
                - (expected[f"{name}_30d"] - expected[f"{name}_7d"]) / 23
            )
        for col, value in expected.items():
            checked += 1
            if not np.isclose(row[col], value, rtol=1e-6, atol=1e-6):
                errors.append({"date": str(t), "column": col})
    report = {
        "sample_rows": sample.height,
        "checked_values": checked,
        "mismatches": len(errors),
        "dates": [ds for _, ds in checks],
        "seed": 42,
        "method": "independent Python aggregation of sampled users from raw CSVs",
        "errors": errors,
    }
    (reports_dir(root) / "raw_audit.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(report)
    if errors:
        raise AssertionError("Raw-event audit failed")


if __name__ == "__main__":
    main()
