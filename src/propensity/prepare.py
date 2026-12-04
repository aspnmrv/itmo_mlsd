"""Prepare daily partitions and aggregate audit reports: python -m propensity.prepare."""

import json
import time
from pathlib import Path

import polars as pl

from propensity.data import (
    KEYS,
    SPLITS,
    TARGETS,
    code_hash,
    load_user_days,
    make_features,
    make_targets,
    source_signature,
    validate_days,
    validate_splits,
)
from propensity.paths import reports_dir


def main():
    root = Path(__file__).resolve().parents[2]
    output = root / "data/processed/hw3"
    reports = reports_dir(root)
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    validate_splits()
    days = load_user_days(root)
    source = validate_days(days)
    first = days["event_date"].min()
    rows = []
    summary = []
    features_schema = None
    for split, dates in SPLITS.items():
        users, positive_users = [], {t: [] for t in TARGETS}
        for d in dates:
            tick = time.perf_counter()
            features = make_features(days, d, first)
            labels = make_targets(days, d, features)
            assert features.height == labels.height > 0
            assert features.select(pl.struct(KEYS).n_unique()).item() == features.height
            assert (
                features.select(
                    pl.any_horizontal(pl.exclude(KEYS).is_null()).any()
                ).item()
                is False
            )
            assert (
                features.select(
                    pl.any_horizontal(~pl.exclude(KEYS).is_finite()).any()
                ).item()
                is False
            )
            assert (
                features["recency_days"].min() >= 1
                and features["recency_days"].max() <= 14
            )
            invalid = labels.filter(
                (pl.col("purchase_7d") > pl.col("purchase_14d"))
                | (pl.col("return_7d") > pl.col("return_14d"))
                | (pl.col("purchase_7d") > pl.col("return_7d"))
                | (pl.col("purchase_14d") > pl.col("return_14d"))
            ).height
            assert invalid == 0
            directory = output / split / str(d)
            directory.mkdir(parents=True, exist_ok=True)
            features.write_parquet(directory / "features.parquet")
            labels.write_parquet(directory / "targets.parquet")
            users.append(features["user_id"])
            row = {"split": split, "prediction_date": str(d), "rows": features.height}
            for t in TARGETS:
                row[f"{t}_positives"] = labels[t].sum()
                row[f"{t}_rate"] = labels[t].mean()
                positive_users[t].append(labels.filter(pl.col(t) == 1)["user_id"])
            row["seconds"] = time.perf_counter() - tick
            rows.append(row)
            features_schema = {
                name: str(dtype) for name, dtype in features.schema.items()
            }
            print(
                f"{split} {d}: {features.height:,} rows, {row['seconds']:.1f}s",
                flush=True,
            )
        split_rows = [r for r in rows if r["split"] == split]
        record = {
            "split": split,
            "start": str(dates[0]),
            "end": str(dates[-1]),
            "days": len(dates),
            "rows": sum(r["rows"] for r in split_rows),
            "unique_users": pl.concat(users).n_unique(),
        }
        for t in TARGETS:
            record[f"{t}_positives"] = sum(r[f"{t}_positives"] for r in split_rows)
            record[f"{t}_rate"] = record[f"{t}_positives"] / record["rows"]
            record[f"{t}_unique_positive_users"] = pl.concat(
                positive_users[t]
            ).n_unique()
        summary.append(record)
    pl.DataFrame(rows).write_csv(reports / "daily_data_summary.csv")
    pl.DataFrame(summary).write_csv(reports / "split_summary.csv")
    manifest = {
        "source": source,
        "source_files": source_signature(root),
        "code_sha256": code_hash(),
        "feature_schema": features_schema,
        "targets": TARGETS,
        "population_days": 14,
        "timezone": "UTC",
        "sampling": "all eligible users, daily snapshots",
        "splits": {k: [str(d) for d in v] for k, v in SPLITS.items()},
        "checks": [
            "unique keys",
            "no missing/nonfinite features",
            "recency 1..14",
            "target implications",
            "complete calendar",
            "split label availability",
        ],
        "preparation_seconds": time.perf_counter() - started,
        "parquet_bytes": sum(p.stat().st_size for p in output.rglob("*.parquet")),
    }
    (reports / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Done:", reports, flush=True)


if __name__ == "__main__":
    main()
