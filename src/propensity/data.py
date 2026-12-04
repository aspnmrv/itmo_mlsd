"""Daily point-in-time features and future labels for the cosmetics dataset."""

import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import polars as pl

TARGETS = ["purchase_7d", "purchase_14d", "return_7d", "return_14d"]
WINDOWS = (7, 30, 60, 90)
COUNTS = ("events", "sessions", "views", "carts", "purchases")
KEYS = ["user_id", "prediction_date"]
MONTHS = ("2019-Oct", "2019-Nov", "2019-Dec", "2020-Jan", "2020-Feb")


def source_signature(root: Path) -> dict:
    files = [root / "data/raw" / f"{month}.csv" for month in MONTHS]
    missing = [p.name for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Run EDA download cells; missing CSVs: {missing}")
    return {
        "aggregation_version": 1,
        "files": [
            {
                "name": p.name,
                "bytes": p.stat().st_size,
                "mtime_ns": p.stat().st_mtime_ns,
            }
            for p in files
        ],
    }


def load_user_days(root: Path) -> pl.DataFrame:
    """Cache daily aggregates; invalidate when raw file size or mtime changes."""
    signature = source_signature(root)
    cache = root / "data/processed/user_days_hw3.parquet"
    meta = cache.with_suffix(".json")
    cache.parent.mkdir(parents=True, exist_ok=True)
    if (
        not cache.exists()
        or not meta.exists()
        or json.loads(meta.read_text()) != signature
    ):
        raw = [root / "data/raw" / f"{month}.csv" for month in MONTHS]
        events = pl.scan_csv(
            raw, schema_overrides={"user_id": pl.Int64, "user_session": pl.String}
        ).with_columns(
            pl.col("event_time").str.slice(0, 10).str.to_date().alias("event_date")
        )
        invalid = (
            events.select(
                (pl.col("user_id").is_null() | pl.col("event_date").is_null()).sum()
            )
            .collect()
            .item()
        )
        if invalid:
            raise ValueError(f"Missing user/date in {invalid} events")
        events.group_by("user_id", "event_date").agg(
            pl.len().alias("events"),
            pl.col("user_session").drop_nulls().n_unique().alias("sessions"),
            *[
                (pl.col("event_type") == name).sum().alias(out)
                for name, out in [
                    ("view", "views"),
                    ("cart", "carts"),
                    ("purchase", "purchases"),
                ]
            ],
        ).sink_parquet(cache)
        meta.write_text(json.dumps(signature, indent=2) + "\n")
    return pl.read_parquet(cache)


def validate_days(days: pl.DataFrame) -> dict:
    """Reject invalid daily keys and missing calendar dates before generating labels."""
    if (
        days.is_empty()
        or days.select(pl.any_horizontal(pl.all().is_null()).any()).item()
    ):
        raise ValueError("Empty aggregates or null values")
    if days.select(pl.struct("user_id", "event_date").n_unique()).item() != days.height:
        raise ValueError("Duplicate user-day keys")
    first, last = days["event_date"].min(), days["event_date"].max()
    if days["event_date"].n_unique() != (last - first).days + 1:
        raise ValueError("Missing calendar dates in source data")
    if days.filter(pl.any_horizontal(pl.col(COUNTS) < 0)).height:
        raise ValueError("Negative event counts")
    return {"first_date": str(first), "last_date": str(last), "user_days": days.height}


def make_features(days: pl.DataFrame, t: date, source_start: date) -> pl.DataFrame:
    """Features use [t-W,t); only users active in [t-14,t) are eligible."""
    if (t - source_start).days < 30:
        raise ValueError("At least 30 calendar days of source history are required")
    hist = days.filter(
        (pl.col("event_date") < t) & (pl.col("event_date") >= t - timedelta(days=90))
    )
    expressions = [
        (pl.lit(t) - pl.col("event_date").max()).dt.total_days().alias("recency_days"),
        (pl.lit(t) - pl.col("event_date").filter(pl.col("purchases") > 0).max())
        .dt.total_days()
        .alias("days_since_last_purchase"),
    ]
    for w in WINDOWS:
        mask = pl.col("event_date") >= t - timedelta(days=w)
        expressions.extend(
            pl.col(c).filter(mask).sum().alias(f"{c}_{w}d") for c in COUNTS
        )
        expressions.append(mask.sum().alias(f"active_days_{w}d"))
    result = (
        hist.group_by("user_id").agg(expressions).filter(pl.col("recency_days") <= 14)
    )
    result = result.with_columns(
        pl.col("days_since_last_purchase")
        .is_null()
        .cast(pl.Int8)
        .alias("no_purchase_history"),
        pl.col("days_since_last_purchase").fill_null(91),
        *[
            pl.lit(min(w, (t - source_start).days)).alias(f"observed_days_{w}d")
            for w in (60, 90)
        ],
        *[
            pl.lit(int((t - source_start).days < w)).alias(f"incomplete_{w}d")
            for w in (60, 90)
        ],
        pl.lit(t.weekday()).alias("weekday"),
        pl.lit(t).alias("prediction_date"),
        (
            pl.col("events_7d") / 7 - (pl.col("events_30d") - pl.col("events_7d")) / 23
        ).alias("events_daily_trend"),
        (
            pl.col("purchases_7d") / 7
            - (pl.col("purchases_30d") - pl.col("purchases_7d")) / 23
        ).alias("purchases_daily_trend"),
    )
    features = [c for c in result.columns if c not in KEYS]
    return result.with_columns(pl.col(features).cast(pl.Float32)).sort("user_id")


def make_targets(days: pl.DataFrame, t: date, population: pl.DataFrame) -> pl.DataFrame:
    """Labels include prediction day, exclude t+H, and require all 14 future days."""
    if t + timedelta(days=13) > days["event_date"].max():
        raise ValueError("Incomplete future window")
    future = days.filter(
        (pl.col("event_date") >= t) & (pl.col("event_date") < t + timedelta(days=14))
    )
    expressions = []
    for h in (7, 14):
        mask = pl.col("event_date") < t + timedelta(days=h)
        expressions.extend(
            [
                mask.any().alias(f"return_{h}d"),
                (pl.col("purchases").filter(mask).sum() > 0).alias(f"purchase_{h}d"),
            ]
        )
    labels = future.group_by("user_id").agg(expressions)
    return (
        population.select(KEYS)
        .join(labels, on="user_id", how="left")
        .with_columns(pl.col(TARGETS).fill_null(False).cast(pl.Int8))
        .sort("user_id")
    )


def dates(start: str, end: str) -> list[date]:
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


SPLITS = {
    "train": dates("2019-11-01", "2019-12-17"),
    "validation": dates("2020-01-01", "2020-01-10"),
    "calibration": dates("2020-01-11", "2020-01-17"),
    "test": dates("2020-02-01", "2020-02-15"),
}


def validate_splits() -> None:
    flat = [d for values in SPLITS.values() for d in values]
    if len(flat) != len(set(flat)):
        raise ValueError("Overlapping prediction dates")
    for earlier, later in [
        ("train", "validation"),
        ("validation", "test"),
        ("calibration", "test"),
    ]:
        if max(SPLITS[earlier]) + timedelta(days=14) > min(SPLITS[later]):
            raise ValueError(f"Unobserved {earlier} labels at {later} start")
    # Calibration is retrospective after validation model selection, before test.


def code_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
