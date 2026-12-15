"""Daily batch scoring: python -m propensity.infer --prediction-date YYYY-MM-DD."""

import argparse
import fcntl
import hashlib
import json
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import numpy as np
import polars as pl
from catboost import CatBoostClassifier

from propensity.data import (
    COUNTS,
    KEYS,
    TARGETS,
    code_hash,
    make_features,
    validate_days,
)
from propensity.modeling import apply_sigmoid
from propensity.paths import models_dir, reports_dir

SCORE_KEYS = [*KEYS, "target", "horizon_days"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bundle(reports, models):
    frozen_path = reports / "frozen_models.json"
    frozen = json.loads(frozen_path.read_text())
    manifest = json.loads((reports / "data_manifest.json").read_text())
    selection = json.loads((reports / "model_selection.json").read_text())
    if (
        manifest["code_sha256"] != code_hash()
        or selection["data_code_sha256"] != code_hash()
    ):
        raise ValueError("Feature code differs from the training version")
    features = frozen["features"]
    expected = [c for c in manifest["feature_schema"] if c not in KEYS]
    if features != expected or features != selection["features"]:
        raise ValueError("Feature order differs between model artifacts")
    if set(frozen["models"]) != set(TARGETS):
        raise ValueError("Exactly four target models are required")
    loaded = {}
    for target in TARGETS:
        path = models / f"{target}.cbm"
        checksum = digest(path)
        if (
            checksum != frozen["models"][target]["model_sha256"]
            or checksum != selection["selection"][target]["model_sha256"]
        ):
            raise ValueError(f"Model checksum mismatch: {target}")
        params = frozen["calibrators"]["catboost"][target]
        if (
            not np.isfinite([params["slope"], params["intercept"]]).all()
            or params["slope"] <= 0
        ):
            raise ValueError(f"Invalid calibration: {target}")
        if not params["enabled"] and (params["slope"], params["intercept"]) != (
            1.0,
            0.0,
        ):
            raise ValueError(f"Disabled calibration must be identity: {target}")
        model = CatBoostClassifier()
        model.load_model(path)
        if model.feature_names_ != features:
            raise ValueError(f"Model feature names differ: {target}")
        loaded[target] = model
    return frozen, manifest, loaded, digest(frozen_path)


def read_history(path, prediction_date, source_start):
    if (prediction_date - source_start).days < 30:
        raise ValueError("At least 30 days of history are required")
    first = max(source_start, prediction_date - timedelta(days=90))
    source = pl.scan_parquet(path)
    schema = source.collect_schema()
    if schema.get("event_date") != pl.Date or not all(
        name in schema and schema[name].is_integer() for name in ["user_id", *COUNTS]
    ):
        raise ValueError("Expected user_id, event_date and integer daily event counts")
    # Future rows and targets are never used; only the required feature window is read.
    history = (
        source.filter(
            (pl.col("event_date") >= first) & (pl.col("event_date") < prediction_date)
        )
        .select("user_id", "event_date", *COUNTS)
        .collect()
    )
    validate_days(history)
    if history["event_date"].min() != first or history[
        "event_date"
    ].max() != prediction_date - timedelta(days=1):
        raise ValueError(
            "History must cover every required day through prediction_date - 1"
        )
    if history.filter(
        pl.any_horizontal(pl.col(c) > pl.col("events") for c in COUNTS if c != "events")
    ).height:
        raise ValueError("Daily counts cannot exceed total events")
    return history


def validate_features(frame, prediction_date, manifest, names):
    if frame.is_empty() or frame["user_id"].n_unique() != frame.height:
        raise ValueError("Empty population or duplicate users")
    if {c: str(t) for c, t in frame.schema.items()} != manifest["feature_schema"]:
        raise ValueError("Feature schema differs from training")
    if (
        frame.null_count().sum_horizontal().item()
        or not np.isfinite(frame.select(names).to_numpy()).all()
    ):
        raise ValueError("Missing or nonfinite features")
    if (
        not (frame["prediction_date"] == prediction_date).all()
        or not frame["recency_days"].is_between(1, 14).all()
    ):
        raise ValueError("Invalid prediction date or population")


def score_features(frame, frozen, models, bundle_hash, threads, batch_size):
    timestamp = datetime.now(UTC)
    pipeline = hashlib.sha256(
        Path(__file__).read_bytes()
        + code_hash().encode()
        + Path(__file__).with_name("modeling.py").read_bytes()
    ).hexdigest()[:16]
    pieces = []
    for chunk in frame.iter_slices(batch_size):
        x = chunk.select(frozen["features"]).to_numpy()
        for name in TARGETS:
            raw = models[name].predict(
                x, prediction_type="RawFormulaVal", thread_count=threads
            )
            probabilities = apply_sigmoid(raw, frozen["calibrators"]["catboost"][name])
            target, horizon = name.rsplit("_", 1)
            pieces.append(
                chunk.select(KEYS).with_columns(
                    pl.col("user_id").cast(pl.String),
                    pl.lit(target).alias("target"),
                    pl.lit(int(horizon[:-1]), dtype=pl.Int8).alias("horizon_days"),
                    pl.Series("score", probabilities),
                    pl.lit(f"{name}_{bundle_hash[:16]}").alias("model_version"),
                    pl.lit(timestamp, dtype=pl.Datetime("us", "UTC")).alias(
                        "scored_at"
                    ),
                    pl.lit(pipeline).alias("pipeline_version"),
                )
            )
    return pl.concat(pieces).sort(SCORE_KEYS)


def validate_scores(scores, features, prediction_date):
    if (
        scores.height != 4 * features.height
        or scores.select(pl.struct(SCORE_KEYS).n_unique()).item() != scores.height
    ):
        raise ValueError("Missing or duplicate predictions")
    if (
        scores.null_count().sum_horizontal().item()
        or not scores["score"].is_finite().all()
        or not scores["score"].is_between(0, 1).all()
    ):
        raise ValueError("Invalid score values")
    if not (scores["prediction_date"] == prediction_date).all():
        raise ValueError("Scores do not match requested prediction_date")
    ids = features["user_id"].cast(pl.String).sort()
    for target in ["purchase", "return"]:
        for horizon in [7, 14]:
            actual = scores.filter(
                (pl.col("target") == target) & (pl.col("horizon_days") == horizon)
            )["user_id"].sort()
            if not actual.equals(ids):
                raise ValueError("Target population differs from feature population")


@contextmanager
def date_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another run is publishing this date") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def publish(scores, features, prediction_date, directory):
    destination = directory / "scores.parquet"
    fd, name = tempfile.mkstemp(prefix=".scores-", suffix=".parquet", dir=directory)
    os.close(fd)
    staging = Path(name)
    try:
        scores.write_parquet(staging)
        validate_scores(pl.read_parquet(staging), features, prediction_date)
        with staging.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(staging, destination)
    finally:
        staging.unlink(missing_ok=True)
    return destination


def run(
    prediction_date, history_path, reports, models, output, threads=4, batch_size=50000
):
    started = time.perf_counter()
    log = {
        "run_id": uuid4().hex,
        "prediction_date": str(prediction_date),
        "started_at": datetime.now(UTC).isoformat(),
        "status": "failed",
    }
    directory = output / f"prediction_date={prediction_date}"
    try:
        if threads < 1 or batch_size < 1:
            raise ValueError("threads and batch-size must be positive")
        with date_lock(directory):
            tick = time.perf_counter()
            frozen, manifest, loaded, bundle_hash = load_bundle(reports, models)
            log["bundle_sha256"] = bundle_hash
            available = max(
                date.fromisoformat(d) for d in frozen["calibration_dates"]
            ) + timedelta(days=14)
            if prediction_date < available:
                raise ValueError(
                    f"Selected model/calibration labels are available only from {available}"
                )
            log["model_load_seconds"] = time.perf_counter() - tick
            tick = time.perf_counter()
            first = date.fromisoformat(manifest["source"]["first_date"])
            history = read_history(history_path, prediction_date, first)
            log["read_seconds"] = time.perf_counter() - tick
            tick = time.perf_counter()
            features = make_features(history, prediction_date, first)
            validate_features(features, prediction_date, manifest, frozen["features"])
            log["feature_seconds"] = time.perf_counter() - tick
            tick = time.perf_counter()
            scores = score_features(
                features, frozen, loaded, bundle_hash, threads, batch_size
            )
            validate_scores(scores, features, prediction_date)
            log["inference_validation_seconds"] = time.perf_counter() - tick
            tick = time.perf_counter()
            destination = publish(scores, features, prediction_date, directory)
            log.update(
                status="success",
                users=features.height,
                predictions=scores.height,
                output=str(destination),
                write_seconds=time.perf_counter() - tick,
            )
    except Exception as exc:
        log["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        log["total_seconds"] = time.perf_counter() - started
        log["finished_at"] = datetime.now(UTC).isoformat()
        text = json.dumps(log, ensure_ascii=False)
        print(text, flush=True)
        logs = output / "_runs"
        logs.mkdir(parents=True, exist_ok=True)
        (logs / f"{log['run_id']}.json").write_text(text + "\n")
    return log


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-date", type=date.fromisoformat, required=True)
    parser.add_argument(
        "--history",
        type=Path,
        default=root / "data/processed/user_days_hw3.parquet",
        help="Complete daily aggregates with the training schema; no target labels required",
    )
    parser.add_argument("--reports", type=Path, default=reports_dir(root))
    parser.add_argument("--models", type=Path, default=models_dir(root))
    parser.add_argument("--output", type=Path, default=root / "data/predictions")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=50000)
    args = parser.parse_args()
    try:
        run(
            args.prediction_date,
            args.history,
            args.reports,
            args.models,
            args.output,
            args.threads,
            args.batch_size,
        )
    except Exception as exc:
        print(f"Inference failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
