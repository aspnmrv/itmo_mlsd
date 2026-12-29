import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def summarize(report_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import polars as pl

    frame = pl.read_csv(report_dir / "inference_benchmark.csv")
    summary = (
        frame.group_by("scenario", "model")
        .agg(
            pl.len().alias("runs"),
            pl.col("users").min().alias("users_min"),
            pl.col("users").max().alias("users_max"),
            pl.col("wall_seconds").median().alias("wall_median_seconds"),
            pl.col("wall_seconds").max().alias("wall_max_seconds"),
            pl.col("peak_rss_gib").max().alias("peak_rss_max_gib"),
        )
        .sort("scenario", "model")
    )
    summary.write_csv(report_dir / "inference_benchmark_summary.csv")
    scale = summary.filter(pl.col("scenario") != "daily").sort("users_max")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for axis, column, label in [
        (axes[0], "wall_max_seconds", "Maximum wall time, seconds"),
        (axes[1], "peak_rss_max_gib", "Maximum process RSS, GiB"),
    ]:
        axis.plot(scale["users_max"] / 1000, scale[column], marker="o")
        axis.set(xlabel="Scored users, thousands", ylabel=label, ylim=(0, None))
        axis.grid(alpha=0.25)
    fig.suptitle("Batch inference: 3 fresh processes per volume (cached files)")
    fig.savefig(report_dir / "inference_load.png", dpi=150)
    plt.close(fig)


def worker(args):
    import numpy as np

    from propensity.baselines import EmpiricalRecency
    from propensity.infer import digest, run

    reports = ROOT / "reports/hw3"
    if args.model == "empirical":
        # Exercise the same feature, validation and publication stages with baseline scores.
        from unittest.mock import patch

        from propensity import infer

        original_loader = infer.load_bundle

        class BaselineAdapter:
            def __init__(self, model, target, recency_index):
                self.model, self.target, self.index = model, target, recency_index

            def predict(self, x, **kwargs):
                p = np.clip(
                    self.model.predict(x[:, self.index], self.target), 1e-12, 1 - 1e-12
                )
                return np.log(p / (1 - p))

        def baseline_loader(reports, models):
            frozen, manifest, _, _ = original_loader(reports, models)
            path = reports / "empirical_recency_sampled.json"
            if digest(path) != frozen["empirical_sha256"]:
                raise ValueError("Baseline checksum mismatch")
            model = EmpiricalRecency.load(path)
            index = frozen["features"].index("recency_days")
            loaded = {t: BaselineAdapter(model, t, index) for t in frozen["models"]}
            frozen["calibrators"]["catboost"] = frozen["calibrators"]["empirical"]
            return frozen, manifest, loaded, digest(path)

        # Includes CatBoost bundle validation/loading: conservative baseline comparison.
        with patch.object(infer, "load_bundle", baseline_loader):
            result = run(
                date.fromisoformat(args.day),
                Path(args.history),
                reports,
                ROOT / "data/models/hw3",
                Path(args.output),
            )
    else:
        result = run(
            date.fromisoformat(args.day),
            Path(args.history),
            reports,
            ROOT / "data/models/hw3",
            Path(args.output),
        )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["peak_rss_gib"] = rss / (1024**3 if sys.platform == "darwin" else 1024**2)
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--model", default="catboost")
    parser.add_argument("--day")
    parser.add_argument("--history")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.summarize:
        summarize(ROOT / "reports/hw4")
        return
    if args.worker:
        worker(args)
        return

    import polars as pl

    source = ROOT / "data/processed/user_days_hw3.parquet"
    results = []
    report_dir = ROOT / "reports/hw4"
    report_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="propensity-benchmark-") as temp:
        temp = Path(temp)
        base = pl.read_parquet(source)
        base.filter(pl.col("user_id") % 2 == 0).write_parquet(temp / "half.parquet")
        offset = base["user_id"].max() - base["user_id"].min() + 1
        pl.concat([base, base.with_columns(pl.col("user_id") + offset)]).write_parquet(
            temp / "double.parquet"
        )
        del base
        scenarios = [
            ("daily", model, str(date(2020, 2, 1) + timedelta(days=i)), source, 1)
            for model in ["empirical", "catboost"]
            for i in range(15)
        ]
        scenarios += [
            (scale, "catboost", "2020-02-01", path, repeat)
            for scale, path in [
                ("half", temp / "half.parquet"),
                ("full", source),
                ("double", temp / "double.parquet"),
            ]
            for repeat in range(1, 4)
        ]
        for scenario, model, day, history, repeat in scenarios:
            start = time.perf_counter()
            completed = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--model",
                    model,
                    "--day",
                    day,
                    "--history",
                    str(history),
                    "--output",
                    str(temp / "scores"),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
                env={**os.environ, "POLARS_MAX_THREADS": "4"},
            )
            elapsed = time.perf_counter() - start
            if completed.returncode:
                raise RuntimeError(completed.stdout + completed.stderr)
            row = json.loads(completed.stdout.strip().splitlines()[-1])
            row.update(
                scenario=scenario,
                model=model,
                repeat=repeat,
                wall_seconds=elapsed,
                users_per_second=row["users"] / elapsed,
            )
            results.append(row)
            print(
                f"{scenario} {model} {day}: {elapsed:.2f}s, {row['peak_rss_gib']:.2f} GiB",
                flush=True,
            )
    pl.DataFrame(results).write_csv(report_dir / "inference_benchmark.csv")
    metadata = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version,
        "logical_cpus": os.cpu_count(),
        "polars_threads": 4,
        "catboost_threads": 4,
        "batch_size": 50000,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ["polars", "catboost", "numpy"]
        },
        "artifact_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                ROOT / "src/propensity/infer.py",
                ROOT / "src/propensity/data.py",
                ROOT / "reports/hw3/frozen_models.json",
            ]
        },
        "time_limit_seconds": 300,
        "memory_limit_gib": 4,
        "scope": "Fresh process, imports, loading daily aggregates/models, features, scores, validation, publication; raw CSV aggregation excluded.",
        "cache": "OS file cache is not cleared; these are not cold disk measurements.",
        "scales": "Half: even user IDs; double: copied histories with disjoint user IDs; full: original history.",
        "baseline": "Same full feature pipeline; also loads/validates CatBoost bundle. Conservative comparison, not optimized baseline serving.",
    }
    (report_dir / "inference_benchmark_environment.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    summarize(report_dir)


if __name__ == "__main__":
    main()
