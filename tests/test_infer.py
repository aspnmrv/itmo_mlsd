import contextlib
import io
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool
from polars.testing import assert_frame_equal

from propensity.data import COUNTS, KEYS, TARGETS, code_hash, make_features
from propensity.infer import date_lock, digest, run, validate_features, validate_scores


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.models = self.root / "models"
        self.reports = self.root / "reports"
        self.output = self.root / "output"
        self.models.mkdir()
        self.reports.mkdir()
        self.day = date(2020, 2, 1)
        self.start = date(2020, 1, 1)
        self.history = self.root / "history.parquet"
        rows = [
            {
                "user_id": user,
                "event_date": self.start + timedelta(days=i),
                **{c: (2 if c == "events" else 1) for c in COUNTS},
            }
            for i in range(34)
            for user in [10, 20]
        ]
        self.days = pl.DataFrame(rows)
        self.days.write_parquet(self.history)
        self.features = make_features(self.days, self.day, self.start)
        names = [c for c in self.features.columns if c not in KEYS]
        x = np.random.default_rng(42).normal(size=(30, len(names))).astype(np.float32)
        model = CatBoostClassifier(
            iterations=2,
            depth=2,
            verbose=False,
            thread_count=1,
            allow_writing_files=False,
        )
        model.fit(Pool(x, (x[:, 0] > 0).astype(int), feature_names=names))
        checksums = {}
        for target in TARGETS:
            path = self.models / f"{target}.cbm"
            model.save_model(path)
            checksums[target] = {"model_sha256": digest(path)}
        self.manifest = {
            "source": {"first_date": str(self.start)},
            "code_sha256": code_hash(),
            "feature_schema": {c: str(t) for c, t in self.features.schema.items()},
        }
        frozen = {
            "features": names,
            "models": checksums,
            "calibration_dates": ["2020-01-17"],
            "calibrators": {
                "catboost": {
                    t: {"enabled": True, "slope": 0.8, "intercept": -0.1}
                    for t in TARGETS
                }
            },
        }
        selection = {
            "features": names,
            "selection": checksums,
            "data_code_sha256": code_hash(),
        }
        for name, value in [
            ("data_manifest.json", self.manifest),
            ("frozen_models.json", frozen),
            ("model_selection.json", selection),
        ]:
            (self.reports / name).write_text(json.dumps(value))
        self.result = self.output / f"prediction_date={self.day}" / "scores.parquet"

    def execute(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return run(
                kwargs.pop("day", self.day),
                self.history,
                self.reports,
                self.models,
                self.output,
                batch_size=1,
                **kwargs,
            )

    def test_repeat_replaces_partition_without_duplicates(self):
        first = self.execute()
        before = pl.read_parquet(self.result)
        second = self.execute()
        after = pl.read_parquet(self.result)
        self.assertEqual(second["predictions"], 8)
        self.assertEqual(second["users"], 2)
        self.assertNotEqual(first["run_id"], second["run_id"])
        assert_frame_equal(before.drop("scored_at"), after.drop("scored_at"))
        self.assertEqual(after["prediction_date"].unique().to_list(), [self.day])
        self.assertNotEqual(after["scored_at"][0].date(), self.day)
        self.assertEqual(len(list(self.result.parent.glob("*.parquet"))), 1)
        self.assertEqual(len(list((self.output / "_runs").glob("*.json"))), 2)

    def test_future_changes_do_not_change_scores(self):
        self.execute()
        before = pl.read_parquet(self.result)
        self.days.filter(pl.col("event_date") < self.day).write_parquet(self.history)
        self.execute()
        assert_frame_equal(
            before.drop("scored_at"), pl.read_parquet(self.result).drop("scored_at")
        )

    def test_missing_history_day_fails_without_publication(self):
        for missing in [
            self.day - timedelta(days=1),
            self.day - timedelta(days=10),
            self.start,
        ]:
            with self.subTest(missing=missing):
                self.days.filter(pl.col("event_date") != missing).write_parquet(
                    self.history
                )
                with self.assertRaises(ValueError):
                    self.execute()
                self.assertFalse(self.result.exists())
        logs = [
            json.loads(p.read_text()) for p in (self.output / "_runs").glob("*.json")
        ]
        self.assertTrue(all(x["status"] == "failed" and "error" in x for x in logs))

    def test_missing_count_column_rejected(self):
        self.days.drop("purchases").write_parquet(self.history)
        with self.assertRaisesRegex(ValueError, "integer daily event counts"):
            self.execute()
        self.assertFalse(self.result.exists())

    def test_corrupt_model_preserves_previous_result(self):
        self.execute()
        original = self.result.read_bytes()
        (self.models / "purchase_7d.cbm").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.execute()
        self.assertEqual(original, self.result.read_bytes())

    def test_failed_publication_preserves_previous_result(self):
        self.execute()
        original = self.result.read_bytes()
        with patch("propensity.infer.os.replace", side_effect=OSError("disk error")):
            with self.assertRaises(OSError):
                self.execute()
        self.assertEqual(original, self.result.read_bytes())
        self.assertFalse(list(self.result.parent.glob(".scores-*.parquet")))

    def test_concurrent_date_run_rejected(self):
        with date_lock(self.result.parent):
            with self.assertRaisesRegex(RuntimeError, "Another run"):
                self.execute()
        self.assertFalse(self.result.exists())

    def test_model_not_yet_available_rejected(self):
        with self.assertRaisesRegex(ValueError, "available only from"):
            self.execute(day=date(2020, 1, 20))
        self.assertFalse(self.result.exists())

    def test_feature_and_score_validation(self):
        names = [c for c in self.features.columns if c not in KEYS]
        bad = self.features.with_columns(
            pl.lit(float("nan")).cast(pl.Float32).alias(names[0])
        )
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            validate_features(bad, self.day, self.manifest, names)
        self.execute()
        scores = pl.read_parquet(self.result)
        for bad in [
            scores.head(7),
            pl.concat([scores.head(7), scores.head(1)]),
            scores.with_columns(pl.lit(float("inf")).alias("score")),
            scores.with_columns(
                pl.lit(self.day + timedelta(days=1)).alias("prediction_date")
            ),
        ]:
            with self.subTest(rows=bad.height):
                with self.assertRaises(ValueError):
                    validate_scores(bad, self.features, self.day)


if __name__ == "__main__":
    unittest.main()
