"""Check top-K ties, probability scoring and train-only empirical fitting."""

import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl

from propensity.baselines import EmpiricalRecency, recency_groups
from propensity.data import TARGETS
from propensity.metrics import evaluate


class MetricTests(unittest.TestCase):
    def test_perfect_ranking(self):
        y = np.array([1, 1] + [0] * 18)
        scores = np.arange(20, 0, -1)
        m = evaluate(y, scores, np.arange(20))
        self.assertEqual(m["ap"], 1)
        self.assertEqual(m["roc_auc"], 1)
        self.assertEqual(m["precision_at_10pct"], 1)
        self.assertEqual(m["lift_at_10pct"], 10)
        self.assertNotIn("brier", m)

    def test_ties_independent_of_row_order(self):
        ids = np.arange(101)
        y = (ids % 3 == 0).astype(int)
        scores = np.zeros(101)
        a = evaluate(y, scores, ids)
        b = evaluate(y[::-1], scores[::-1], ids[::-1])
        self.assertEqual(a, b)
        self.assertAlmostEqual(a["ap"], y.mean())
        self.assertEqual(a["roc_auc"], 0.5)
        self.assertEqual(a["selected_10pct"], 11)

    def test_probability_metrics_and_empty_class(self):
        m = evaluate([0, 1], [0.5, 0.5], [1, 2], [0.5, 0.5])
        self.assertEqual(m["brier"], 0.25)
        self.assertAlmostEqual(m["log_loss"], np.log(2))
        m = evaluate([0, 0], [1, 0], [1, 2])
        self.assertIsNone(m["ap"])
        self.assertIsNone(m["roc_auc"])
        self.assertIsNone(m["lift_at_10pct"])
        with self.assertRaises(ValueError):
            evaluate([0, 1], [1, 0], [1, 1])
        with self.assertRaises(ValueError):
            evaluate([0, 1], [1, 0], [1, 2], [-1, 2])


class EmpiricalTests(unittest.TestCase):
    def test_groups(self):
        np.testing.assert_array_equal(
            recency_groups([1, 2, 3, 4, 7, 8, 14]), [0, 1, 1, 2, 2, 3, 3]
        )
        with self.assertRaises(ValueError):
            recency_groups([0])

    def test_fit_train_only_smoothing_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            day = date(2019, 11, 1)
            for split, labels in [
                ("train", [1, 0, 0, 0]),
                ("validation", [1, 1, 1, 1]),
            ]:
                directory = root / split / str(day)
                directory.mkdir(parents=True)
                keys = {"user_id": [1, 2, 3, 4], "prediction_date": [day] * 4}
                pl.DataFrame(
                    {**keys, "recency_days": [1.0, 1.0, 2.0, 3.0]}
                ).write_parquet(directory / "features.parquet")
                pl.DataFrame({**keys, **{t: labels for t in TARGETS}}).write_parquet(
                    directory / "targets.parquet"
                )
            with patch("propensity.baselines.SPLITS", {"train": [day]}):
                model = EmpiricalRecency().fit(root)
            self.assertEqual(model.artifact["priors"]["purchase_7d"], 0.25)
            np.testing.assert_allclose(
                model.predict([1, 2, 7, 14], "purchase_7d"),
                [(1 + 20 * 0.25) / 22, (20 * 0.25) / 22, 0.25, 0.25],
            )
            model.save(root / "model.json")
            restored = EmpiricalRecency.load(root / "model.json")
            np.testing.assert_array_equal(
                model.predict(np.arange(1, 15), "return_7d"),
                restored.predict(np.arange(1, 15), "return_7d"),
            )


if __name__ == "__main__":
    unittest.main()
