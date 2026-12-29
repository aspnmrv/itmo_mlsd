"""Boundary and leakage tests independent of the real dataset."""

import unittest
from datetime import date, timedelta
from unittest.mock import patch

import polars as pl
from polars.testing import assert_frame_equal

from propensity.data import make_features, make_targets, validate_days, validate_splits


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.t = date(2020, 1, 1)
        self.start = self.t - timedelta(days=90)
        # User 1: boundary purchase at t+7; user 2: purchase at t, old purchase at t-90.
        entries = [
            (1, -14, 0),
            (1, -7, 0),
            (1, -1, 0),
            (1, 7, 1),
            (2, -90, 1),
            (2, -1, 0),
            (2, 0, 1),
            (3, -15, 0),
            (3, 1, 1),
            (4, -1, 0),
            (4, 14, 1),
        ]
        self.days = pl.DataFrame(
            [
                dict(
                    user_id=u,
                    event_date=self.t + timedelta(days=d),
                    events=1,
                    sessions=1,
                    views=1 - p,
                    carts=0,
                    purchases=p,
                )
                for u, d, p in entries
            ]
        )

    def test_population_windows_and_labels(self):
        features = make_features(self.days, self.t, self.start)
        self.assertEqual(features["user_id"].to_list(), [1, 2, 4])
        a = features.filter(pl.col("user_id") == 1).row(0, named=True)
        self.assertEqual(a["events_7d"], 2)
        self.assertEqual(a["events_30d"], 3)
        self.assertEqual(a["days_since_last_purchase"], 91)
        b = features.filter(pl.col("user_id") == 2).row(0, named=True)
        self.assertEqual(b["days_since_last_purchase"], 90)
        labels = make_targets(self.days, self.t, features)
        a, b, c = labels.to_dicts()
        self.assertEqual((a["purchase_7d"], a["purchase_14d"]), (0, 1))
        self.assertEqual((b["purchase_7d"], b["purchase_14d"]), (1, 1))
        self.assertEqual((c["purchase_7d"], c["purchase_14d"]), (0, 0))

    def test_future_cannot_change_features(self):
        before = make_features(self.days, self.t, self.start)
        altered = self.days.with_columns(
            pl.when(pl.col("event_date") >= self.t)
            .then(999)
            .otherwise(pl.col("purchases"))
            .alias("purchases")
        )
        assert_frame_equal(before, make_features(altered, self.t, self.start))
        history_only = self.days.filter(pl.col("event_date") < self.t)
        assert_frame_equal(before, make_features(history_only, self.t, self.start))

    def test_incomplete_future_rejected(self):
        shortened = self.days.filter(pl.col("event_date") < self.t + timedelta(days=13))
        with self.assertRaises(ValueError):
            make_targets(
                shortened, self.t, make_features(self.days, self.t, self.start)
            )

    def test_missing_dates_and_duplicate_keys_rejected(self):
        with self.assertRaises(ValueError):
            validate_days(self.days)
        with self.assertRaises(ValueError):
            validate_days(pl.concat([self.days, self.days]))

    def test_short_history_flags(self):
        features = make_features(self.days, self.t, self.t - timedelta(days=31))
        self.assertEqual(features["observed_days_60d"][0], 31)
        self.assertEqual(features["incomplete_60d"][0], 1)

    def test_split_boundaries(self):
        validate_splits()

    def test_validation_labels_must_end_before_calibration(self):
        from propensity.data import SPLITS

        invalid = {**SPLITS, "validation": [date(2020, 1, 10)]}
        with patch("propensity.data.SPLITS", invalid):
            with self.assertRaisesRegex(ValueError, "validation labels at calibration"):
                validate_splits()


if __name__ == "__main__":
    unittest.main()
