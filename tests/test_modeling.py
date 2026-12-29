import unittest
from datetime import date

import numpy as np
from scipy.special import expit

from propensity.modeling import apply_sigmoid, fit_sigmoid, training_mask


class ModelingTests(unittest.TestCase):
    def test_sampling_reproducible_and_date_specific(self):
        ids = np.arange(10000)
        first = training_mask(ids, date(2019, 11, 1))
        np.testing.assert_array_equal(
            first, training_mask(ids[::-1], date(2019, 11, 1))[::-1]
        )
        self.assertTrue(0.18 < first.mean() < 0.22)
        self.assertFalse(np.array_equal(first, training_mask(ids, date(2019, 11, 2))))

    def test_calibration_recovers_distortion_and_preserves_order(self):
        rng = np.random.default_rng(42)
        z = rng.normal(size=50000)
        y = rng.binomial(1, expit(0.7 * z - 1.2))
        params = fit_sigmoid(z, y)
        self.assertAlmostEqual(params["slope"], 0.7, delta=0.06)
        self.assertAlmostEqual(params["intercept"], -1.2, delta=0.06)
        p = apply_sigmoid(np.linspace(-10, 10, 100), params)
        self.assertTrue(np.all(np.diff(p) > 0))
        self.assertTrue(np.all((p > 0) & (p < 1)))

    def test_calibration_requires_both_classes(self):
        with self.assertRaises(ValueError):
            fit_sigmoid([1, 2, 3], [0, 0, 0])


class ModelArtifactTests(unittest.TestCase):
    def test_catboost_probability_roundtrip(self):
        import tempfile
        from pathlib import Path

        from catboost import CatBoostClassifier

        rng = np.random.default_rng(3)
        x = rng.normal(size=(100, 3)).astype(np.float32)
        y = (x[:, 0] > 0).astype(int)
        model = CatBoostClassifier(
            iterations=3,
            depth=2,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(x, y)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.cbm"
            model.save_model(path)
            restored = CatBoostClassifier()
            restored.load_model(path)
            np.testing.assert_array_equal(
                model.predict_proba(x), restored.predict_proba(x)
            )


if __name__ == "__main__":
    unittest.main()
