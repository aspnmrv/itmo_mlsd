import unittest
from pathlib import Path
from unittest.mock import patch

from propensity.paths import data_dir, models_dir, reports_dir


class ExperimentPathTests(unittest.TestCase):
    def test_reference_and_reproduction_are_separate(self):
        root = Path("/tmp/project")
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(reports_dir(root), root / "reports/hw3")
        with patch.dict("os.environ", {"PROPENSITY_RUN": "hw3_reproduction"}):
            self.assertEqual(reports_dir(root), root / "reports/hw3_reproduction")
            self.assertEqual(models_dir(root), root / "data/models/hw3_reproduction")
            self.assertEqual(data_dir(root), root / "data/processed/hw3_reproduction")

    def test_run_name_cannot_escape_project(self):
        with patch.dict("os.environ", {"PROPENSITY_RUN": "../../outside"}):
            with self.assertRaises(ValueError):
                reports_dir(Path("/tmp/project"))
