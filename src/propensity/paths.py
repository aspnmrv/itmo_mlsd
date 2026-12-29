"""Separate experiment reports/models and prepared data by run."""

import os
import re
from pathlib import Path


def run_name():
    name = os.environ.get("PROPENSITY_RUN", "hw3")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("PROPENSITY_RUN must contain only letters, digits, _ or -")
    return name


def reports_dir(root: Path):
    return root / "reports" / run_name()


def models_dir(root: Path):
    return root / "data/models" / run_name()


def data_dir(root: Path):
    return root / "data/processed" / run_name()
