# User Action Propensity Scoring

An educational project developed as part of the **ITMO ML System Design course**.

The goal is to design a scalable ML system that predicts the probability of users performing target actions in a digital product.

## Project Overview

The system aims to provide a unified approach to generating **user propensity scores** for various actions, such as searching, clicking, booking, or saving items.

These predictions can support multiple use cases:

- **Marketing:** audience selection for personalized campaigns.
- **Product:** personalization of user experience.
- **Customer Support:** identification of users who may benefit from proactive assistance.
- **Analytics:** behavioral analysis and user segmentation.

## ML Problem

The task is formulated as supervised binary classification.

For each user, target action, and prediction date, the model estimates the probability of performing that action within a future time window (e.g., 7, 14, or 30 days).

The system is designed to:

- Support multiple target actions and prediction horizons.
- Regularly update propensity scores using historical user behavior.
- Make predictions available to downstream systems.
- Allow new target actions to be added.
- Monitor model quality and prediction stability.

The initial scope focuses on **batch inference**, without real-time predictions or causal effect estimation.

## Technology Stack

- **Python 3.12** — programming language.
- **uv** — dependency and environment management.
- **Ruff** — linting and formatting.
- **pre-commit** — automated code quality checks.

The current ML and data processing stack includes CatBoost, Polars, pandas and scikit-learn.

## Getting Started

### Installation

Clone the repository:

```bash
git clone https://github.com/aspnmrv/itmo_mlsd.git
cd itmo_mlsd
```

Install dependencies and Git hooks:

```bash
uv sync --locked
uv run pre-commit install
```

### Code Quality

Run the linter:

```bash
uv run ruff check .
```

Format Python code:

```bash
uv run ruff format .
```

Run pre-commit checks:

```bash
uv run pre-commit run --all-files
```

## Documentation

Detailed system design documentation, including requirements, data pipelines, modeling, architecture, and monitoring, will be maintained in the `docs/` directory.

## Project Status

**In development** — baselines and CatBoost evaluated; pilot plan prepared.

## Homework 3

See the [modeling notebook](notebooks/02_modeling.ipynb) for saved results and the
[design document](docs/ml_system_design_doc.md#3-подготовка-пилота) for the pilot plan.
Code is in `src/propensity/`, reports are in `reports/hw3/`.

<a id="воспроизведение-эксперимента"></a>
### Reproducing the experiment

Download the five monthly CSV files using the [EDA notebook](notebooks/01_eda_cosmetics.ipynb)
into `data/raw/`. Select `.venv/bin/python` as the notebook interpreter.
To reproduce the experiment, run from the project root with a new run name:

```bash
export PROPENSITY_RUN=hw3_reproduction
export PYTHONPATH=src
uv run python -m propensity.prepare
uv run python -m propensity.audit
uv run python -m propensity.evaluate_baselines
uv run python -m propensity.train_models
uv run python -m propensity.calibrate_models
uv run python -m propensity.evaluate_models
```

Reports and models are saved in `reports/$PROPENSITY_RUN/` and
`data/models/$PROPENSITY_RUN/`. Use a different name for each run.

## Homework 4 — batch inference

From the project root on macOS or Linux, run the inference tests on a small
generated dataset. They also create their own test models:

```bash
uv sync --locked
PYTHONPATH=src uv run python -m unittest discover -s tests -p 'test_infer.py' -v
```

To score the project data, first follow the [Homework 3 setup](#воспроизведение-эксперимента).
Use the same run name you used for training:

```bash
PROPENSITY_RUN=hw3_reproduction PYTHONPATH=src uv run python -m propensity.infer --prediction-date 2020-02-01
```

For this date, the command prints a JSON record with `status` set to `success`
and writes 828,200 predictions for 207,050 users to
`data/predictions/prediction_date=2020-02-01/scores.parquet`.
