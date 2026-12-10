# Forecasting attendance at NYC swim lessons

Predict the headcount of each NYC Parks Learn to Swim lesson at midnight on its scheduled date. The repository includes the data snapshot, Python experiments, tests, per-lesson predictions and evaluation metrics.

## Run the project

Run the commands below from the repository root with Python 3.11 or 3.12. A virtual environment is recommended.

```bash
python -m pip install -r requirements.txt
python -m scripts.prepare
python -m unittest discover -s tests -v
```

Preparation verifies the raw snapshot and writes the cleaned lessons, row audit, features and targets to `data/processed/`. The compressed input is included under `data/raw/`. Its source is [NYC Open Data's Aquatics Programming dataset](https://data.cityofnewyork.us/Recreation/Aquatics-Programming-2021-to-current/bzby-7sfr).

### Reproduce the original model comparison

```bash
python -m scripts.poisson_experiment
python -m scripts.knn_experiment
python -m scripts.random_forest_experiment
python -m scripts.final_evaluation
```

The models train on 2021–2024, use 2025 MAE to select settings, and evaluate on 4,859 lessons from January through August 2026. For a forecast in month M, historical attendance and registration may come from months through M−2. The primary model, kNN, scored 4.9311 test MAE. The fixed training median of nine swimmers scored 4.5857. Inspect the [test metrics](results/final/test.json) or the [per-lesson forecasts](results/final/test_predictions.csv).

### Reproduce the exploratory experiments

```bash
python -m scripts.rolling_experiment validation
python -m scripts.rolling_experiment test
python -m scripts.median_routes select
python -m scripts.median_routes replay
python -m scripts.paired_analysis
```

These experiments revisit the same 2026 lessons after the original test. They compare monthly and quarterly refits, neighbor medians and local corrections. The last command rebuilds the paired intervals and figures in `results/paired/`. To evaluate the frozen follow-up on newly released September–November 2026 lessons, run `python -m scripts.forward_check PATH_TO_NEW_NYC_EXPORT.csv` with an official CSV export.

## Code and data credits

NYC Parks supplies the source records. Python dependencies and their versions are listed in [requirements.txt](requirements.txt). The exploratory scripts `rolling_experiment.py`, `median_routes.py`, `paired_analysis.py` and `forward_check.py`, and the tests `test_rolling_experiment.py` and `test_median_routes.py`, are identified in their source files as generated with OpenAI Codex.
