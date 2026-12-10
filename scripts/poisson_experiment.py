"""Select a regularized Poisson count model on the 2025 validation lessons."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
ALPHAS = (0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
CATEGORIES = ["pool", "borough", "class_type", "month", "weekday", "half_hour",
              "history_attendance_source", "history_registration_source"]
NUMERIC = ["history_attendance_mean", "history_registration_mean",
           "log_attendance_count", "log_registration_count"]
MODELS = ["poisson_mean", "training_median", "pool_type_mean"]


def align(reference, other):
    if not reference.index.is_unique or not other.index.is_unique:
        raise ValueError("Duplicate lesson ID")
    if len(reference) != len(other) or not reference.index.isin(other.index).all():
        raise ValueError("Lesson IDs differ between inputs")
    return other.reindex(reference.index)


def load_split(directory, split):
    features = pd.read_csv(directory / f"{split}_features.csv", index_col="lesson_id")
    targets = align(features, pd.read_csv(directory / f"{split}_targets.csv", index_col="lesson_id"))
    # Split construction uses the local calendar, including lessons after midnight UTC.
    dates = pd.to_datetime(targets.start_local, utc=True).dt.tz_convert("America/New_York")
    months = dates.dt.year * 12 + dates.dt.month - 1
    features["half_hour"] = features.start_minute // 30
    for field in ("attendance", "registration"):
        features[f"log_{field}_count"] = np.log1p(features[f"pool_type_{field}_count"])
    return features[CATEGORIES + NUMERIC], targets.total_attendance, months


def release_batches(train_months, valid_months):
    # The set of published training months changes once during 2025.
    last_eligible = np.minimum(valid_months - 2, train_months.max())
    for cutoff in sorted(last_eligible.unique()):
        yield int(cutoff), train_months <= cutoff, last_eligible == cutoff


def metrics(actual, predicted):
    return {"mae": float(mean_absolute_error(actual, predicted)),
            "rmse": float(root_mean_squared_error(actual, predicted))}


def make_preprocessor():
    return ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
    ])


def fit_grid(train, valid, train_y, valid_y, train_months, valid_months):
    predictions = pd.DataFrame(index=valid.index, columns=ALPHAS, dtype=float)
    batches = []
    for cutoff, eligible, batch in release_batches(train_months, valid_months):
        encoder = make_preprocessor()
        x = encoder.fit_transform(train.loc[eligible])
        x_valid = encoder.transform(valid.loc[batch])
        batch_info = {"last_eligible_training_month": f"{cutoff // 12}-{cutoff % 12 + 1:02}",
                      "training_n": int(eligible.sum()), "validation_n": int(batch.sum()),
                      "iterations": {}}
        for alpha in ALPHAS:
            model = PoissonRegressor(alpha=alpha, solver="newton-cholesky", max_iter=100, tol=1e-8)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(x, train_y.loc[eligible])
            predictions.loc[batch, alpha] = model.predict(x_valid)
            batch_info["iterations"][str(alpha)] = int(model.n_iter_)
        batches.append(batch_info)
    if not np.isfinite(predictions).all().all() or (predictions <= 0).any().any():
        raise ValueError("Expected a finite, positive count mean for every lesson and alpha")
    grid = [{"alpha": alpha, **metrics(valid_y, predictions[alpha])} for alpha in ALPHAS]
    # Lowest MAE wins; prefer stronger shrinkage in an exact tie.
    best = min(grid, key=lambda row: (row["mae"], -row["alpha"]))
    return predictions[best["alpha"]], best["alpha"], grid, batches


def comparisons(frame):
    return {model: metrics(frame.actual, frame[model]) for model in MODELS}


def subgroup_results(frame, group):
    return {str(label): {"n": len(rows), **comparisons(rows)}
            for label, rows in frame.groupby(group)}


def main():
    directory = ROOT / "data/processed"
    train, train_y, train_months = load_split(directory, "train")
    valid, valid_y, valid_months = load_split(directory, "validation")
    if not train.index.intersection(valid.index).empty:
        raise ValueError("Overlapping training and validation lessons")
    baseline = align(valid, pd.read_csv(directory / "validation_predictions.csv", index_col="lesson_id"))
    if not np.array_equal(baseline.actual, valid_y):
        raise ValueError("Baseline outcomes do not match validation targets")
    with threadpool_limits(limits=1):
        mean, alpha, grid, batches = fit_grid(train, valid, train_y, valid_y, train_months, valid_months)
    scored = baseline.assign(poisson_mean=mean, poisson_p05=poisson.ppf(0.05, mean).astype(int),
                             poisson_p95=poisson.ppf(0.95, mean).astype(int))
    covered = scored.actual.between(scored.poisson_p05, scored.poisson_p95)
    summary = {
        "validation_n": len(valid), "selected_alpha": alpha, "grid": grid,
        "fits": batches, "validation_metrics": comparisons(scored),
        "distribution_diagnostics": {
            "actual_mean": float(valid_y.mean()), "predicted_mean": float(mean.mean()),
            "mean_poisson_deviance": float(mean_poisson_deviance(valid_y, mean)),
            "mean_squared_pearson_residual": float(((valid_y - mean) ** 2 / mean).mean()),
            "central_90_interval_covered": int(covered.sum()),
            "central_90_interval_coverage": float(covered.mean()),
        },
        "by_quarter": subgroup_results(scored, (valid_months % 12) // 3 + 1),
        "by_attendance_history_source": subgroup_results(scored, valid.history_attendance_source),
    }
    out = ROOT / "results/poisson"
    out.mkdir(exist_ok=True, parents=True)
    scored.to_csv(out / "validation_predictions.csv", lineterminator="\n")
    (out / "validation.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    print(json.dumps({"selected_alpha": alpha, **comparisons(scored)}, indent=2))


if __name__ == "__main__":
    main()
