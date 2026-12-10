"""Score the validation-selected models on the 2026 holdout using the frozen protocol."""

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import PoissonRegressor
from threadpoolctl import threadpool_limits

from scripts.knn_experiment import neighbor_means
from scripts.poisson_experiment import ROOT, load_split, make_preprocessor, metrics
from scripts.random_forest_experiment import FOREST


PRIMARY = "knn_mean"
BASELINES = ("training_median", "pool_type_mean")


def predict(train, train_y, test):
    predictions = pd.DataFrame(index=test.index)
    predictions["training_median"] = train_y.median()
    predictions["pool_type_mean"] = test.history_attendance_mean

    encoder = make_preprocessor()
    x = encoder.fit_transform(train)
    query = encoder.transform(test)
    poisson = PoissonRegressor(alpha=10.0, solver="newton-cholesky", max_iter=100, tol=1e-8)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        predictions["poisson_mean"] = poisson.fit(x, train_y).predict(query)

    encoder = make_preprocessor().set_params(sparse_threshold=0)
    x = encoder.fit_transform(train)
    query = encoder.transform(test)
    forest = RandomForestRegressor(max_depth=1, **FOREST)
    predictions["forest_mean"] = forest.fit(x, train_y).predict(query)

    # Match the training order and distance tie-break used to validate kNN.
    ordered = train.sort_index()
    x = encoder.fit_transform(ordered)
    query = encoder.transform(test)
    predictions[PRIMARY] = neighbor_means(x, query, train_y.loc[ordered.index].to_numpy(), [3201])[:, 0]
    if not np.isfinite(predictions.to_numpy()).all():
        raise ValueError("A frozen method is missing a finite prediction")
    return predictions


def main():
    directory = ROOT / "data/processed"
    train, train_y, train_months = load_split(directory, "train")
    test, actual, test_months = load_split(directory, "test")
    if (len(train) != 9577 or len(test) != 4859 or not train.index.intersection(test.index).empty
            or not (train_months // 12).between(2021, 2024).all()
            or not (test_months // 12).eq(2026).all()
            or train_months.max() > test_months.min() - 2):
        raise ValueError("Unexpected frozen cohort or training cutoff")
    predictions = predict(train, train_y, test)
    scores = {method: metrics(actual, predictions[method]) for method in predictions}
    differences = {name: scores[PRIMARY]["mae"] - scores[name]["mae"] for name in BASELINES}
    summary = {"primary_model": PRIMARY, "training_n": len(train), "test_n": len(test),
               "metrics": scores, "primary_mae_minus_baseline_mae": differences,
               "success": all(value < 0 for value in differences.values())}
    out = ROOT / "results/final"
    out.mkdir(parents=True, exist_ok=True)
    predictions.insert(0, "actual", actual)
    predictions.to_csv(out / "test_predictions.csv", lineterminator="\n")
    (out / "test.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
