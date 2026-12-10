"""Select random forest depth on the shared 2025 attendance validation cohort."""

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from scripts.poisson_experiment import ROOT, align, load_split, make_preprocessor, metrics, release_batches


DEPTHS = (1, 2, 3, 4, 6, 8, 12, None)
FOREST = dict(n_estimators=200, random_state=670, min_samples_leaf=5, max_features=0.5,
              bootstrap=True, criterion="squared_error", n_jobs=1)
METHODS = ("forest_mean", "knn_mean", "poisson_mean", "training_median", "pool_type_mean")


def fit_grid(train, valid, train_y, train_months, valid_months):
    forecasts = {depth: pd.Series(np.nan, index=valid.index) for depth in DEPTHS}
    fits = []
    for cutoff, eligible, batch in release_batches(train_months, valid_months):
        encoder = make_preprocessor().set_params(sparse_threshold=0)
        x = encoder.fit_transform(train.loc[eligible])
        query = encoder.transform(valid.loc[batch])
        for depth in DEPTHS:
            model = RandomForestRegressor(max_depth=depth, **FOREST)
            model.fit(x, train_y.loc[eligible])
            forecasts[depth].loc[batch] = model.predict(query)
        fits.append({"last_eligible_training_month": f"{cutoff // 12}-{cutoff % 12 + 1:02}",
                     "training_n": len(x), "validation_n": len(query)})
    if not all(np.isfinite(values).all() for values in forecasts.values()):
        raise ValueError("Missing or nonfinite validation predictions")
    return forecasts, fits


def compare(frame):
    return {name: metrics(frame.actual, frame[name]) for name in METHODS}


def main():
    directory = ROOT / "data/processed"
    train, train_y, train_months = load_split(directory, "train")
    valid, valid_y, valid_months = load_split(directory, "validation")
    if not train.index.intersection(valid.index).empty:
        raise ValueError("Overlapping training and validation lesson IDs")
    forecasts, fits = fit_grid(train, valid, train_y, train_months, valid_months)
    grid = [{"max_depth": depth, **metrics(valid_y, forecasts[depth])} for depth in DEPTHS]
    # DEPTHS is ordered from the shallowest to the least constrained for MAE ties.
    selected = min(grid, key=lambda row: row["mae"])["max_depth"]
    reference = pd.read_csv(ROOT / "results/knn/validation_predictions.csv", index_col="lesson_id")
    scored = align(valid, reference)
    if not np.array_equal(scored.actual, valid_y):
        raise ValueError("Reference outcomes differ from validation targets")
    scored["forest_mean"] = forecasts[selected]
    summary = {"validation_n": len(valid), "selected_max_depth": selected, "fixed_parameters": FOREST,
               "grid": grid, "fits": fits, "validation_metrics": compare(scored)}
    for name, labels in (("by_quarter", valid_months % 12 // 3 + 1),
                         ("by_attendance_history_source", valid.history_attendance_source)):
        summary[name] = {str(label): {"n": len(rows), **compare(rows)}
                         for label, rows in scored.groupby(labels)}
    out = ROOT / "results/random_forest"
    out.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out / "validation_predictions.csv", lineterminator="\n")
    (out / "validation.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
