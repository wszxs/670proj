"""Validate uniform-weight k-nearest-neighbor regression on the 2025 lessons."""

import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from scripts.poisson_experiment import (
    ROOT, align, load_split, make_preprocessor, metrics, release_batches,
)


NEIGHBORS = (1, 3, 5, 11, 21, 51, 101, 201, 401, 801, 1601, 3201, 6401, 9001)
METHODS = ("knn_mean", "training_median", "pool_type_mean", "poisson_mean")


def neighbor_means(train, query, labels, counts):
    """Rows of train arrive in lesson-ID order, the secondary key for distance ties."""
    counts = np.asarray(counts)
    if counts.min() < 1 or counts.max() > len(train):
        raise ValueError("Each neighbor count must be between one and the training size")
    predictions = np.empty((len(query), len(counts)))
    for start in range(0, len(query), 128):
        batch = slice(start, start + 128)
        distances = cdist(query[batch], train, metric="sqeuclidean")
        distances.round(12, out=distances)
        nearest = np.argsort(distances, axis=1, kind="stable")[:, :counts.max()]
        running_sum = labels[nearest].cumsum(axis=1)
        predictions[batch] = running_sum[:, counts - 1] / counts
    return predictions


def fit_grid(train, valid, train_y, train_months, valid_months):
    predictions = pd.DataFrame(index=valid.index, columns=NEIGHBORS, dtype=float)
    fits = []
    for cutoff, eligible, batch in release_batches(train_months, valid_months):
        candidates = train.loc[eligible].sort_index()
        encoder = make_preprocessor().set_params(sparse_threshold=0)
        x = encoder.fit_transform(candidates)
        query = encoder.transform(valid.loc[batch])
        predictions.loc[batch] = neighbor_means(x, query, train_y.loc[candidates.index].to_numpy(),
                                                NEIGHBORS)
        fits.append({"last_eligible_training_month": f"{cutoff // 12}-{cutoff % 12 + 1:02}",
                     "training_n": len(candidates), "validation_n": len(query)})
    if not np.isfinite(predictions.to_numpy()).all():
        raise ValueError("Expected a finite prediction for every lesson and neighbor count")
    return predictions, fits


def compare(frame):
    return {name: metrics(frame.actual, frame[name]) for name in METHODS}


def main():
    directory = ROOT / "data/processed"
    train, train_y, train_months = load_split(directory, "train")
    valid, valid_y, valid_months = load_split(directory, "validation")
    if not train.index.intersection(valid.index).empty:
        raise ValueError("Training and validation IDs overlap")
    predictions, fits = fit_grid(train, valid, train_y, train_months, valid_months)
    grid = [{"k": k, **metrics(valid_y, predictions[k])} for k in NEIGHBORS]
    best = min(grid, key=lambda row: (row["mae"], -row["k"]))["k"]
    reference = pd.read_csv(ROOT / "results/poisson/validation_predictions.csv", index_col="lesson_id")
    reference = align(valid, reference)
    if not np.array_equal(reference.actual, valid_y):
        raise ValueError("Reference outcomes differ from validation labels")
    scored = reference[["actual", "training_median", "pool_type_mean", "poisson_mean"]].copy()
    scored["knn_mean"] = predictions[best]
    summary = {"validation_n": len(valid), "selected_k": best, "grid": grid,
               "fits": fits, "validation_metrics": compare(scored)}
    groups = {"by_quarter": valid_months % 12 // 3 + 1,
              "by_attendance_history_source": valid.history_attendance_source}
    for name, labels in groups.items():
        summary[name] = {str(label): {"n": len(rows), **compare(rows)}
                         for label, rows in scored.groupby(labels)}
    out = ROOT / "results/knn"
    out.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out / "validation_predictions.csv", lineterminator="\n")
    (out / "validation.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
