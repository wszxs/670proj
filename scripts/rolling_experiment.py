"""Post-holdout experiment. Run validation selection before the diagnostic replay.

This extension was generated with OpenAI Codex on 2026-11-30.
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from scripts.knn_experiment import neighbor_means
from scripts.poisson_experiment import ROOT, align, load_split, make_preprocessor, metrics


OUT = ROOT / "results/rolling"
METHODS = ("global_median", "group_median", "knn", "boost", "blend", "mlp")
LEARNERS = ("knn", "boost", "blend", "mlp")
CADENCES = {"monthly": 1, "quarterly": 3}
REFERENCE = {"validation": "knn/validation_predictions.csv", "test": "final/test_predictions.csv"}


def training_cutoff(months, period):
    return months - months % period - 2


def group_forecast(train, target, query):
    """Shrink each finer median toward the prediction available at the coarser level."""
    result = np.full(len(query), target.median(), dtype=float)
    for keys in (["class_type", "summer"], ["pool", "class_type", "summer"], ["pool", "class_name"]):
        stats = train.assign(y=target).groupby(keys).y.agg(["median", "count"])
        matched = query[keys].join(stats, on=keys)
        n = matched["count"].fillna(0).to_numpy()
        result = (10 * result + n * matched["median"].fillna(0).to_numpy()) / (10 + n)
    return result


def score_year(split):
    directory = ROOT / "data/processed"
    splits = ["train", "validation"] if split == "validation" else ["train", "validation", "test"]
    parts = [load_split(directory, part) for part in splits]
    x, y, months = [pd.concat(items, verify_integrity=True) for items in zip(*parts)]
    ids = parts[-1][0].index
    # Only the scheduled class name comes from the clean table; outcomes come from eligible labels.
    names = pd.read_csv(directory / "clean_lessons.csv", usecols=["lesson_id", "class_name"],
                        index_col="lesson_id", keep_default_na=False)
    groups = x[["pool", "class_type"]].join(names, validate="one_to_one")
    if groups.class_name.isna().any():
        raise ValueError("Missing scheduled class names")
    groups["summer"] = x.month.isin([7, 8])
    reference = align(x.loc[ids], pd.read_csv(ROOT / "results" / REFERENCE[split], index_col="lesson_id"))
    if not np.array_equal(reference.actual, y.loc[ids]):
        raise ValueError("Reference labels disagree")
    scores = reference[["actual", "training_median", "pool_type_mean", "knn_mean"]].copy()
    fits = []
    for cadence, period in CADENCES.items():
        cutoffs = training_cutoff(months.loc[ids], period)
        for cutoff, batch in cutoffs.groupby(cutoffs):
            train_ids = months.index[months <= cutoff].sort_values()
            test_ids = batch.index
            labels = y.loc[train_ids]
            encoder = make_preprocessor().set_params(sparse_threshold=0)
            a = encoder.fit_transform(x.loc[train_ids])
            b = encoder.transform(x.loc[test_ids])
            knn = neighbor_means(a, b, labels.to_numpy(), [3201])[:, 0]
            boost = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, max_iter=120,
                                                  max_leaf_nodes=15, min_samples_leaf=40,
                                                  learning_rate=0.075, l2_regularization=2,
                                                  early_stopping=False, random_state=670)
            boosted = boost.fit(a, labels).predict(b)
            grouped = group_forecast(groups.loc[train_ids], labels, groups.loc[test_ids])
            # Fixed epochs, no validation-based stopping. Log counts reduce the emphasis on large classes.
            net = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1.0, random_state=670,
                               batch_size=128, learning_rate_init=0.001)
            log_counts = np.log1p(labels.to_numpy())
            for _ in range(24):
                net.partial_fit(a, log_counts)
            neural = np.maximum(0, np.expm1(net.predict(b)))
            forecasts = (labels.median(), grouped, knn, boosted, (knn + boosted + grouped) / 3, neural)
            for method, values in zip(METHODS, forecasts):
                scores.loc[test_ids, f"{cadence}_{method}"] = values
            fits.append(dict(cadence=cadence, last_eligible_month=f"{cutoff // 12}-{cutoff % 12 + 1:02}",
                             train_n=len(train_ids), forecast_n=len(test_ids)))
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Missing forecast")
    scores.insert(0, "month", x.loc[ids, "month"])
    return scores, fits


def main(split):
    selection_file = OUT / "validation.json"
    if split == "test":
        selected = json.loads(selection_file.read_text(encoding="utf-8"))["selected_learner"]
    with threadpool_limits(limits=1):
        frame, fits = score_year(split)
    columns = frame.columns.drop(["month", "actual"])
    scores = {method: metrics(frame.actual, frame[method]) for method in columns}
    if split == "validation":
        candidates = [f"{c}_{m}" for c in CADENCES for m in LEARNERS]
        selected = min(candidates, key=lambda c: scores[c]["mae"])
    summary = dict(split=split, n=len(frame), selected_learner=selected, metrics=scores, fits=fits)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / f"{split}_predictions.csv", lineterminator="\n")
    (OUT / f"{split}.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    print(json.dumps({"selected": selected, "metrics": scores}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["validation", "test"])
    main(parser.parse_args().split)
