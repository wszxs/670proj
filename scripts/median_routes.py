"""Exploratory MAE experiments, generated with OpenAI Codex.

Run 'select' on 2024–25, then 'replay' on the previously inspected 2026 period.
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from scripts.poisson_experiment import ROOT, load_split, make_preprocessor, metrics


OUT = ROOT / "results/median_routes"
K = 3201
CANDIDATES = ["knn_mean", "knn_median", "weighted_median", "residual", "gated_residual",
              "seasonal", "gated_seasonal"]


def neighbor_predictions(a, b, y):
    """Identical neighbors for all three summaries. Stable training order is by ID."""
    if len(a) < K:
        raise ValueError("Insufficient eligible training labels")
    batches = []
    for start in range(0, len(b), 96):
        d2 = cdist(b[start:start + 96], a, metric="sqeuclidean").round(12)
        idx = np.argsort(d2, axis=1, kind="stable")[:, :K]
        labels = y[idx]
        dist = np.sqrt(np.take_along_axis(d2, idx, axis=1))
        weights = 1 / np.maximum(dist, 1e-12)
        weights = np.where((dist == 0).any(axis=1, keepdims=True), dist == 0, weights)
        order = np.argsort(labels, axis=1, kind="stable")
        cumulative = np.take_along_axis(weights, order, axis=1).cumsum(axis=1)
        pos = (cumulative >= 0.5 * cumulative[:, -1:]).argmax(axis=1)
        weighted = np.take_along_axis(labels, order, axis=1)[np.arange(len(pos)), pos]
        batches.append(np.column_stack([labels.mean(axis=1), np.median(labels, axis=1), weighted]))
    return np.vstack(batches)


def corrections(history, query, levels):
    correction = np.zeros(len(query))
    for keys in levels:
        stats = history.groupby(keys).residual_target.agg(["median", "count"])
        matches = query[keys].join(stats, on=keys)
        n = matches["count"].fillna(0).to_numpy()
        correction = (10 * correction + n * matches["median"].fillna(0).to_numpy()) / (10 + n)
    return correction


def learned_strength(prior, method):
    """Use paired out-of-time errors; require improvement in a majority of months."""
    strengths = {}
    for bucket, g in prior.dropna(subset=[method]).groupby("coverage"):
        if g.origin.nunique() < 3:
            continue
        gap = g[method] - g.global_median
        base_error = (g.actual - g.global_median).abs()
        best_loss = base_error.mean()
        for w in (0.5, 1.0):
            loss = (g.actual - g.global_median - w * gap).abs()
            monthly_gain = (base_error - loss).groupby(g.origin).mean()
            if loss.mean() < best_loss and (monthly_gain > 0).mean() > 0.5:
                strengths[bucket] = w
                best_loss = loss.mean()
    return strengths


def backtest(mode):
    parts = ["train", "validation"] if mode == "select" else ["train", "validation", "test"]
    inputs = [load_split(ROOT / "data/processed", split) for split in parts]
    x, y, months = [pd.concat(items, verify_integrity=True) for items in zip(*inputs)]
    f = x[["pool", "class_type", "half_hour"]].copy()
    f["summer"] = x.month.isin([7, 8])
    f["origin"] = months
    f["actual"] = y
    f["coverage"] = pd.cut(np.expm1(x.log_attendance_count).round(), [-1, 0, 19, np.inf],
                           labels=["unseen", "1-19", "20+" ]).astype(str)
    f[["global_median", "residual", "seasonal", "residual_target"]] = np.nan
    evaluation = (months // 12).isin([2024, 2025] if mode == "select" else [2026])
    for month, batch in months.groupby(months, sort=True):
        prior = f.loc[months <= month - 2]
        if prior.empty:
            continue
        ids = batch.index
        base = prior.actual.median()
        f.loc[ids, "global_median"] = base
        f.loc[ids, "residual_target"] = y.loc[ids] - base
        usable = prior.dropna(subset=["residual_target"])
        for method, keys in (
            ("residual", [["class_type"], ["pool", "class_type"], ["pool", "class_type", "half_hour"]]),
            ("seasonal", [["class_type", "summer"], ["pool", "class_type", "summer"],
                          ["pool", "class_type", "summer", "half_hour"]]),
        ):
            adjustment = corrections(usable, f.loc[ids], keys)
            f.loc[ids, method] = np.maximum(0, base + adjustment)
            if evaluation.loc[ids].all():
                weights = f.loc[ids, "coverage"].map(learned_strength(prior, method)).fillna(0)
                f.loc[ids, "weight_" + method] = weights
                f.loc[ids, "gated_" + method] = base + weights * (f.loc[ids, method] - base)
        if evaluation.loc[ids].all():
            sorted_ids = prior.index.sort_values()
            encoder = make_preprocessor().set_params(sparse_threshold=0)
            a = encoder.fit_transform(x.loc[sorted_ids])
            b = encoder.transform(x.loc[ids])
            f.loc[ids, CANDIDATES[:3]] = neighbor_predictions(a, b, y.loc[sorted_ids].to_numpy())
    return f.loc[evaluation].drop(columns="residual_target")


def summer_analysis(f, method):
    # Same months in both years. Decompose the change in paired MAE (method minus baseline).
    f = f.loc[f.origin % 12 < 8].copy()
    f["gap"] = (f.actual - f[method]).abs() - (f.actual - f.global_median).abs()
    groups = f.groupby(["pool", "class_type", "summer"]).gap.agg(["size", "mean"]).unstack("summer")
    weights = groups["size"].fillna(0) / groups["size"].sum()
    rates = groups["mean"].fillna(0)
    common = weights.gt(0).all(axis=1)
    within = weights.mean(axis=1) * (rates[True] - rates[False])
    mix = rates.mean(axis=1) * (weights[True] - weights[False])
    change = weights[True] * rates[True] - weights[False] * rates[False]
    terms = pd.DataFrame({"jan_jun_n": groups["size"][False].fillna(0),
                          "jul_aug_n": groups["size"][True].fillna(0),
                          "jan_jun_gap": groups["mean"][False], "jul_aug_gap": groups["mean"][True],
                          "within": within.where(common, 0), "mix": mix.where(common, 0),
                          "exclusive": change.where(~common, 0)})
    return terms


def main(mode):
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = None
    if mode == "replay":
        chosen = json.loads((OUT / "select.json").read_text())["selected"]
    f = backtest(mode)
    methods = ["global_median", *CANDIDATES]
    if not np.isfinite(f[methods]).all().all():
        raise ValueError("Missing forecast")
    scores = {m: metrics(f.actual, f[m]) for m in methods}
    if chosen is None:
        chosen = min(CANDIDATES, key=lambda m: scores[m]["mae"])
    result = dict(n=len(f), selected=chosen, scores=scores, by_year={}, summer={})
    details = []
    for year, rows in f.groupby(f.origin // 12):
        result["by_year"][int(year)] = {m: metrics(rows.actual, rows[m]) for m in methods}
        if year >= 2025:
            split = "validation" if year == 2025 else "test"
            prior = pd.read_csv(ROOT / f"results/rolling/{split}_predictions.csv", index_col="lesson_id")
            rows = rows.join(prior[["monthly_mlp"]], validate="one_to_one")
            if rows.monthly_mlp.isna().any():
                raise ValueError("Missing prior neural-network forecasts")
        for m in dict.fromkeys([chosen, "monthly_mlp"] if year >= 2025 else [chosen]):
            terms = summer_analysis(rows, m)
            result["summer"][f"{year}_{m}"] = terms[["within", "mix", "exclusive"]].sum().to_dict()
            details.append(terms.assign(year=year, method=m))
    pd.concat(details).to_csv(OUT / f"{mode}_summer_groups.csv", lineterminator="\n")
    f.to_csv(OUT / f"{mode}_predictions.csv", lineterminator="\n")
    (OUT / f"{mode}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["select", "replay"])
    main(parser.parse_args().mode)
