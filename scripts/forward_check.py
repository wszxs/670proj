"""Apply the frozen protocol to a newly downloaded official CSV. Generated with OpenAI Codex."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.median_routes import corrections, learned_strength
from scripts.poisson_experiment import metrics
from scripts.prepare import COLUMNS, ROOT, clean, parse_start, read_snapshot


OUT = ROOT / "results/forward"


def forecasts(lessons):
    f = pd.DataFrame([dict(lesson_id=l.lesson_id, pool=l.pool, class_type=l.kind,
                           origin=l.month_index, half_hour=l.start.hour * 2 + l.start.minute // 30,
                           actual=l.attendance) for l in lessons]).set_index("lesson_id")
    if not f.index.is_unique:
        raise ValueError("Duplicate lesson IDs")
    f[["global_median", "residual", "residual_target"]] = np.nan
    f["coverage"] = "unseen"
    for month, batch in f.groupby("origin", sort=True):
        prior = f.loc[f.origin <= month - 2]
        if prior.empty:
            continue
        ids = batch.index
        base = prior.actual.median()
        keys = ["pool", "class_type"]
        count = batch[keys].join(prior.groupby(keys).size().rename("n"), on=keys).n.fillna(0)
        f.loc[ids, "coverage"] = pd.cut(count, [-1, 0, 19, np.inf], labels=["unseen", "1-19", "20+"]).astype(str)
        f.loc[ids, "residual_target"] = batch.actual - base
        f.loc[ids, "global_median"] = base
        adj = corrections(prior.dropna(subset=["residual_target"]), batch,
                          [["class_type"], keys, [*keys, "half_hour"]])
        f.loc[ids, "residual"] = np.maximum(0, base + adj)
        shift = f.loc[ids, "residual"] - base
        weights = f.loc[ids, "coverage"].map(learned_strength(prior, "residual")).fillna(0)
        f.loc[ids, "adaptive"] = base + weights * shift
        f.loc[ids, "fixed_half"] = base + 0.5 * (count > 0) * shift
    return f


def run(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != set(COLUMNS):
            raise ValueError("Expected NYC Open Data CSV export")
        rows = list(reader)
    latest = max(parse_start(row["StartTime"]) for row in rows)
    fresh = [r for r in rows if "2026-09" <= parse_start(r["StartTime"]).strftime("%Y-%m") <= "2026-11"]
    new, _ = clean(fresh)
    info = dict(latest_source_class=latest.isoformat(), new_lessons=len(new),
                csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    out = OUT / info["csv_sha256"]
    out.mkdir(parents=True, exist_ok=True)
    if new:
        historical, _ = clean(read_snapshot())
        f = forecasts(historical + new).loc[[l.lesson_id for l in new]]
        scores = {m: metrics(f.actual, f[m]) for m in ["global_median", "adaptive", "fixed_half"]}
        info.update(status="complete" if latest.strftime("%Y-%m") > "2026-11" else "interim",
                    scores=scores, primary_gain=scores["global_median"]["mae"] - scores["adaptive"]["mae"],
                    fixed_gain=scores["global_median"]["mae"] - scores["fixed_half"]["mae"],
                    adaptive_over_fixed=scores["fixed_half"]["mae"] - scores["adaptive"]["mae"],
                    monthly_n={f"2026-{m:02}": int((f.origin == 2026 * 12 + m - 1).sum()) for m in (9,10,11)})
        f.to_csv(out / "new_period_predictions.csv", lineterminator="\n")
    else:
        info["status"] = "no eligible records in window"
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    run(parser.parse_args().csv)
