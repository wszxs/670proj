"""Rebuild the lesson cohort, release-lagged features and 2025 baselines."""

import csv
import gzip
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import groupby
from math import sqrt
from pathlib import Path
from statistics import fmean, median
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/aquatics-2026-11-28.csv.gz"
SHA256 = "1e123f0b5955cf4e6bfe8154f9f49787282e9a8d4f01ed03ea9f27e8543fc523"
NY = ZoneInfo("America/New_York")
UNKNOWN = "unknown"
SPLITS = {2021: "train", 2022: "train", 2023: "train", 2024: "train",
          2025: "validation", 2026: "test"}
COLUMNS = ["Session", "Borough", "Swimming Pool", "Class Type", "StartTime",
           "Total Registration", "Total Attendance", "ClassName"]


def normalize(value):
    return " ".join(value.replace("’", "'").casefold().split())


def cohort_rule(name, kind):
    if "water test" in name:
        return "water_test"
    if "learn to swim" in name:
        return "named_lesson"
    # Reviewed equivalents in the snapshot. Require both title and source type.
    if (("senior beginner level" in name and kind in {"level 1", "level 2"})
            or ("children intermediate level 3" in name and kind == "level 3")
            or (kind == "tot" and re.search(r"\bparent(?:s)? and (?:tiny )?tots?\b", name))):
        return "reviewed_lesson"
    return "outside_cohort"


def parse_start(value):
    utc = datetime.strptime(value, "%m/%d/%Y %I:%M:%S %p").replace(tzinfo=timezone.utc)
    return utc.astimezone(NY)


@dataclass
class Lesson:
    lesson_id: str
    start: datetime
    borough: str
    pool: str
    kind: str
    name: str
    attendance: int
    registration: int | None

    @property
    def month_index(self):
        return self.start.year * 12 + self.start.month - 1


def read_snapshot():
    raw = gzip.decompress(RAW.read_bytes())
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Raw snapshot SHA-256 mismatch")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    if reader.fieldnames != COLUMNS:
        raise ValueError(f"Unexpected columns: {reader.fieldnames}")
    return list(reader)


def clean(rows):
    audit, candidates, seen = [], defaultdict(list), set()
    for row_number, row in enumerate(rows, start=2):
        start = parse_start(row["StartTime"])
        name = normalize(row["ClassName"])
        kind = normalize(row["Class Type"]) or UNKNOWN
        kind = {"lv 1": "level 1", "lv 2": "level 2"}.get(kind, kind)
        borough = normalize(row["Borough"]) or UNKNOWN
        pool = normalize(row["Swimming Pool"])
        rule = cohort_rule(name, kind)
        entry = dict(source_row=row_number, year=start.year, cohort_rule=rule,
                     status="kept", lesson_id="", pool=pool, class_name=name)
        audit.append(entry)
        raw_key = tuple(row[col] for col in COLUMNS)
        if raw_key in seen:
            entry["status"] = "exact_duplicate"
            continue
        seen.add(raw_key)
        if rule in {"water_test", "outside_cohort"}:
            entry["status"] = rule
            continue
        if not pool or not name or not row["Total Attendance"].strip():
            entry["status"] = "missing_identity_or_target"
            continue
        attendance = int(row["Total Attendance"])
        registration = int(row["Total Registration"]) if row["Total Registration"].strip() else None
        if attendance < 0 or (registration is not None and registration < 0):
            raise ValueError(f"Negative count at source row {row_number}")
        key = [borough, pool, start.isoformat(), name, kind]
        lesson_id = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:24]
        entry["lesson_id"] = lesson_id
        lesson = Lesson(lesson_id, start, borough, pool, kind, name, attendance, registration)
        candidates[lesson_id].append((lesson, entry))

    kept = []
    for matches in candidates.values():
        if len(matches) == 1:
            kept.append(matches[0][0])
        else:
            for _, entry in matches:
                entry["status"] = "conflicting_key"
    return sorted(kept, key=lambda x: (x.start, x.lesson_id)), audit


class Totals:
    def __init__(self):
        self.sums = Counter()
        self.counts = Counter()

    def add(self, lesson):
        for field in ("attendance", "registration"):
            value = getattr(lesson, field)
            if value is not None:
                self.sums[field] += value
                self.counts[field] += 1


def historical_mean(field, pair, category, training):
    for source, totals in (("pool_type", pair), ("class_type", category), ("train", training)):
        if totals.counts[field]:
            return totals.sums[field] / totals.counts[field], source
    return None, "unavailable"


def features_by_split(lessons):
    """Advance the history cursor only when another calendar month becomes eligible."""
    features, targets = defaultdict(list), defaultdict(list)
    validation = []
    ordered = sorted(lessons, key=lambda x: (x.start, x.lesson_id))
    pairs, categories = defaultdict(Totals), defaultdict(Totals)
    training, train_counts = Totals(), []
    cursor = 0
    for month, batch in groupby(ordered, key=lambda x: x.month_index):
        while cursor < len(ordered) and ordered[cursor].month_index <= month - 2:
            old = ordered[cursor]
            pairs[old.pool, old.kind].add(old)
            categories[old.kind].add(old)
            if SPLITS[old.start.year] == "train":
                training.add(old)
                train_counts.append(old.attendance)
            cursor += 1
        training_median = median(train_counts) if train_counts else None
        for lesson in batch:
            start = lesson.start
            split = SPLITS[start.year]
            pair = pairs[lesson.pool, lesson.kind]
            category = categories[lesson.kind]
            record = dict(lesson_id=lesson.lesson_id, pool=lesson.pool, borough=lesson.borough,
                          class_type=lesson.kind, class_type_missing=int(lesson.kind == UNKNOWN),
                          month=start.month, weekday=start.weekday(), start_minute=start.hour * 60 + start.minute)
            for field in ("attendance", "registration"):
                value, source = historical_mean(field, pair, category, training)
                record[f"history_{field}_mean"] = value
                record[f"history_{field}_source"] = source
                record[f"pool_type_{field}_count"] = pair.counts[field]
            features[split].append(record)
            targets[split].append(dict(lesson_id=lesson.lesson_id, start_local=start.isoformat(),
                                       total_attendance=lesson.attendance))
            if split == "validation":
                validation.append(dict(lesson_id=lesson.lesson_id, actual=lesson.attendance,
                                       training_median=training_median,
                                       pool_type_mean=record["history_attendance_mean"]))
    return features, targets, validation


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(predictions):
    results = {}
    for model in ("training_median", "pool_type_mean"):
        errors = [r[model] - r["actual"] for r in predictions]
        results[model] = dict(n=len(errors), mae=fmean(map(abs, errors)),
                              rmse=sqrt(fmean(e ** 2 for e in errors)))
    return results


def main():
    rows = read_snapshot()
    lessons, audit = clean(rows)
    features, targets, validation = features_by_split(lessons)
    out = ROOT / "data/processed"
    clean_table = [
        dict(lesson_id=x.lesson_id, split=SPLITS[x.start.year], start_local=x.start.isoformat(),
             borough=x.borough, pool=x.pool, class_type=x.kind, class_name=x.name,
             total_attendance=x.attendance, total_registration=x.registration)
        for x in lessons
    ]
    write_csv(out / "clean_lessons.csv", clean_table)
    for split in ("train", "validation", "test"):
        write_csv(out / f"{split}_features.csv", features[split])
        write_csv(out / f"{split}_targets.csv", targets[split])
    write_csv(out / "row_audit.csv", audit)
    write_csv(out / "validation_predictions.csv", validation)
    summary = dict(
        snapshot_sha256=SHA256, raw_rows=len(rows), clean_rows=len(lessons),
        raw_class_type_missing=sum(not r["Class Type"].strip() for r in rows),
        clean_class_type_missing=sum(x.kind == UNKNOWN for x in lessons),
        clean_registration_missing=sum(x.registration is None for x in lessons),
        clean_zero_attendance=sum(x.attendance == 0 for x in lessons),
        conflicting_keys=len({a["lesson_id"] for a in audit if a["status"] == "conflicting_key"}),
        cohort_rules=Counter(a["cohort_rule"] for a in audit),
        year_counts={year: Counter(a["status"] for a in audit if a["year"] == year) for year in SPLITS},
        splits={s: dict(n=len(t), first=t[0]["start_local"], last=t[-1]["start_local"])
                for s, t in targets.items()},
        validation_history_sources=Counter(r["history_attendance_source"] for r in features["validation"]),
        validation_metrics=metrics(validation))
    report = ROOT / "results/data_baselines.json"
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
