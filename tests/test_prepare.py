import unittest
from datetime import datetime

from scripts.prepare import Lesson, NY, clean, features_by_split, parse_start


def lesson(key, date, attendance, registration, pool="a", kind="level 1"):
    return Lesson(key, datetime.fromisoformat(date).replace(tzinfo=NY),
                  "q", pool, kind, key, attendance, registration)


class PreparationTests(unittest.TestCase):
    def test_schedule_uses_local_date_in_winter_and_summer(self):
        self.assertEqual(parse_start("01/19/2024 12:00:00 AM").isoformat(),
                         "2024-01-18T19:00:00-05:00")
        self.assertEqual(parse_start("08/12/2023 06:00:00 PM").hour, 14)

    def test_month_cutoff_and_training_only_fallback(self):
        rows = [
            lesson("nov", "2024-11-30", 10, None),
            lesson("dec", "2024-12-01", 30, 20),
            lesson("jan", "2025-01-01", 80, 200),
            lesson("feb", "2025-02-28", 40, 50, pool="new"),
            lesson("mar", "2025-03-01", 25, None),
            lesson("apr", "2025-04-01", 45, 60, pool="new", kind="unseen"),
        ]
        features, _, pred = features_by_split(rows[::-1])
        self.assertIsNone(features["train"][0]["history_attendance_mean"])
        jan, feb, mar, apr = features["validation"]
        self.assertEqual((jan["history_attendance_mean"], jan["history_registration_mean"]), (10, None))
        self.assertEqual((feb["history_attendance_source"], feb["history_attendance_mean"]), ("class_type", 20))
        self.assertEqual(mar["history_attendance_mean"], 40)
        self.assertEqual(mar["history_registration_mean"], 110)
        self.assertEqual((apr["history_attendance_source"], apr["history_attendance_mean"]), ("train", 20))
        self.assertEqual([p["training_median"] for p in pred], [10, 20, 20, 20])
        self.assertNotIn("total_attendance", jan)
        self.assertNotIn("total_registration", jan)

    def test_cohort_duplicates_conflicts_zero_and_missing(self):
        row = {"Session": "", "Borough": "Q", "Swimming Pool": "Pool",
               "Class Type": "", "StartTime": "08/12/2023 06:00:00 PM",
               "Total Registration": "", "Total Attendance": "0", "ClassName": "Learn to Swim A"}
        rows = [row, row.copy(), dict(row, ClassName="Learn to Swim B"),
                dict(row, ClassName="Learn to Swim B", **{"Total Attendance": "3"}),
                dict(row, ClassName="Learn to Swim Water Test"),
                dict(row, ClassName="Dive"), dict(row, ClassName="Learn to Swim C", **{"Total Attendance": ""})]
        kept, audit = clean(rows)
        self.assertEqual([entry["status"] for entry in audit],
                         ["kept", "exact_duplicate", "conflicting_key", "conflicting_key",
                          "water_test", "outside_cohort", "missing_identity_or_target"])
        self.assertEqual((kept[0].attendance, kept[0].registration, kept[0].kind), (0, None, "unknown"))


if __name__ == "__main__":
    unittest.main()
