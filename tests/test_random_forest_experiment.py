import unittest
from unittest.mock import patch

import pandas as pd

from scripts import random_forest_experiment as forest
from scripts.poisson_experiment import CATEGORIES, NUMERIC


class RandomForestExperimentTests(unittest.TestCase):
    def test_december_attendance_can_only_change_february_forecast(self):
        train = pd.DataFrame({field: ["known"] * 20 for field in CATEGORIES})
        train[NUMERIC] = 1.0
        valid = train.iloc[:2].copy()
        valid["pool"] = "new pool"
        december = 2024 * 12 + 11
        months = pd.Series([december - 1] * 10 + [december] * 10)
        origins = pd.Series([december + 1, december + 2])
        labels = pd.Series([2] * 10 + [20] * 10)
        with patch.object(forest, "DEPTHS", (2,)), patch.dict(forest.FOREST, n_estimators=5):
            predictions, batches = forest.fit_grid(train, valid, labels, months, origins)
        self.assertEqual([batch["training_n"] for batch in batches], [10, 20])
        self.assertEqual(predictions[2].iloc[0], 2)
        self.assertGreater(predictions[2].iloc[1], 2)
