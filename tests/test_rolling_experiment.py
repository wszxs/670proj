"""Regression tests for the exploratory extension, generated with OpenAI Codex."""

import unittest

import numpy as np
import pandas as pd

from scripts.rolling_experiment import group_forecast, training_cutoff


class RollingExperimentTests(unittest.TestCase):
    def test_release_lag_at_quarter_and_year_boundaries(self):
        jan = 2026 * 12
        months = np.arange(jan, jan + 4)
        np.testing.assert_array_equal(training_cutoff(months, 1), months - 2)
        np.testing.assert_array_equal(training_cutoff(months, 3), [jan - 2] * 3 + [jan + 1])

    def test_unseen_groups_fall_back_and_new_titles_keep_pool_history(self):
        train = pd.DataFrame(dict(pool=["a", "a", "b"], class_type=["level"] * 3,
                                  summer=[True] * 3, class_name=["one", "one", "two"]))
        labels = pd.Series([4, 4, 16])
        query = pd.DataFrame(dict(pool=["b", "new"], class_type=["level", "new"],
                                  summer=[True, True], class_name=["new", "new"]))
        np.testing.assert_allclose(group_forecast(train, labels, query), [(40 + 16) / 11, 4])
