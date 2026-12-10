"""Tests for median-route experiments, generated with OpenAI Codex."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import median_routes as routes


class MedianRoutesTests(unittest.TestCase):
    def test_common_neighbors_and_zero_distance_weighting(self):
        with patch.object(routes, "K", 3):
            a = np.array([[0.], [1.], [2.], [9.]])
            preds = routes.neighbor_predictions(a, a[:1], np.array([1, 4, 10, 20]))
        np.testing.assert_allclose(preds, [[5, 4, 1]])

    def test_gate_requires_consistent_improvement_across_months(self):
        prior = pd.DataFrame({"origin": [1, 2, 3], "coverage": "20+", "global_median": 4,
                              "actual": [6, 6, 7], "residual": 6})
        self.assertEqual(routes.learned_strength(prior, "residual"), {"20+": 1})
        self.assertEqual(routes.learned_strength(prior.iloc[:2], "residual"), {})

    def test_decomposition_reconstructs_gap_with_exclusive_groups(self):
        frame = pd.DataFrame({"origin": [0, 0, 6, 6, 6], "summer": [False, False, True, True, True],
                              "pool": ["a", "b", "a", "c", "a"], "class_type": "level",
                              "actual": 0, "model": [2, 3, 4, 1, 7], "global_median": 1})
        terms = routes.summer_analysis(frame, "model")
        observed = frame.groupby("summer").model.mean()
        self.assertAlmostEqual(terms[["within", "mix", "exclusive"]].sum().sum(),
                               observed[True] - observed[False])
