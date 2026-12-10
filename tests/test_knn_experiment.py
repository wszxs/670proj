import unittest

import numpy as np

from scripts.knn_experiment import neighbor_means


class KnnExperimentTests(unittest.TestCase):
    def test_equal_distance_uses_input_id_order_and_uniform_weights(self):
        train = np.array([[1.], [-1.], [0.]])
        query = np.array([[0.], [1.]])
        labels = np.array([8, 20, 2])
        actual = neighbor_means(train, query, labels, [1, 2, 3])
        np.testing.assert_allclose(actual, [[2, 5, 10], [8, 5, 10]])

    def test_too_many_neighbors_rejected(self):
        with self.assertRaises(ValueError):
            neighbor_means(np.array([[1.]]), np.array([[0.]]), np.array([3]), [2])
