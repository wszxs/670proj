import unittest

import pandas as pd

from scripts.poisson_experiment import align, release_batches


class PoissonExperimentTests(unittest.TestCase):
    def test_january_fit_excludes_unpublished_december_labels(self):
        # Integer months are counted from zero within each year, as in load_split.
        december = 2024 * 12 + 11
        training = pd.Series([december - 1, december], index=["nov", "dec"])
        validation = pd.Series([december + 1, december + 2, december + 12],
                               index=["jan", "feb", "dec_next"])
        fits = [(cutoff, list(training.index[train]), list(validation.index[valid]))
                for cutoff, train, valid in release_batches(training, validation)]
        self.assertEqual(fits, [(december - 1, ["nov"], ["jan"]),
                                (december, ["nov", "dec"], ["feb", "dec_next"])])

    def test_lesson_alignment_handles_reordering_and_rejects_mismatches(self):
        reference = pd.DataFrame(index=["a", "b"])
        outcomes = pd.Series([5, 7], index=["b", "a"])
        self.assertEqual(list(align(reference, outcomes)), [7, 5])
        for bad_ids in (["a", "a"], ["a", "c"]):
            with self.assertRaises(ValueError):
                align(reference, outcomes.set_axis(bad_ids))


if __name__ == "__main__":
    unittest.main()
