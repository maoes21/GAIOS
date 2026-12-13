
import unittest

from core.similarity import cosine_similarity


class TestCosineSimilarity(unittest.TestCase):

    def test_identical_vectors(self):
        self.assertAlmostEqual(
            cosine_similarity(
                [1.0, 2.0],
                [1.0, 2.0],
            ),
            1.0,
        )

    def test_opposite_vectors(self):
        self.assertAlmostEqual(
            cosine_similarity(
                [1.0, 2.0],
                [-1.0, -2.0],
            ),
            -1.0,
        )

    def test_orthogonal_vectors(self):
        self.assertAlmostEqual(
            cosine_similarity(
                [1.0, 0.0],
                [0.0, 1.0],
            ),
            0.0,
        )

    def test_magnitude_independence(self):
        self.assertAlmostEqual(
            cosine_similarity(
                [1.0, 2.0],
                [10.0, 20.0],
            ),
            1.0,
        )

    def test_empty_vectors(self):
        with self.assertRaises(ValueError):
            cosine_similarity([], [])

    def test_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            cosine_similarity(
                [1.0],
                [1.0, 2.0],
            )

    def test_zero_vector(self):
        with self.assertRaises(ValueError):
            cosine_similarity(
                [0.0, 0.0],
                [1.0, 2.0],
            )

    def test_nonfinite_values(self):
        with self.assertRaises(ValueError):
            cosine_similarity(
                [float("nan"), 1.0],
                [1.0, 2.0],
            )

    def test_nonnumeric_values(self):
        with self.assertRaises(ValueError):
            cosine_similarity(
                ["invalid", 1.0],
                [1.0, 2.0],
            )


if __name__ == "__main__":
    unittest.main()
