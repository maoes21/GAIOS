
import unittest

from benchmarks.metrics import (
    evaluate_query,
    percentile,
    summarize_results,
    unique_keys,
)


class TestBenchmarkMetrics(unittest.TestCase):

    def test_perfect_top1(self):

        result = evaluate_query(
            ["gpu"],
            ["gpu"],
        )

        self.assertEqual(
            result["top1"],
            1,
        )

        self.assertEqual(
            result["reciprocal_rank"],
            1.0,
        )

    def test_second_rank(self):

        result = evaluate_query(
            ["gpu"],
            ["cpu", "gpu"],
        )

        self.assertEqual(
            result["top1"],
            0,
        )

        self.assertEqual(
            result["hit_at_3"],
            1,
        )

        self.assertEqual(
            result["reciprocal_rank"],
            0.5,
        )

    def test_missing_relevant_result(self):

        result = evaluate_query(
            ["gpu"],
            ["cpu"],
        )

        self.assertEqual(
            result["recall_at_5"],
            0.0,
        )

        self.assertEqual(
            result["reciprocal_rank"],
            0.0,
        )

    def test_multiple_relevant_memories(self):

        result = evaluate_query(
            ["gpu", "cpu", "ram"],
            ["gpu", "cpu", "os"],
        )

        self.assertAlmostEqual(
            result["recall_at_5"],
            2 / 3,
        )

    def test_fixed_precision_cutoff(self):

        result = evaluate_query(
            ["gpu"],
            ["gpu"],
        )

        self.assertAlmostEqual(
            result["precision_at_5"],
            0.2,
        )

    def test_empty_positive_result(self):

        result = evaluate_query(
            ["gpu"],
            [],
        )

        self.assertEqual(
            result["top1"],
            0,
        )

        self.assertEqual(
            result["precision_at_5"],
            0.0,
        )

    def test_negative_query_correctly_empty(self):

        result = evaluate_query(
            [],
            [],
        )

        self.assertFalse(
            result["positive"]
        )

        self.assertFalse(
            result["false_positive"]
        )

        self.assertIsNone(
            result["top1"]
        )

    def test_negative_query_false_positive(self):

        result = evaluate_query(
            [],
            ["gpu"],
        )

        self.assertTrue(
            result["false_positive"]
        )

    def test_duplicate_keys_removed(self):

        self.assertEqual(
            unique_keys([
                "gpu",
                "gpu",
                "cpu",
            ]),
            ["gpu", "cpu"],
        )

        result = evaluate_query(
            ["gpu"],
            ["gpu", "gpu"],
        )

        self.assertEqual(
            result["recall_at_5"],
            1.0,
        )

        self.assertEqual(
            result["precision_at_5"],
            0.2,
        )

    def test_top_five_cutoff(self):

        result = evaluate_query(
            ["gpu"],
            [
                "a", "b", "c",
                "d", "e", "gpu",
            ],
        )

        self.assertEqual(
            result["recall_at_5"],
            0.0,
        )

    def test_hit_at_three_cutoff(self):

        result = evaluate_query(
            ["gpu"],
            ["a", "b", "c", "gpu"],
        )

        self.assertEqual(
            result["hit_at_3"],
            0,
        )

        self.assertEqual(
            result["reciprocal_rank"],
            0.25,
        )

    def test_percentile_nearest_rank(self):

        self.assertEqual(
            percentile(
                list(range(1, 101)),
                95,
            ),
            95,
        )

    def test_percentile_empty(self):

        self.assertIsNone(
            percentile([], 95)
        )

    def test_invalid_percentile(self):

        with self.assertRaises(ValueError):
            percentile([1, 2], 101)

    def test_invalid_latency(self):

        with self.assertRaises(ValueError):
            percentile(
                [float("nan")],
                95,
            )

    def test_aggregate_metrics(self):

        records = [
            {
                "metrics": evaluate_query(
                    ["gpu"],
                    ["gpu"],
                ),
                "elapsed_seconds": 0.1,
            },
            {
                "metrics": evaluate_query(
                    ["cpu"],
                    ["gpu", "cpu"],
                ),
                "elapsed_seconds": 0.2,
            },
            {
                "metrics": evaluate_query(
                    [],
                    [],
                ),
                "elapsed_seconds": 0.3,
            },
            {
                "metrics": evaluate_query(
                    [],
                    ["ram"],
                ),
                "elapsed_seconds": 0.4,
            },
        ]

        summary = summarize_results(
            records
        )

        self.assertEqual(
            summary["query_count"],
            4,
        )

        self.assertEqual(
            summary["positive_count"],
            2,
        )

        self.assertEqual(
            summary["negative_count"],
            2,
        )

        self.assertAlmostEqual(
            summary["top1_accuracy"],
            0.5,
        )

        self.assertAlmostEqual(
            summary["mrr_at_5"],
            0.75,
        )

        self.assertAlmostEqual(
            summary["false_positive_rate"],
            0.5,
        )

        self.assertAlmostEqual(
            summary["median_latency_seconds"],
            0.25,
        )

    def test_empty_summary(self):

        summary = summarize_results([])

        self.assertEqual(
            summary["query_count"],
            0,
        )

        self.assertIsNone(
            summary["top1_accuracy"]
        )

        self.assertIsNone(
            summary["false_positive_rate"]
        )

    def test_positive_only_summary(self):

        summary = summarize_results([
            {
                "metrics": evaluate_query(
                    ["gpu"],
                    ["gpu"],
                ),
                "elapsed_seconds": 0.1,
            },
        ])

        self.assertIsNone(
            summary["false_positive_rate"]
        )

    def test_negative_only_summary(self):

        summary = summarize_results([
            {
                "metrics": evaluate_query(
                    [],
                    [],
                ),
                "elapsed_seconds": 0.1,
            },
        ])

        self.assertIsNone(
            summary["top1_accuracy"]
        )

        self.assertEqual(
            summary["false_positive_rate"],
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
