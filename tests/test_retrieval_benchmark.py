
import copy
import unittest

from collections import Counter
from unittest.mock import Mock

from benchmarks.dataset import (
    dataset_fingerprint,
    load_dataset,
    select_queries,
    validate_dataset,
)

from benchmarks.retrieval_benchmark import (
    evaluate_retriever,
    run_benchmark,
)


class TestBenchmarkDataset(unittest.TestCase):

    def setUp(self):
        self.dataset = load_dataset()

    def test_memory_count(self):

        self.assertEqual(
            len(self.dataset["memories"]),
            24,
        )

    def test_query_count(self):

        self.assertEqual(
            len(self.dataset["queries"]),
            60,
        )

    def test_group_distribution(self):

        counts = Counter(
            query["group"]
            for query in self.dataset["queries"]
        )

        self.assertEqual(
            len(counts),
            6,
        )

        self.assertTrue(
            all(
                count == 10
                for count in counts.values()
            )
        )

    def test_calibration_split(self):

        queries = select_queries(
            self.dataset,
            "calibration",
        )

        self.assertEqual(
            len(queries),
            40,
        )

    def test_validation_split(self):

        queries = select_queries(
            self.dataset,
            "validation",
        )

        self.assertEqual(
            len(queries),
            20,
        )

    def test_splits_are_disjoint(self):

        calibration = {
            query["id"]
            for query in select_queries(
                self.dataset,
                "calibration",
            )
        }

        validation = {
            query["id"]
            for query in select_queries(
                self.dataset,
                "validation",
            )
        }

        self.assertFalse(
            calibration & validation
        )

    def test_invalid_split(self):

        with self.assertRaises(ValueError):
            select_queries(
                self.dataset,
                "unknown",
            )

    def test_duplicate_memory_rejected(self):

        self.dataset["memories"].append(
            copy.deepcopy(
                self.dataset["memories"][0]
            )
        )

        with self.assertRaises(ValueError):
            validate_dataset(
                self.dataset
            )

    def test_duplicate_query_rejected(self):

        self.dataset["queries"].append(
            copy.deepcopy(
                self.dataset["queries"][0]
            )
        )

        with self.assertRaises(ValueError):
            validate_dataset(
                self.dataset
            )

    def test_unknown_expected_key_rejected(self):

        self.dataset["queries"][0]["expected"] = [
            "unknown.memory"
        ]

        with self.assertRaises(ValueError):
            validate_dataset(
                self.dataset
            )

    def test_invalid_negative_query_rejected(self):

        query = next(
            query
            for query in self.dataset["queries"]
            if query["group"] == "unrelated"
        )

        query["expected"] = [
            "hardware.gpu"
        ]

        with self.assertRaises(ValueError):
            validate_dataset(
                self.dataset
            )

    def test_fingerprint_is_deterministic(self):

        self.assertEqual(
            dataset_fingerprint(
                self.dataset
            ),
            dataset_fingerprint(
                copy.deepcopy(self.dataset)
            ),
        )

    def test_fingerprint_changes_with_content(self):

        original = dataset_fingerprint(
            self.dataset
        )

        self.dataset["memories"][0]["content"] = (
            "Different test graphics card"
        )

        changed = dataset_fingerprint(
            self.dataset
        )

        self.assertNotEqual(
            original,
            changed,
        )


class TestRetrievalBenchmark(unittest.TestCase):

    def setUp(self):

        self.queries = [
            {
                "id": "test01",
                "group": "exact",
                "split": "calibration",
                "query": "GPU",
                "expected": [
                    "hardware.gpu"
                ],
            },
            {
                "id": "test02",
                "group": "unrelated",
                "split": "calibration",
                "query": "Orchids",
                "expected": [],
            },
        ]

        self.retriever = Mock()

        self.retriever.last_semantic_error = None

        self.retriever.retrieve.side_effect = [
            [
                {
                    "key": "hardware.gpu",
                    "relevance_score": 5,
                }
            ],
            [],
        ]

    def test_evaluate_retriever(self):

        report = evaluate_retriever(
            self.retriever,
            self.queries,
            "lexical",
        )

        self.assertEqual(
            report["summary"]["top1_accuracy"],
            1.0,
        )

        self.assertEqual(
            report["summary"]["false_positive_rate"],
            0.0,
        )

    def test_individual_query_records(self):

        report = evaluate_retriever(
            self.retriever,
            self.queries,
            "lexical",
        )

        self.assertEqual(
            len(report["queries"]),
            2,
        )

        self.assertEqual(
            report["queries"][0]["retrieved"],
            ["hardware.gpu"],
        )

    def test_group_summaries(self):

        report = evaluate_retriever(
            self.retriever,
            self.queries,
            "lexical",
        )

        self.assertIn(
            "exact",
            report["groups"],
        )

        self.assertIn(
            "unrelated",
            report["groups"],
        )

    def test_latency_recorded(self):

        report = evaluate_retriever(
            self.retriever,
            self.queries,
            "lexical",
        )

        self.assertTrue(
            all(
                record["elapsed_seconds"] >= 0
                for record in report["queries"]
            )
        )

    def test_fallback_aborts_benchmark(self):

        self.retriever.last_semantic_error = (
            "Embedding unavailable"
        )

        with self.assertRaises(RuntimeError):
            evaluate_retriever(
                self.retriever,
                self.queries,
                "hybrid",
            )

    def test_run_multiple_methods(self):

        second = Mock()

        second.last_semantic_error = None

        second.retrieve.side_effect = [
            [
                {
                    "key": "hardware.gpu",
                    "semantic_score": 0.8,
                }
            ],
            [],
        ]

        reports = run_benchmark(
            {
                "lexical": self.retriever,
                "semantic": second,
            },
            self.queries,
        )

        self.assertEqual(
            set(reports),
            {"lexical", "semantic"},
        )

    def test_no_retrievers_rejected(self):

        with self.assertRaises(ValueError):
            run_benchmark(
                {},
                self.queries,
            )

    def test_no_queries_rejected(self):

        with self.assertRaises(ValueError):
            run_benchmark(
                {
                    "lexical": self.retriever
                },
                [],
            )


if __name__ == "__main__":
    unittest.main()
