
import copy
import unittest

from benchmarks.dataset import load_dataset

from benchmarks.validation import (
    BASELINE_POLICY,
    CANDIDATE_POLICY,
    EXPECTED_MODEL_IDENTITY,
    EXPECTED_VECTOR_DIMENSIONS,
    compare_reports,
    enrich_report,
    frozen_configuration,
    verify_dataset,
    verify_model_identity,
    verify_vector_dimensions,
)

from scripts.validate_retrieval import (
    verify_query_coverage,
)


class TestFrozenProtocol(unittest.TestCase):

    def test_baseline_weight(self):

        self.assertEqual(
            BASELINE_POLICY.lexical_weight,
            1.0,
        )

    def test_candidate_weight(self):

        self.assertEqual(
            CANDIDATE_POLICY.lexical_weight,
            0.25,
        )

    def test_only_lexical_weight_differs(self):

        configuration = frozen_configuration()

        baseline = dict(
            configuration["baseline"]
        )

        candidate = dict(
            configuration["candidate"]
        )

        baseline.pop("algorithm")

        candidate.pop("algorithm")

        baseline.pop("lexical_weight")

        candidate.pop("lexical_weight")

        self.assertEqual(
            baseline,
            candidate,
        )

    def test_frozen_dataset(self):

        queries = verify_dataset(
            load_dataset()
        )

        self.assertEqual(
            len(queries),
            20,
        )

        self.assertTrue(all(
            query["split"] == "validation"
            for query in queries
        ))

    def test_changed_dataset_rejected(self):

        dataset = load_dataset()

        dataset["memories"][0]["content"] += (
            " Modified."
        )

        with self.assertRaises(RuntimeError):

            verify_dataset(
                dataset
            )

    def test_model_identity_accepted(self):

        verify_model_identity(
            EXPECTED_MODEL_IDENTITY
        )

    def test_model_identity_rejected(self):

        with self.assertRaises(RuntimeError):

            verify_model_identity(
                "different-model@digest"
            )

    def test_dimensions_accepted(self):

        verify_vector_dimensions(
            EXPECTED_VECTOR_DIMENSIONS
        )

    def test_dimensions_rejected(self):

        with self.assertRaises(RuntimeError):

            verify_vector_dimensions(
                384
            )


class TestValidationDecision(unittest.TestCase):

    def make_report(
        self,
        positive_results,
        negative_results=None,
    ):

        if negative_results is None:
            negative_results = []

        return {
            "method": "test",

            "queries": [
                {
                    "query_id": "test01",

                    "query": "Synthetic positive query",

                    "group": "exact",

                    "split": "validation",

                    "expected": ["memory.correct"],

                    "retrieved": positive_results,

                    "elapsed_seconds": 0.1,
                },
                {
                    "query_id": "test02",

                    "query": "Synthetic negative query",

                    "group": "unrelated",

                    "split": "validation",

                    "expected": [],

                    "retrieved": negative_results,

                    "elapsed_seconds": 0.1,
                },
            ],
        }

    def setUp(self):

        self.baseline = enrich_report(
            self.make_report([
                "memory.irrelevant",
                "memory.correct",
            ])
        )

        self.candidate = enrich_report(
            self.make_report([
                "memory.correct",
                "memory.irrelevant",
            ])
        )

    def test_relevant_count(self):

        self.assertEqual(
            self.baseline["summary"][
                "total_relevant_results"
            ],
            1,
        )

    def test_irrelevant_count(self):

        self.assertEqual(
            self.baseline["summary"][
                "total_irrelevant_results"
            ],
            1,
        )

    def test_returned_precision(self):

        self.assertEqual(
            self.baseline["summary"][
                "returned_precision"
            ],
            0.5,
        )

    def test_mean_irrelevant_results(self):

        self.assertEqual(
            self.baseline["summary"][
                "mean_irrelevant_results"
            ],
            0.5,
        )

    def test_missing_memory_recorded(self):

        report = enrich_report(
            self.make_report([
                "memory.irrelevant"
            ])
        )

        self.assertEqual(
            report["queries"][0]["missing"],
            ["memory.correct"],
        )

    def test_group_summaries(self):

        self.assertEqual(
            set(self.baseline["groups"]),
            {"exact", "unrelated"},
        )

    def test_accept_improved_candidate(self):

        result = compare_reports(
            self.baseline,
            self.candidate,
        )

        self.assertEqual(
            result["decision"],
            "accept_candidate",
        )

        self.assertTrue(
            result["all_requirements_passed"]
        )

        self.assertTrue(
            result["ranking_improved"]
        )

    def test_retain_baseline_on_tie(self):

        result = compare_reports(
            self.baseline,
            self.baseline,
        )

        self.assertEqual(
            result["decision"],
            "retain_baseline",
        )

        self.assertTrue(
            result["all_requirements_passed"]
        )

        self.assertFalse(
            result["ranking_improved"]
        )

    def test_reject_recall_regression(self):

        candidate = enrich_report(
            self.make_report([
                "memory.irrelevant"
            ])
        )

        result = compare_reports(
            self.baseline,
            candidate,
        )

        self.assertEqual(
            result["decision"],
            "retain_baseline",
        )

        self.assertFalse(
            result["checks"][
                "recall_at_5"
            ]["passed"]
        )

    def test_reject_false_positive_regression(self):

        candidate = enrich_report(
            self.make_report(
                ["memory.correct"],
                ["memory.irrelevant"],
            )
        )

        result = compare_reports(
            self.baseline,
            candidate,
        )

        self.assertEqual(
            result["decision"],
            "retain_baseline",
        )

        self.assertFalse(
            result["checks"][
                "false_positive_rate"
            ]["passed"]
        )

    def test_reject_precision_regression(self):

        candidate = enrich_report(
            self.make_report([
                "memory.correct",
                "memory.irrelevant",
                "memory.extra",
            ])
        )

        result = compare_reports(
            self.baseline,
            candidate,
        )

        self.assertFalse(
            result["checks"][
                "returned_precision"
            ]["passed"]
        )

        self.assertEqual(
            result["decision"],
            "retain_baseline",
        )

    def test_reject_increased_noise(self):

        candidate = enrich_report(
            self.make_report([
                "memory.correct",
                "memory.irrelevant",
                "memory.extra",
            ])
        )

        result = compare_reports(
            self.baseline,
            candidate,
        )

        self.assertFalse(
            result["checks"][
                "mean_irrelevant_results"
            ]["passed"]
        )

    def test_reject_hit_at_3_regression(self):

        candidate = copy.deepcopy(
            self.candidate
        )

        candidate["summary"]["hit_at_3"] = 0.0

        result = compare_reports(
            self.baseline,
            candidate,
        )

        self.assertFalse(
            result["checks"][
                "hit_at_3"
            ]["passed"]
        )

    def test_changed_rankings_counted(self):

        result = compare_reports(
            self.baseline,
            self.candidate,
        )

        self.assertEqual(
            result["changed_query_count"],
            1,
        )

    def test_query_mismatch_rejected(self):

        candidate = copy.deepcopy(
            self.candidate
        )

        candidate["queries"][0]["query_id"] = (
            "different-query"
        )

        with self.assertRaises(ValueError):

            compare_reports(
                self.baseline,
                candidate,
            )

    def test_missing_query_rejected(self):

        candidate = copy.deepcopy(
            self.candidate
        )

        candidate["queries"].pop()

        with self.assertRaises(ValueError):

            compare_reports(
                self.baseline,
                candidate,
            )

    def test_calibration_query_rejected(self):

        report = self.make_report([
            "memory.correct"
        ])

        report["queries"][0]["split"] = (
            "calibration"
        )

        with self.assertRaises(ValueError):

            enrich_report(report)

    def test_duplicate_query_rejected(self):

        report = self.make_report([
            "memory.correct"
        ])

        report["queries"].append(
            report["queries"][0]
        )

        with self.assertRaises(ValueError):

            enrich_report(report)

    def test_duplicate_memory_rejected(self):

        report = self.make_report([
            "memory.correct",
            "memory.correct",
        ])

        with self.assertRaises(ValueError):

            enrich_report(report)

    def test_result_limit_enforced(self):

        report = self.make_report([
            f"memory.{index}"
            for index in range(6)
        ])

        with self.assertRaises(ValueError):

            enrich_report(report)

    def test_empty_report_rejected(self):

        with self.assertRaises(ValueError):

            enrich_report({
                "queries": [],
            })

    def test_undefined_metric_rejected(self):

        candidate = enrich_report(
            self.make_report([])
        )

        with self.assertRaises(ValueError):

            compare_reports(
                self.baseline,
                candidate,
            )

    def test_query_coverage(self):

        queries = [
            {
                "id": record["query_id"],

                "query": record["query"],

                "group": record["group"],

                "split": record["split"],

                "expected": record["expected"],
            }
            for record in self.baseline["queries"]
        ]

        verify_query_coverage(
            self.baseline,
            queries,
        )

    def test_incomplete_coverage_rejected(self):

        with self.assertRaises(RuntimeError):

            verify_query_coverage(
                self.baseline,
                [],
            )


if __name__ == "__main__":
    unittest.main()
