
import copy
import unittest

from benchmarks.calibration import (
    BASELINE_POLICY,
    evaluate_policy,
    generate_policies,
    run_calibration,
    selection_key,
    verify_baseline,
)

from benchmarks.candidate_cache import (
    CachedQuery,
    CandidateScore,
)


class TestCalibration(unittest.TestCase):

    def setUp(self):

        self.queries = [
            CachedQuery(
                query_id="q01",
                query="GPU",
                group="exact",
                split="calibration",
                expected=("hardware.gpu",),
                candidates=(
                    CandidateScore(
                        "hardware.gpu",
                        5,
                        0.8,
                    ),
                    CandidateScore(
                        "hardware.cpu",
                        0,
                        0.64,
                    ),
                ),
                elapsed_seconds=0.1,
            ),

            CachedQuery(
                query_id="q02",
                query="Orchids",
                group="unrelated",
                split="calibration",
                expected=(),
                candidates=(
                    CandidateScore(
                        "hardware.gpu",
                        0,
                        0.55,
                    ),
                ),
                elapsed_seconds=0.1,
            ),
        ]

        self.baseline = evaluate_policy(
            BASELINE_POLICY,
            self.queries,
            include_details=True,
        )

        self.historical = {
            "methods": {
                "hybrid": copy.deepcopy(
                    self.baseline
                )
            }
        }

    def test_configuration_count(self):

        self.assertEqual(
            len(generate_policies()),
            480,
        )

    def test_configuration_uniqueness(self):

        policies = generate_policies()

        self.assertEqual(
            len(policies),
            len(set(policies)),
        )

    def test_baseline_included(self):

        self.assertIn(
            BASELINE_POLICY,
            generate_policies(),
        )

    def test_baseline_metrics(self):

        summary = self.baseline["summary"]

        self.assertEqual(
            summary["top1_accuracy"],
            1.0,
        )

        self.assertEqual(
            summary["false_positive_rate"],
            0.0,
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

    def test_mean_returned_results(self):

        self.assertEqual(
            self.baseline["summary"][
                "mean_returned_results"
            ],
            1.0,
        )

    def test_baseline_verification(self):

        verify_baseline(
            self.baseline,
            self.historical,
        )

    def test_baseline_ranking_mismatch(self):

        historical = copy.deepcopy(
            self.historical
        )

        historical["methods"]["hybrid"][
            "queries"
        ][0]["retrieved"] = [
            "hardware.cpu",
            "hardware.gpu",
        ]

        with self.assertRaises(RuntimeError):

            verify_baseline(
                self.baseline,
                historical,
            )

    def test_baseline_metric_mismatch(self):

        historical = copy.deepcopy(
            self.historical
        )

        historical["methods"]["hybrid"][
            "summary"
        ]["top1_accuracy"] = 0.5

        with self.assertRaises(RuntimeError):

            verify_baseline(
                self.baseline,
                historical,
            )

    def test_false_positive_priority(self):

        better = copy.deepcopy(
            self.baseline
        )

        worse = copy.deepcopy(
            self.baseline
        )

        worse["summary"][
            "false_positive_rate"
        ] = 0.5

        self.assertLess(
            selection_key(better),
            selection_key(worse),
        )

    def test_validation_split_rejected(self):

        query = CachedQuery(
            query_id="validation01",
            query="GPU",
            group="exact",
            split="validation",
            expected=("hardware.gpu",),
            candidates=(),
            elapsed_seconds=0.0,
        )

        with self.assertRaises(ValueError):

            run_calibration(
                [query],
                self.historical,
            )

    def test_empty_queries_rejected(self):

        with self.assertRaises(ValueError):

            run_calibration(
                [],
                self.historical,
            )

    def test_complete_calibration(self):

        report = run_calibration(
            self.queries,
            self.historical,
        )

        self.assertTrue(
            report["baseline_verified"]
        )

        self.assertEqual(
            report["configuration_count"],
            480,
        )

        self.assertEqual(
            report["evaluation_count"],
            960,
        )

        self.assertEqual(
            len(report["best_by_algorithm"]),
            3,
        )

        self.assertLessEqual(
            selection_key(report["best"]),
            selection_key(report["baseline"]),
        )

    def test_baseline_mismatch_aborts_calibration(self):

        historical = copy.deepcopy(
            self.historical
        )

        historical["methods"]["hybrid"][
            "queries"
        ][0]["retrieved"] = []

        with self.assertRaises(RuntimeError):

            run_calibration(
                self.queries,
                historical,
            )


if __name__ == "__main__":
    unittest.main()
