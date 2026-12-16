
"""Regression tests for independent benchmark component outcomes."""

import unittest

from unittest.mock import patch

from benchmarks.retrieval.dataset import (
    load_dataset,
    select_cases,
)

from benchmarks.retrieval.execution import (
    create_assessor,
    execute_assessment,
)

from benchmarks.retrieval.metrics import (
    evaluate_retrieval,
)

from benchmarks.retrieval.runner import (
    component_statuses,
    overall_component_status,
    comparison_observation_passed,
    summarize_configuration,
    execute_observation,
    run_benchmark,
)

from benchmarks.retrieval.schedule import (
    ExperimentConfiguration,
    build_schedule,
)

from config.settings import Settings


class ComponentStatusTests(unittest.TestCase):

    def test_successful_retrieval(self):

        self.assertEqual(
            component_statuses(
                "B2",
                {"status": "success"},
            ),
            ("success", "not_applicable"),
        )

    def test_failed_retrieval(self):

        self.assertEqual(
            component_statuses("B5", None),
            ("failed", "not_executed"),
        )

    def test_degraded_retrieval(self):

        self.assertEqual(
            component_statuses(
                "B5",
                {"status": "degraded"},
            ),
            ("degraded", "not_executed"),
        )

    def test_retrieval_fallback(self):

        self.assertEqual(
            component_statuses(
                "B5",
                {
                    "status": "success",
                    "fallback_used": True,
                },
            ),
            ("degraded", "not_executed"),
        )

    def test_successful_assessment(self):

        self.assertEqual(
            component_statuses(
                "B5",
                {
                    "status": "success",
                    "sufficiency": {
                        "status": "success",
                    },
                },
            ),
            ("success", "success"),
        )

    def test_degraded_assessment(self):

        self.assertEqual(
            component_statuses(
                "B5",
                {
                    "status": "success",
                    "sufficiency": {
                        "status": "degraded",
                    },
                },
            ),
            ("success", "degraded"),
        )

    def test_assessment_exception(self):

        self.assertEqual(
            component_statuses(
                "B5",
                {
                    "status": "success",
                    "assessment_error_type": (
                        "RuntimeError"
                    ),
                },
            ),
            ("success", "failed"),
        )

    def test_missing_assessment(self):

        self.assertEqual(
            component_statuses(
                "B5",
                {"status": "success"},
            ),
            ("success", "failed"),
        )

    def test_b4_degradation(self):

        self.assertEqual(
            component_statuses(
                "B4",
                {"status": "degraded"},
            ),
            ("not_applicable", "degraded"),
        )

    def test_b4_exception(self):

        self.assertEqual(
            component_statuses("B4", None),
            ("not_applicable", "failed"),
        )

    def test_overall_success(self):

        self.assertEqual(
            overall_component_status(
                "success",
                "success",
            ),
            "success",
        )

    def test_overall_degraded(self):

        self.assertEqual(
            overall_component_status(
                "success",
                "degraded",
            ),
            "degraded",
        )

    def test_overall_failed(self):

        self.assertEqual(
            overall_component_status(
                "success",
                "failed",
            ),
            "failed",
        )

    def test_comparison_permits_assessor_degradation(self):

        self.assertTrue(
            comparison_observation_passed({
                "retrieval_status": "success",
                "assessment_status": "degraded",
                "status": "degraded",
            })
        )

    def test_comparison_rejects_retrieval_degradation(self):

        self.assertFalse(
            comparison_observation_passed({
                "retrieval_status": "degraded",
                "assessment_status": "not_executed",
                "status": "degraded",
            })
        )

    def test_comparison_rejects_assessor_exception(self):

        self.assertFalse(
            comparison_observation_passed({
                "retrieval_status": "success",
                "assessment_status": "failed",
                "status": "failed",
            })
        )


class FakeExecution:

    def __init__(self, result):

        self.result = result

    def discover(self, query):

        return {"query": query}

    def evaluate_pool(self, case, pool, acceptance):

        return dict(self.result)


class ComponentIsolationTests(unittest.TestCase):

    def setUp(self):

        self.dataset = load_dataset()

        self.case = select_cases(
            self.dataset,
            ["C01"],
        )[0]

        self.settings = Settings()

        self.configuration = ExperimentConfiguration(
            identifier="R0-A0-S1",
            representation="R0",
            acceptance="A0",
            assessor="S1",
        )

        self.entry = build_schedule(
            [self.case],
            "B5",
            repetitions=1,
            configurations=[self.configuration],
        )[0]

        keys = list(self.case["relevant_keys"])

        self.retrieval_result = {
            "status": "success",
            "fallback_used": False,
            "final_keys": keys,
            "final_evaluation": evaluate_retrieval(
                self.case,
                keys,
            ),
            "timing": {
                "shared_discovery": True,
                "semantic_discovery_seconds": 0.1,
                "acceptance_seconds": 0.001,
                "fusion_seconds": 0.001,
            },
        }

    def execute(self):

        return execute_observation(
            self.entry,
            self.case,
            self.dataset,
            None,
            {
                "R0": FakeExecution(
                    self.retrieval_result
                ),
            },
            {"S1": object()},
            {},
        )

    def summarize(self, result):

        retrieval, assessment = component_statuses(
            "B5",
            result,
        )

        observation = {
            "schedule": self.entry.to_dict(),
            "status": overall_component_status(
                retrieval,
                assessment,
            ),
            "retrieval_status": retrieval,
            "assessment_status": assessment,
            "result": result,
        }

        return summarize_configuration(
            [observation],
            {self.case["id"]: self.case},
            "B5",
        )

    def degraded_assessment(self):

        assessor = create_assessor(
            "S1",
            self.settings,
            inference=lambda messages: "Invalid JSON",
        )

        return execute_assessment(
            assessor,
            self.dataset,
            self.case,
            self.retrieval_result["final_keys"],
        )

    def test_degradation_preserves_retrieval_status(self):

        assessment = self.degraded_assessment()

        self.assertEqual(
            assessment["status"],
            "degraded",
        )

        with patch(
            "benchmarks.retrieval.runner.execute_assessment",
            return_value=assessment,
        ):

            result = self.execute()

        self.assertEqual(
            result["status"],
            "success",
        )

        self.assertEqual(
            result["sufficiency"]["status"],
            "degraded",
        )

    def test_degradation_preserves_retrieval_metrics(self):

        result = dict(self.retrieval_result)

        result["sufficiency"] = (
            self.degraded_assessment()
        )

        summary = self.summarize(result)

        self.assertEqual(
            summary["retrieval_outcomes"]["success"],
            1,
        )

        self.assertEqual(
            summary["assessment_outcomes"]["degraded"],
            1,
        )

        self.assertEqual(
            summary["successful_final_retrieval"]
            ["full"]["relevant"]["macro_recall"],
            1.0,
        )

        self.assertEqual(
            summary["sufficiency"]
            ["joint_success_per_scheduled_observation"],
            0.0,
        )

    def test_degradation_preserves_retrieval_latency(self):

        result = dict(self.retrieval_result)

        result["sufficiency"] = (
            self.degraded_assessment()
        )

        summary = self.summarize(result)

        self.assertIn(
            "semantic_discovery_seconds",
            summary["latency"],
        )

        self.assertNotIn(
            "assessment_seconds",
            summary["latency"],
        )

    def test_exception_preserves_retrieval_result(self):

        with patch(
            "benchmarks.retrieval.runner.execute_assessment",
            side_effect=RuntimeError(
                "Simulated assessment exception"
            ),
        ):

            result = self.execute()

        self.assertEqual(
            result["status"],
            "success",
        )

        self.assertEqual(
            result["assessment_error_type"],
            "RuntimeError",
        )

        self.assertEqual(
            result["final_keys"],
            self.retrieval_result["final_keys"],
        )

        summary = self.summarize(result)

        self.assertEqual(
            summary["retrieval_outcomes"]["success"],
            1,
        )

        self.assertEqual(
            summary["assessment_outcomes"]["failed"],
            1,
        )

        self.assertEqual(
            summary["failed_retrievals_scored_as_empty"],
            0,
        )

        self.assertEqual(
            summary["sufficiency"]
            ["missing_assessment_observations"],
            1,
        )

        self.assertEqual(
            summary["sufficiency"]
            ["joint_success_per_scheduled_observation"],
            0.0,
        )

    def test_degraded_retrieval_skips_assessment(self):

        self.retrieval_result["status"] = "degraded"

        with patch(
            "benchmarks.retrieval.runner.execute_assessment"
        ) as assessment:

            result = self.execute()

        assessment.assert_not_called()

        self.assertNotIn(
            "sufficiency",
            result,
        )

    def test_fallback_skips_assessment(self):

        self.retrieval_result["fallback_used"] = True

        with patch(
            "benchmarks.retrieval.runner.execute_assessment"
        ) as assessment:

            self.execute()

        assessment.assert_not_called()

    def test_degraded_warmup_does_not_abort(self):

        def assessor_factory(identifier, settings):

            return create_assessor(
                identifier,
                settings,
                inference=lambda messages: "Invalid JSON",
            )

        report = run_benchmark(
            self.settings,
            self.dataset,
            [self.case],
            "B4",
            repetitions=1,
            assessor_factory=assessor_factory,
        )

        self.assertEqual(
            report["schedule_count"],
            2,
        )

        self.assertEqual(
            report["summary"]["degraded"],
            1,
        )

        self.assertFalse(
            report["execution_passed"],
        )

        self.assertTrue(
            report["comparison_execution_passed"],
        )

        warmup = next(
            item["warmup"]
            for item in report["initialization"]
            if item["configuration"] == "S1"
        )

        self.assertEqual(
            warmup["status"],
            "degraded",
        )


if __name__ == "__main__":

    unittest.main()
