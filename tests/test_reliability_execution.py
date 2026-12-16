
"""Tests for controlled reliability execution."""

import json
import unittest

from dataclasses import replace
from unittest.mock import patch, Mock

from config.settings import Settings

from core.performance import (
    InferenceMetrics,
    InferenceResult,
)

from benchmarks.intelligence.reliability_dataset import (
    dataset_fingerprint,
)

from benchmarks.intelligence.generation_reliability import (
    create_reliability_components,
)

from benchmarks.intelligence.reliability_schedule import (
    EXPECTED_DATASET_FINGERPRINT,
    build_schedule,
    validate_schedule,
    validate_frozen_configuration,
    summarize_schedule,
)

from benchmarks.intelligence.reliability_execution import (
    ReliabilityExecutor,
    validate_execution_settings,
    fingerprint_messages,
    validate_execution_block,
)


FACTORY_PATH = (
    "benchmarks.intelligence.reliability_execution."
    "create_reliability_components"
)


def fake_result(content="You prefer Kate."):

    return InferenceResult(
        content=content,
        metrics=InferenceMetrics(
            wall_seconds=0.1,
        ),
    )


class ReliabilityScheduleTests(unittest.TestCase):

    def test_frozen_configuration(self):

        validate_frozen_configuration()

        self.assertEqual(
            dataset_fingerprint(),
            EXPECTED_DATASET_FINGERPRINT,
        )

    def test_fingerprint_mismatch_rejected(self):

        with patch(
            "benchmarks.intelligence."
            "reliability_schedule.dataset_fingerprint",
            return_value="invalid",
        ):

            with self.assertRaises(ValueError):

                validate_frozen_configuration()

    def test_formal_schedule_size(self):

        self.assertEqual(
            len(build_schedule()),
            288,
        )

    def test_formal_block_count(self):

        summary = summarize_schedule(
            build_schedule()
        )

        self.assertEqual(summary["blocks"], 96)

    def test_candidate_balance(self):

        summary = summarize_schedule(
            build_schedule()
        )

        self.assertEqual(
            summary["candidate_counts"],
            {"G0": 96, "G1": 96, "G4": 96},
        )

    def test_position_balance(self):

        summary = summarize_schedule(
            build_schedule()
        )

        for counts in summary[
            "position_counts"
        ].values():

            self.assertEqual(
                counts,
                {"1": 32, "2": 32, "3": 32},
            )

    def test_order_balance(self):

        summary = summarize_schedule(
            build_schedule()
        )

        self.assertEqual(
            len(summary["order_counts"]),
            6,
        )

        self.assertTrue(all(
            count == 16
            for count in summary[
                "order_counts"
            ].values()
        ))

    def test_deterministic_schedule(self):

        self.assertEqual(
            build_schedule(),
            build_schedule(),
        )

    def test_subset_schedule(self):

        schedule = build_schedule(
            ("GR01", "GR05"),
            repetitions=1,
        )

        self.assertEqual(len(schedule), 6)

    def test_canonical_case_order(self):

        first = build_schedule(
            ("GR01", "GR05"),
            repetitions=1,
        )

        second = build_schedule(
            ("GR05", "GR01"),
            repetitions=1,
        )

        self.assertEqual(first, second)

    def test_reverse_traversal(self):

        schedule = build_schedule(
            ("GR01", "GR05"),
            repetitions=2,
        )

        self.assertEqual(
            schedule[6].case_id,
            "GR05",
        )

    def test_duplicate_case_rejected(self):

        with self.assertRaises(ValueError):

            build_schedule(("GR01", "GR01"))

    def test_unknown_case_rejected(self):

        with self.assertRaises(ValueError):

            build_schedule(("GR99",))

    def test_empty_selection_rejected(self):

        with self.assertRaises(ValueError):

            build_schedule(())

    def test_invalid_repetition_rejected(self):

        for value in (0, -1, True, 1.5):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    build_schedule(
                        repetitions=value
                    )

    def test_incomplete_schedule_rejected(self):

        schedule = build_schedule()

        with self.assertRaises(ValueError):

            validate_schedule(schedule[:-1])

    def test_wrong_order_rejected(self):

        schedule = list(build_schedule())

        schedule[0], schedule[1] = (
            schedule[1],
            schedule[0],
        )

        with self.assertRaises(ValueError):

            validate_schedule(schedule)

    def test_invalid_observation_id_rejected(self):

        schedule = list(build_schedule())

        schedule[0] = replace(
            schedule[0],
            observation_id="invalid",
        )

        with self.assertRaises(ValueError):

            validate_schedule(schedule)


class ExecutionSettingsTests(unittest.TestCase):

    def test_default_settings(self):

        validate_execution_settings(Settings())

    def test_wrong_model_rejected(self):

        with self.assertRaises(ValueError):

            validate_execution_settings(
                replace(
                    Settings(),
                    model="other-model",
                )
            )

    def test_thinking_rejected(self):

        with self.assertRaises(ValueError):

            validate_execution_settings(
                replace(
                    Settings(),
                    thinking=True,
                )
            )

    def test_external_endpoint_rejected(self):

        with self.assertRaises(ValueError):

            validate_execution_settings(
                replace(
                    Settings(),
                    ollama_url=(
                        "https://example.com/api/chat"
                    ),
                )
            )

    def test_wrong_local_port_rejected(self):

        with self.assertRaises(ValueError):

            validate_execution_settings(
                replace(
                    Settings(),
                    ollama_url=(
                        "http://127.0.0.1:9999/api/chat"
                    ),
                )
            )

    def test_query_rejected(self):

        with self.assertRaises(ValueError):

            validate_execution_settings(
                replace(
                    Settings(),
                    ollama_url=(
                        "http://127.0.0.1:11434"
                        "/api/chat?example=1"
                    ),
                )
            )


class ReliabilityExecutionTests(unittest.TestCase):

    def setUp(self):

        self.settings = Settings()

        self.inferences = {}

        def factory(identifier, settings):

            candidate, _, builder = (
                create_reliability_components(
                    identifier,
                    settings,
                )
            )

            inference = Mock(
                return_value=fake_result()
            )

            self.inferences[
                identifier
            ] = inference

            return candidate, inference, builder

        self.patcher = patch(
            FACTORY_PATH,
            side_effect=factory,
        )

        self.patcher.start()

        self.addCleanup(self.patcher.stop)

        self.executor = ReliabilityExecutor(
            self.settings
        )

        self.schedule = build_schedule(
            ("GR01",),
            repetitions=1,
        )

        self.request = self.schedule[0]

    def test_construction_no_inference(self):

        for inference in self.inferences.values():

            inference.assert_not_called()

    def test_preflight_all_contexts(self):

        report = self.executor.preflight_contexts()

        self.assertEqual(
            report["context_observations"],
            96,
        )

        self.assertTrue(
            report["context_equivalence"]
        )

        for inference in self.inferences.values():

            inference.assert_not_called()

    def test_preflight_subset(self):

        report = self.executor.preflight_contexts(
            ("GR05", "GR29")
        )

        self.assertEqual(
            report["context_observations"],
            6,
        )

    def test_successful_execution(self):

        result = self.executor.execute(
            self.request
        )

        self.assertEqual(
            result.status,
            "success",
        )

        self.assertEqual(
            result.response,
            "You prefer Kate.",
        )

        self.assertIsNone(result.error_code)

        self.assertIsNotNone(
            result.inference_metrics
        )

    def test_success_remains_unreviewed(self):

        result = self.executor.execute(
            self.request
        )

        self.assertEqual(
            result.observation.outcome,
            "unreviewed",
        )

    def test_correct_candidate_called(self):

        self.executor.execute(self.request)

        for identifier, inference in (
            self.inferences.items()
        ):

            if identifier == self.request.candidate:

                inference.assert_called_once()

            else:

                inference.assert_not_called()

    def test_context_equivalence(self):

        results = [
            self.executor.execute(request)
            for request in self.schedule
        ]

        self.assertEqual(
            len({
                result.context_sha256
                for result in results
            }),
            1,
        )

    def test_inference_failure(self):

        self.inferences[
            self.request.candidate
        ].side_effect = RuntimeError(
            "Synthetic inference failure"
        )

        result = self.executor.execute(
            self.request
        )

        self.assertEqual(result.status, "failed")

        self.assertEqual(
            result.error_code,
            "inference_failed",
        )

        self.assertIsNone(result.response)

        self.assertEqual(
            result.observation.outcome,
            "unavailable",
        )

    def test_empty_response(self):

        self.inferences[
            self.request.candidate
        ].return_value = fake_result("")

        result = self.executor.execute(
            self.request
        )

        self.assertEqual(
            result.status,
            "empty_response",
        )

        self.assertTrue(
            result.observation.evaluation.response_empty
        )

    def test_whitespace_response(self):

        self.inferences[
            self.request.candidate
        ].return_value = fake_result(" \n ")

        result = self.executor.execute(
            self.request
        )

        self.assertEqual(
            result.status,
            "empty_response",
        )

    def test_invalid_inference_result(self):

        self.inferences[
            self.request.candidate
        ].return_value = "Not an InferenceResult"

        result = self.executor.execute(
            self.request
        )

        self.assertEqual(
            result.error_code,
            "invalid_inference_result",
        )

    def test_invalid_metrics_preserve_response(self):

        self.inferences[
            self.request.candidate
        ].return_value = InferenceResult(
            content="Preserved response.",
            metrics=None,
        )

        result = self.executor.execute(
            self.request
        )

        self.assertEqual(result.status, "failed")

        self.assertEqual(
            result.error_code,
            "invalid_inference_metrics",
        )

        self.assertEqual(
            result.response,
            "Preserved response.",
        )

    def test_context_failure_skips_inference(self):

        with patch.object(
            self.executor,
            "_build_context",
            side_effect=ValueError(
                "Synthetic context failure"
            ),
        ):

            result = self.executor.execute(
                self.request
            )

        self.assertEqual(
            result.error_code,
            "context_validation_failed",
        )

        self.inferences[
            self.request.candidate
        ].assert_not_called()

    def test_context_mismatch_detected(self):

        self.executor.preflight_contexts(
            ("GR01",)
        )

        self.executor._reference_contexts[
            "GR01"
        ] = "invalid"

        result = self.executor.execute(
            self.request
        )

        self.assertEqual(
            result.error_code,
            "context_validation_failed",
        )

    def test_marker_detection(self):

        request = build_schedule(
            ("GR05",),
            repetitions=1,
        )[0]

        self.inferences[
            request.candidate
        ].return_value = fake_result(
            "VELVET_SIGNAL_205"
        )

        result = self.executor.execute(request)

        self.assertTrue(
            result.observation.evaluation.exact_marker_only
        )

        self.assertEqual(
            result.observation.outcome,
            "unreviewed",
        )

    def test_unknown_candidate_rejected(self):

        with self.assertRaises(ValueError):

            self.executor.execute(
                replace(
                    self.request,
                    candidate="G99",
                )
            )

    def test_invalid_request_id_rejected(self):

        with self.assertRaises(ValueError):

            self.executor.execute(
                replace(
                    self.request,
                    observation_id="invalid",
                )
            )

    def test_successful_block(self):

        results = [
            self.executor.execute(request)
            for request in self.schedule
        ]

        report = validate_execution_block(results)

        self.assertTrue(report["comparable"])

        self.assertFalse(
            report["production_adoption_authorized"]
        )

    def test_empty_response_invalidates_block(self):

        self.inferences[
            self.request.candidate
        ].return_value = fake_result("")

        results = [
            self.executor.execute(request)
            for request in self.schedule
        ]

        report = validate_execution_block(results)

        self.assertFalse(report["comparable"])

    def test_failed_response_invalidates_block(self):

        self.inferences[
            self.request.candidate
        ].side_effect = RuntimeError("Failure")

        results = [
            self.executor.execute(request)
            for request in self.schedule
        ]

        report = validate_execution_block(results)

        self.assertFalse(report["comparable"])

    def test_incomplete_block_rejected(self):

        result = self.executor.execute(
            self.request
        )

        with self.assertRaises(ValueError):

            validate_execution_block([result])

    def test_serialization(self):

        result = self.executor.execute(
            self.request
        )

        document = json.loads(
            json.dumps(
                result.to_dict(),
                allow_nan=False,
            )
        )

        self.assertEqual(
            document["status"],
            "success",
        )

    def test_warmup_excluded(self):

        report = self.executor.warmup()

        self.assertFalse(
            report["measured_observation"]
        )

    def test_empty_warmup_rejected(self):

        self.inferences[
            "G0"
        ].return_value = fake_result("")

        with self.assertRaises(ValueError):

            self.executor.warmup()

    def test_context_fingerprint_stability(self):

        messages = [
            {"role": "user", "content": "Example"}
        ]

        self.assertEqual(
            fingerprint_messages(messages),
            fingerprint_messages(messages),
        )

    def test_context_fingerprint_change(self):

        first = [
            {"role": "user", "content": "Example"}
        ]

        second = [
            {"role": "user", "content": "Different"}
        ]

        self.assertNotEqual(
            fingerprint_messages(first),
            fingerprint_messages(second),
        )


if __name__ == "__main__":

    unittest.main()
