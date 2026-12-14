
import json
import unittest

from dataclasses import FrozenInstanceError

from core.performance import (
    InferenceMetrics,
    InferenceResult,
    RequestMetrics,
    duration_seconds,
    token_count,
    tokens_per_second,
)


class TestMetricNormalization(unittest.TestCase):

    def test_nanoseconds_to_seconds(self):

        self.assertEqual(
            duration_seconds(1_500_000_000),
            1.5,
        )

    def test_zero_duration(self):

        self.assertEqual(
            duration_seconds(0),
            0.0,
        )

    def test_invalid_durations(self):

        for value in (
            None,
            True,
            "1000",
            -1,
            float("nan"),
            float("inf"),
            float("-inf"),
            10 ** 1000,
        ):

            with self.subTest(value=value):

                self.assertIsNone(
                    duration_seconds(value)
                )

    def test_valid_token_counts(self):

        self.assertEqual(token_count(0), 0)

        self.assertEqual(token_count(42), 42)

    def test_invalid_token_counts(self):

        for value in (
            None,
            True,
            -1,
            1.5,
            "10",
        ):

            with self.subTest(value=value):

                self.assertIsNone(
                    token_count(value)
                )

    def test_throughput(self):

        self.assertEqual(
            tokens_per_second(120, 4.0),
            30.0,
        )

    def test_zero_token_throughput(self):

        self.assertEqual(
            tokens_per_second(0, 1.0),
            0.0,
        )

    def test_unavailable_throughput(self):

        for count, duration in (
            (None, 1.0),
            (10, None),
            (10, 0.0),
            (10, -1.0),
            (-1, 1.0),
            (10, float("nan")),
        ):

            with self.subTest(
                count=count,
                duration=duration,
            ):

                self.assertIsNone(
                    tokens_per_second(
                        count,
                        duration,
                    )
                )


class TestInferenceMetrics(unittest.TestCase):

    def test_complete_ollama_response(self):

        metrics = InferenceMetrics.from_ollama(
            {
                "total_duration": 5_000_000_000,

                "load_duration": 1_000_000_000,

                "prompt_eval_duration": 500_000_000,

                "eval_duration": 3_000_000_000,

                "prompt_eval_count": 1000,

                "eval_count": 90,
            },

            wall_seconds=5.1,
        )

        self.assertEqual(
            metrics.total_seconds,
            5.0,
        )

        self.assertEqual(
            metrics.load_seconds,
            1.0,
        )

        self.assertEqual(
            metrics.prompt_eval_seconds,
            0.5,
        )

        self.assertEqual(
            metrics.generation_seconds,
            3.0,
        )

        self.assertEqual(
            metrics.prompt_tokens,
            1000,
        )

        self.assertEqual(
            metrics.generated_tokens,
            90,
        )

        self.assertEqual(
            metrics.prompt_tokens_per_second,
            2000.0,
        )

        self.assertEqual(
            metrics.generation_tokens_per_second,
            30.0,
        )

    def test_missing_native_metrics(self):

        metrics = InferenceMetrics.from_ollama(
            {},
            wall_seconds=1.0,
        )

        self.assertEqual(
            metrics.wall_seconds,
            1.0,
        )

        self.assertIsNone(
            metrics.total_seconds
        )

        self.assertIsNone(
            metrics.prompt_tokens
        )

        self.assertIsNone(
            metrics.generation_tokens_per_second
        )

    def test_invalid_native_metrics(self):

        metrics = InferenceMetrics.from_ollama(
            {
                "load_duration": -100,

                "eval_count": True,

                "prompt_eval_count": "100",

                "eval_duration": float("inf"),
            },

            wall_seconds=1.0,
        )

        self.assertIsNone(
            metrics.load_seconds
        )

        self.assertIsNone(
            metrics.generated_tokens
        )

        self.assertIsNone(
            metrics.prompt_tokens
        )

        self.assertIsNone(
            metrics.generation_seconds
        )

    def test_serialization(self):

        metrics = InferenceMetrics(
            wall_seconds=2.0,

            generation_seconds=1.0,

            generated_tokens=30,
        )

        result = json.loads(
            json.dumps(
                metrics.to_dict(),
                allow_nan=False,
            )
        )

        self.assertEqual(
            result["generation_tokens_per_second"],
            30.0,
        )

    def test_metrics_are_immutable(self):

        metrics = InferenceMetrics(
            wall_seconds=1.0
        )

        with self.assertRaises(
            FrozenInstanceError
        ):

            metrics.wall_seconds = 2.0

    def test_result_associates_content_and_metrics(self):

        metrics = InferenceMetrics(
            wall_seconds=1.0
        )

        result = InferenceResult(
            content="Synthetic response",

            metrics=metrics,
        )

        self.assertEqual(
            result.content,
            "Synthetic response",
        )

        self.assertIs(
            result.metrics,
            metrics,
        )


class TestRequestMetrics(unittest.TestCase):

    def test_initial_state(self):

        metrics = RequestMetrics()

        self.assertEqual(
            metrics.status,
            "not_started",
        )

        self.assertIsNone(
            metrics.total_seconds
        )

        self.assertIsNone(
            metrics.application_overhead_seconds
        )

    def test_application_overhead(self):

        metrics = RequestMetrics(
            status="success",

            total_seconds=5.0,

            retrieval_seconds=0.5,

            history_seconds=0.5,

            context_seconds=0.5,

            inference_seconds=3.0,

            persistence_seconds=0.25,
        )

        self.assertAlmostEqual(
            metrics.application_overhead_seconds,
            0.25,
        )

    def test_failed_request_overhead_unavailable(self):

        metrics = RequestMetrics(
            status="failed",

            total_seconds=1.0,

            error_code="inference_failed",
        )

        self.assertIsNone(
            metrics.application_overhead_seconds
        )

    def test_nested_serialization(self):

        metrics = RequestMetrics(
            status="success",

            total_seconds=2.0,

            inference_metrics=InferenceMetrics(
                wall_seconds=1.0,

                generation_seconds=0.5,

                generated_tokens=20,
            ),
        )

        result = json.loads(
            json.dumps(
                metrics.to_dict(),
                allow_nan=False,
            )
        )

        self.assertEqual(
            result["inference_metrics"][
                "generation_tokens_per_second"
            ],
            40.0,
        )

    def test_request_metrics_are_immutable(self):

        metrics = RequestMetrics()

        with self.assertRaises(
            FrozenInstanceError
        ):

            metrics.status = "success"


if __name__ == "__main__":
    unittest.main()
