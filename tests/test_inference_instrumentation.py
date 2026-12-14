
import json
import tempfile
import unittest

from io import BytesIO

from pathlib import Path

from unittest.mock import Mock, patch

from core.conversation import ConversationManager

from core.llm import chat, chat_with_metrics

from core.performance import (
    InferenceMetrics,
    InferenceResult,
)

from interfaces.commands import CommandRouter

from memory.repository import ConversationRepository


class TestInstrumentedInference(unittest.TestCase):

    def configure_response(
        self,
        mock_urlopen,
        response,
    ):

        mock_urlopen.return_value.__enter__.return_value = (
            BytesIO(
                json.dumps(response).encode("utf-8")
            )
        )

    @patch("core.llm.urlopen")
    def test_native_metrics_captured(
        self,
        mock_urlopen,
    ):

        self.configure_response(
            mock_urlopen,
            {
                "message": {
                    "content": "Synthetic answer"
                },

                "total_duration": 2_000_000_000,

                "load_duration": 100_000_000,

                "prompt_eval_count": 500,

                "prompt_eval_duration": 500_000_000,

                "eval_count": 40,

                "eval_duration": 1_000_000_000,
            },
        )

        result = chat_with_metrics([
            {
                "role": "user",
                "content": "Hello",
            }
        ])

        self.assertIsInstance(
            result,
            InferenceResult,
        )

        self.assertEqual(
            result.content,
            "Synthetic answer",
        )

        self.assertEqual(
            result.metrics.generated_tokens,
            40,
        )

        self.assertEqual(
            result.metrics.generation_tokens_per_second,
            40.0,
        )

        self.assertGreaterEqual(
            result.metrics.wall_seconds,
            0.0,
        )

        mock_urlopen.assert_called_once()

    @patch("core.llm.urlopen")
    def test_legacy_chat_returns_string(
        self,
        mock_urlopen,
    ):

        self.configure_response(
            mock_urlopen,
            {
                "message": {
                    "content": "Legacy answer"
                }
            },
        )

        answer = chat([
            {
                "role": "user",
                "content": "Hello",
            }
        ])

        self.assertEqual(
            answer,
            "Legacy answer",
        )

        mock_urlopen.assert_called_once()

    @patch("core.llm.urlopen")
    def test_missing_metrics_are_unavailable(
        self,
        mock_urlopen,
    ):

        self.configure_response(
            mock_urlopen,
            {
                "message": {
                    "content": "Answer"
                }
            },
        )

        result = chat_with_metrics([])

        self.assertIsNone(
            result.metrics.total_seconds
        )

        self.assertIsNone(
            result.metrics.generated_tokens
        )

    @patch("core.llm.urlopen")
    def test_invalid_response_rejected(
        self,
        mock_urlopen,
    ):

        self.configure_response(
            mock_urlopen,
            [],
        )

        with self.assertRaises(RuntimeError):

            chat_with_metrics([])

    @patch("core.llm.urlopen")
    def test_invalid_message_rejected(
        self,
        mock_urlopen,
    ):

        self.configure_response(
            mock_urlopen,
            {"message": None},
        )

        with self.assertRaises(RuntimeError):

            chat_with_metrics([])

    @patch("core.llm.urlopen")
    def test_invalid_content_rejected(
        self,
        mock_urlopen,
    ):

        self.configure_response(
            mock_urlopen,
            {
                "message": {
                    "content": 42
                }
            },
        )

        with self.assertRaises(RuntimeError):

            chat_with_metrics([])


class TestConversationInstrumentation(
    unittest.TestCase
):

    def setUp(self):

        directory = tempfile.TemporaryDirectory()

        self.addCleanup(directory.cleanup)

        self.repository = ConversationRepository(
            Path(directory.name) / "test.db"
        )

        self.native = InferenceMetrics(
            wall_seconds=1.0,

            total_seconds=0.9,

            generation_seconds=0.5,

            generated_tokens=20,
        )

        self.inference = Mock(
            return_value=InferenceResult(
                content="Synthetic answer",

                metrics=self.native,
            )
        )

        self.retriever = Mock(
            spec=["retrieve"]
        )

        self.retriever.retrieve.return_value = []

        self.manager = ConversationManager(
            self.repository,

            inference=self.inference,

            memory_retriever=self.retriever,
        )

    def start_conversation(self):

        self.manager.new_conversation(
            "Instrumentation test"
        )

    def test_initial_state(self):

        self.assertEqual(
            self.manager.last_performance.status,
            "not_started",
        )

    def test_complete_request_measurements(self):

        self.start_conversation()

        answer = self.manager.send_message(
            "Hello"
        )

        self.assertEqual(
            answer,
            "Synthetic answer",
        )

        metrics = self.manager.last_performance

        self.assertEqual(
            metrics.status,
            "success",
        )

        for value in (
            metrics.total_seconds,
            metrics.retrieval_seconds,
            metrics.history_seconds,
            metrics.context_seconds,
            metrics.inference_seconds,
            metrics.persistence_seconds,
        ):

            self.assertIsNotNone(value)

            self.assertGreaterEqual(
                value,
                0.0,
            )

        self.assertIs(
            metrics.inference_metrics,
            self.native,
        )

        self.inference.assert_called_once()

    def test_legacy_inference_supported(self):

        self.start_conversation()

        self.inference.return_value = (
            "Legacy response"
        )

        answer = self.manager.send_message(
            "Hello"
        )

        self.assertEqual(
            answer,
            "Legacy response",
        )

        metrics = self.manager.last_performance

        self.assertEqual(
            metrics.status,
            "success",
        )

        self.assertIsNone(
            metrics.inference_metrics
        )

        self.assertIsNotNone(
            metrics.inference_seconds
        )

    def test_no_retriever(self):

        self.manager.memory_retriever = None

        self.start_conversation()

        self.manager.send_message("Hello")

        self.assertIsNone(
            self.manager.last_performance.retrieval_seconds
        )

    def test_validation_failure(self):

        with self.assertRaises(RuntimeError):

            self.manager.send_message("Hello")

        metrics = self.manager.last_performance

        self.assertEqual(
            metrics.status,
            "failed",
        )

        self.assertEqual(
            metrics.error_code,
            "validation_failed",
        )

        self.assertIsNone(
            metrics.inference_seconds
        )

    def test_empty_message_failure(self):

        self.start_conversation()

        with self.assertRaises(ValueError):

            self.manager.send_message("   ")

        self.assertEqual(
            self.manager.last_performance.error_code,
            "validation_failed",
        )

        self.inference.assert_not_called()

    def test_retrieval_failure(self):

        self.start_conversation()

        self.retriever.retrieve.side_effect = (
            RuntimeError("Private retrieval failure")
        )

        with self.assertRaises(RuntimeError):

            self.manager.send_message("Hello")

        metrics = self.manager.last_performance

        self.assertEqual(
            metrics.error_code,
            "retrieval_failed",
        )

        self.assertIsNotNone(
            metrics.retrieval_seconds
        )

        self.assertIsNone(
            metrics.inference_seconds
        )

        self.inference.assert_not_called()

    def test_history_failure(self):

        self.start_conversation()

        with patch.object(
            self.manager,
            "get_history",

            side_effect=RuntimeError(
                "History failure"
            ),
        ):

            with self.assertRaises(RuntimeError):

                self.manager.send_message("Hello")

        self.assertEqual(
            self.manager.last_performance.error_code,
            "history_failed",
        )

    def test_context_failure(self):

        self.start_conversation()

        with patch.object(
            self.manager.context_builder,
            "build",

            side_effect=RuntimeError(
                "Context failure"
            ),
        ):

            with self.assertRaises(RuntimeError):

                self.manager.send_message("Hello")

        metrics = self.manager.last_performance

        self.assertEqual(
            metrics.error_code,
            "context_failed",
        )

        self.assertIsNotNone(
            metrics.context_seconds
        )

        self.assertIsNone(
            metrics.inference_seconds
        )

    def test_inference_failure(self):

        self.start_conversation()

        self.inference.side_effect = RuntimeError(
            "PRIVATE_INFERENCE_FAILURE"
        )

        with self.assertRaises(RuntimeError):

            self.manager.send_message("Hello")

        metrics = self.manager.last_performance

        self.assertEqual(
            metrics.status,
            "failed",
        )

        self.assertEqual(
            metrics.error_code,
            "inference_failed",
        )

        self.assertIsNotNone(
            metrics.inference_seconds
        )

        self.assertIsNone(
            metrics.persistence_seconds
        )

        self.assertEqual(
            self.manager.get_history(),
            [],
        )

        self.assertNotIn(
            "PRIVATE_INFERENCE_FAILURE",

            json.dumps(metrics.to_dict()),
        )

    def test_invalid_inference_result(self):

        self.start_conversation()

        self.inference.return_value = 42

        with self.assertRaises(TypeError):

            self.manager.send_message("Hello")

        self.assertEqual(
            self.manager.last_performance.error_code,
            "inference_failed",
        )

        self.assertEqual(
            self.manager.get_history(),
            [],
        )

    def test_persistence_failure(self):

        self.start_conversation()

        with patch.object(
            self.repository,
            "add_exchange",

            side_effect=RuntimeError(
                "Persistence failure"
            ),
        ):

            with self.assertRaises(RuntimeError):

                self.manager.send_message("Hello")

        metrics = self.manager.last_performance

        self.assertEqual(
            metrics.error_code,
            "persistence_failed",
        )

        self.assertIsNotNone(
            metrics.persistence_seconds
        )

        self.assertIs(
            metrics.inference_metrics,
            self.native,
        )

    def test_previous_snapshot_preserved(self):

        self.start_conversation()

        self.manager.send_message("First")

        previous = self.manager.last_performance

        self.manager.send_message("Second")

        self.assertIsNot(
            previous,
            self.manager.last_performance,
        )

        self.assertEqual(
            previous.status,
            "success",
        )

    def test_failure_replaces_previous_success(self):

        self.start_conversation()

        self.manager.send_message("First")

        self.inference.side_effect = RuntimeError(
            "Failure"
        )

        with self.assertRaises(RuntimeError):

            self.manager.send_message("Second")

        metrics = self.manager.last_performance

        self.assertEqual(
            metrics.status,
            "failed",
        )

        self.assertIsNone(
            metrics.inference_metrics
        )

    def test_success_replaces_previous_failure(self):

        self.start_conversation()

        self.inference.side_effect = RuntimeError(
            "Failure"
        )

        with self.assertRaises(RuntimeError):

            self.manager.send_message("First")

        self.inference.side_effect = None

        self.manager.send_message("Second")

        metrics = self.manager.last_performance

        self.assertEqual(
            metrics.status,
            "success",
        )

        self.assertIsNone(
            metrics.error_code
        )

    def test_metrics_not_saved_as_messages(self):

        self.start_conversation()

        self.manager.send_message("Hello")

        history = self.manager.get_history()

        self.assertEqual(len(history), 2)

        self.assertEqual(
            history[0]["content"],
            "Hello",
        )

        self.assertEqual(
            history[1]["content"],
            "Synthetic answer",
        )

    def test_performance_command(self):

        self.start_conversation()

        self.manager.send_message("Hello")

        router = CommandRouter(self.manager)

        output = router.execute(
            "/performance"
        ).output

        self.assertIn(
            "Status: success",
            output,
        )

        self.assertIn(
            "Generated tokens: 20",
            output,
        )

        self.assertIn(
            "Generation throughput: 40.00 tokens/s",
            output,
        )

        self.inference.assert_called_once()

    def test_performance_command_initial_state(self):

        router = CommandRouter(self.manager)

        output = router.execute(
            "/performance"
        ).output

        self.assertIn(
            "Status: not_started",
            output,
        )

        self.assertIn(
            "Unavailable",
            output,
        )

        self.inference.assert_not_called()

    def test_performance_command_arguments(self):

        router = CommandRouter(self.manager)

        self.assertEqual(
            router.execute(
                "/performance extra"
            ).output,

            "Usage: /performance",
        )

    def test_performance_command_help(self):

        router = CommandRouter(self.manager)

        self.assertIn(
            "/performance",

            router.execute("/help").output,
        )

    def test_performance_command_excludes_content(self):

        self.start_conversation()

        self.manager.send_message(
            "PRIVATE_SYNTHETIC_QUERY"
        )

        router = CommandRouter(self.manager)

        output = router.execute(
            "/performance"
        ).output

        self.assertNotIn(
            "PRIVATE_SYNTHETIC_QUERY",
            output,
        )

        self.assertNotIn(
            "Synthetic answer",
            output,
        )


if __name__ == "__main__":
    unittest.main()
