
import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import Mock, patch

from core.embeddings import EmbeddingError
from core.memory import MemoryManager

from core.retrieval import (
    MemoryRetriever,
    RetrievalPolicy,
)

from core.hybrid_retrieval import (
    HybridRetriever,
)

from core.retrieval_service import (
    RetrievalService,
    RetrievalDiagnostics,
)

from memory.persistent import MemoryRepository


class TestRetrievalService(unittest.TestCase):

    def setUp(self):

        directory = tempfile.TemporaryDirectory()

        self.addCleanup(directory.cleanup)

        repository = MemoryRepository(
            Path(directory.name) / "memories.db"
        )

        self.manager = MemoryManager(
            repository
        )

        self.manager.remember(
            "hardware.gpu",
            "Synthetic graphics processor",
            "hardware",
        )

        self.lexical = MemoryRetriever(
            self.manager,
            RetrievalPolicy(
                max_memories=10,
                min_score=1,
            ),
        )

        self.semantic = Mock()

        self.semantic.manager = self.manager

        self.semantic.retrieve.return_value = []

        self.hybrid = HybridRetriever(
            self.lexical,
            self.semantic,
        )

    def lexical_service(self):

        return RetrievalService(
            self.lexical,
            "lexical",
        )

    def hybrid_service(self):

        return RetrievalService(
            self.hybrid,
            "hybrid",
        )

    def test_initial_diagnostics(self):

        service = self.lexical_service()

        self.assertEqual(
            service.last_diagnostics.status,
            "not_started",
        )

        self.assertEqual(
            service.last_diagnostics.result_count,
            0,
        )

    def test_manager_is_shared(self):

        service = self.hybrid_service()

        self.assertIs(
            service.manager,
            self.manager,
        )

    def test_invalid_mode(self):

        with self.assertRaises(ValueError):

            RetrievalService(
                self.lexical,
                "invalid",
            )

    def test_lexical_mode_type_mismatch(self):

        with self.assertRaises(TypeError):

            RetrievalService(
                self.hybrid,
                "lexical",
            )

    def test_hybrid_mode_type_mismatch(self):

        with self.assertRaises(TypeError):

            RetrievalService(
                self.lexical,
                "hybrid",
            )

    def test_lexical_results_preserved(self):

        service = self.lexical_service()

        expected = self.lexical.retrieve(
            "GPU"
        )

        self.assertEqual(
            service.retrieve("GPU"),
            expected,
        )

    def test_lexical_success_diagnostics(self):

        service = self.lexical_service()

        service.retrieve("GPU")

        diagnostics = service.last_diagnostics

        self.assertEqual(
            diagnostics.status,
            "success",
        )

        self.assertEqual(
            diagnostics.result_count,
            1,
        )

        self.assertEqual(
            diagnostics.retrieval_methods,
            ("lexical",),
        )

        self.assertFalse(
            diagnostics.fallback_used
        )

    def test_empty_query_skipped(self):

        service = self.hybrid_service()

        self.assertEqual(
            service.retrieve(""),
            [],
        )

        self.assertEqual(
            service.last_diagnostics.status,
            "skipped",
        )

        self.semantic.retrieve.assert_not_called()

    def test_stop_words_skipped(self):

        service = self.hybrid_service()

        self.assertEqual(
            service.retrieve("what is my"),
            [],
        )

        self.assertEqual(
            service.last_diagnostics.status,
            "skipped",
        )

        self.semantic.retrieve.assert_not_called()

    def test_no_matches_is_success(self):

        service = self.lexical_service()

        self.assertEqual(
            service.retrieve("orchids"),
            [],
        )

        diagnostics = service.last_diagnostics

        self.assertEqual(
            diagnostics.status,
            "success",
        )

        self.assertEqual(
            diagnostics.retrieval_methods,
            (),
        )

    def test_hybrid_methods(self):

        memory = self.manager.recall(
            "hardware.gpu"
        )

        self.semantic.retrieve.return_value = [{
            **memory,
            "semantic_score": 0.8,
        }]

        service = self.hybrid_service()

        results = service.retrieve("GPU")

        self.assertEqual(
            results[0]["key"],
            "hardware.gpu",
        )

        self.assertEqual(
            service.last_diagnostics.retrieval_methods,
            ("lexical", "semantic"),
        )

    def test_semantic_only_methods(self):

        memory = self.manager.recall(
            "hardware.gpu"
        )

        self.semantic.retrieve.return_value = [{
            **memory,
            "semantic_score": 0.8,
        }]

        service = self.hybrid_service()

        service.retrieve("accelerator")

        self.assertEqual(
            service.last_diagnostics.retrieval_methods,
            ("semantic",),
        )

    def test_lexical_only_hybrid_success(self):

        service = self.hybrid_service()

        service.retrieve("GPU")

        diagnostics = service.last_diagnostics

        self.assertEqual(
            diagnostics.status,
            "success",
        )

        self.assertEqual(
            diagnostics.retrieval_methods,
            ("lexical",),
        )

        self.assertFalse(
            diagnostics.fallback_used
        )

    def test_semantic_failure_degraded(self):

        self.semantic.retrieve.side_effect = (
            EmbeddingError(
                "Synthetic embedding failure"
            )
        )

        service = self.hybrid_service()

        results = service.retrieve("GPU")

        self.assertEqual(
            results[0]["key"],
            "hardware.gpu",
        )

        diagnostics = service.last_diagnostics

        self.assertEqual(
            diagnostics.status,
            "degraded",
        )

        self.assertTrue(
            diagnostics.fallback_used
        )

        self.assertEqual(
            diagnostics.error_code,
            "semantic_retrieval_failed",
        )

    def test_fallback_without_matches(self):

        self.semantic.retrieve.side_effect = (
            EmbeddingError("Unavailable")
        )

        service = self.hybrid_service()

        self.assertEqual(
            service.retrieve("orchids"),
            [],
        )

        self.assertEqual(
            service.last_diagnostics.status,
            "degraded",
        )

        self.assertTrue(
            service.last_diagnostics.fallback_used
        )

    def test_empty_exception_still_detected(self):

        self.semantic.retrieve.side_effect = (
            EmbeddingError("")
        )

        service = self.hybrid_service()

        service.retrieve("GPU")

        self.assertTrue(
            service.last_diagnostics.fallback_used
        )

    def test_diagnostics_reset_after_recovery(self):

        service = self.hybrid_service()

        self.semantic.retrieve.side_effect = (
            EmbeddingError("Unavailable")
        )

        service.retrieve("GPU")

        self.semantic.retrieve.side_effect = None

        service.retrieve("GPU")

        diagnostics = service.last_diagnostics

        self.assertEqual(
            diagnostics.status,
            "success",
        )

        self.assertFalse(
            diagnostics.fallback_used
        )

        self.assertIsNone(
            diagnostics.error_code
        )

    def test_diagnostics_reset_after_skip(self):

        service = self.hybrid_service()

        self.semantic.retrieve.side_effect = (
            EmbeddingError("Unavailable")
        )

        service.retrieve("GPU")

        service.retrieve("")

        diagnostics = service.last_diagnostics

        self.assertEqual(
            diagnostics.status,
            "skipped",
        )

        self.assertFalse(
            diagnostics.fallback_used
        )

    def test_raw_exception_not_in_diagnostics(self):

        secret = "PRIVATE_SYNTHETIC_EXCEPTION"

        self.semantic.retrieve.side_effect = (
            EmbeddingError(secret)
        )

        service = self.hybrid_service()

        service.retrieve("GPU")

        serialized = json.dumps(
            service.last_diagnostics.to_dict()
        )

        self.assertNotIn(
            secret,
            serialized,
        )

    def test_memory_content_not_in_diagnostics(self):

        service = self.lexical_service()

        service.retrieve("GPU")

        serialized = json.dumps(
            service.last_diagnostics.to_dict()
        )

        self.assertNotIn(
            "Synthetic graphics processor",
            serialized,
        )

        self.assertNotIn(
            "hardware.gpu",
            serialized,
        )

    def test_query_not_in_diagnostics(self):

        service = self.lexical_service()

        query = "PRIVATE_SYNTHETIC_QUERY"

        service.retrieve(query)

        serialized = json.dumps(
            service.last_diagnostics.to_dict()
        )

        self.assertNotIn(
            query,
            serialized,
        )

    def test_unexpected_failure_propagates(self):

        service = self.lexical_service()

        with patch.object(
            self.lexical,
            "retrieve",
            side_effect=RuntimeError(
                "PRIVATE_SYNTHETIC_FAILURE"
            ),
        ):

            with self.assertRaises(RuntimeError):

                service.retrieve("GPU")

        diagnostics = service.last_diagnostics

        self.assertEqual(
            diagnostics.status,
            "failed",
        )

        self.assertEqual(
            diagnostics.error_code,
            "retrieval_failed",
        )

        self.assertNotIn(
            "PRIVATE_SYNTHETIC_FAILURE",
            json.dumps(diagnostics.to_dict()),
        )

    def test_invalid_query_type(self):

        service = self.lexical_service()

        with self.assertRaises(TypeError):

            service.retrieve(None)

        self.assertEqual(
            service.last_diagnostics.status,
            "failed",
        )

    def test_elapsed_time_nonnegative(self):

        service = self.lexical_service()

        service.retrieve("GPU")

        self.assertGreaterEqual(
            service.last_diagnostics.elapsed_seconds,
            0,
        )

    def test_diagnostics_snapshot_immutable(self):

        service = self.lexical_service()

        service.retrieve("GPU")

        previous = service.last_diagnostics

        service.retrieve("orchids")

        self.assertEqual(
            previous.result_count,
            1,
        )

        self.assertEqual(
            service.last_diagnostics.result_count,
            0,
        )

    def test_diagnostics_json_serializable(self):

        diagnostics = RetrievalDiagnostics(
            configured_mode="hybrid",
            retrieval_methods=(
                "lexical",
                "semantic",
            ),
        )

        result = json.loads(
            json.dumps(
                diagnostics.to_dict()
            )
        )

        self.assertEqual(
            result["retrieval_methods"],
            ["lexical", "semantic"],
        )


if __name__ == "__main__":
    unittest.main()
