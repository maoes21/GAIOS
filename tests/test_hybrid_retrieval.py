
import sqlite3
import tempfile
import unittest

from pathlib import Path
from unittest.mock import Mock

from core.embeddings import EmbeddingError
from core.hybrid_retrieval import (
    HybridRetriever,
    HybridRetrievalPolicy,
)
from core.memory import MemoryManager
from core.retrieval import MemoryRetriever
from memory.persistent import MemoryRepository


class TestHybridRetriever(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        self.manager = MemoryManager(
            MemoryRepository(
                Path(directory.name) / "memories.db"
            )
        )

        self.manager.remember(
            "hardware.gpu",
            "NVIDIA RTX 2070",
            "hardware",
        )

        self.manager.remember(
            "hardware.cpu",
            "Intel Core i7",
            "hardware",
        )

        self.lexical = MemoryRetriever(
            self.manager
        )

        self.semantic = Mock()
        self.semantic.manager = self.manager
        self.semantic.retrieve.return_value = []

        self.retriever = HybridRetriever(
            self.lexical,
            self.semantic,
        )

    def semantic_result(
        self,
        key,
        score=0.8,
    ):
        return {
            **self.manager.recall(key),
            "semantic_score": score,
        }

    def test_lexical_only(self):
        results = self.retriever.retrieve("GPU")

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0]["retrieval_methods"],
            ["lexical"],
        )

    def test_semantic_only(self):
        self.semantic.retrieve.return_value = [
            self.semantic_result("hardware.gpu")
        ]

        results = self.retriever.retrieve(
            "Graphics accelerator"
        )

        self.assertEqual(
            results[0]["retrieval_methods"],
            ["semantic"],
        )

    def test_combined_result(self):
        self.semantic.retrieve.return_value = [
            self.semantic_result("hardware.gpu")
        ]

        results = self.retriever.retrieve("GPU")

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0]["retrieval_methods"],
            ["lexical", "semantic"],
        )

    def test_rrf_score(self):
        self.semantic.retrieve.return_value = [
            self.semantic_result("hardware.gpu")
        ]

        result = self.retriever.retrieve("GPU")[0]

        self.assertAlmostEqual(
            result["hybrid_score"],
            2 / 11,
        )

    def test_combined_evidence_ranks_higher(self):
        self.semantic.retrieve.return_value = [
            self.semantic_result("hardware.gpu")
        ]

        results = self.retriever.retrieve(
            "hardware"
        )

        self.assertEqual(
            results[0]["key"],
            "hardware.gpu",
        )

    def test_duplicate_results_removed(self):
        result = self.semantic_result(
            "hardware.gpu"
        )

        self.semantic.retrieve.return_value = [
            result,
            result,
        ]

        results = self.retriever.retrieve("GPU")

        self.assertEqual(len(results), 1)

        self.assertAlmostEqual(
            results[0]["hybrid_score"],
            2 / 11,
        )

    def test_embedding_failure_fallback(self):
        self.semantic.retrieve.side_effect = (
            EmbeddingError("Unavailable")
        )

        results = self.retriever.retrieve("GPU")

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0]["retrieval_methods"],
            ["lexical"],
        )

        self.assertEqual(
            self.retriever.last_semantic_error,
            "Unavailable",
        )

    def test_database_failure_fallback(self):
        self.semantic.retrieve.side_effect = (
            sqlite3.DatabaseError(
                "Corrupted vector index"
            )
        )

        results = self.retriever.retrieve("GPU")

        self.assertEqual(len(results), 1)

        self.assertIsNotNone(
            self.retriever.last_semantic_error
        )

    def test_error_reset_after_recovery(self):
        self.semantic.retrieve.side_effect = (
            EmbeddingError("Unavailable")
        )

        self.retriever.retrieve("GPU")

        self.semantic.retrieve.side_effect = None

        self.retriever.retrieve("GPU")

        self.assertIsNone(
            self.retriever.last_semantic_error
        )

    def test_no_relevant_results(self):
        self.assertEqual(
            self.retriever.retrieve("Bread"),
            [],
        )

    def test_empty_query(self):
        self.assertEqual(
            self.retriever.retrieve(""),
            [],
        )

        self.semantic.retrieve.assert_not_called()

    def test_deleted_candidate_rejected(self):
        result = self.semantic_result(
            "hardware.gpu"
        )

        self.manager.forget("hardware.gpu")

        self.semantic.retrieve.return_value = [
            result
        ]

        self.assertEqual(
            self.retriever.retrieve("GPU"),
            [],
        )

    def test_stale_semantic_candidate_rejected(self):
        result = self.semantic_result(
            "hardware.gpu"
        )

        self.manager.correct(
            "hardware.gpu",
            "Updated GPU",
        )

        self.semantic.retrieve.return_value = [
            result
        ]

        results = self.retriever.retrieve("GPU")

        self.assertEqual(
            results[0]["content"],
            "Updated GPU",
        )

        self.assertEqual(
            results[0]["retrieval_methods"],
            ["lexical"],
        )

    def test_final_result_limit(self):
        retriever = HybridRetriever(
            self.lexical,
            self.semantic,
            HybridRetrievalPolicy(
                max_memories=1
            ),
        )

        self.assertEqual(
            len(retriever.retrieve("hardware")),
            1,
        )

    def test_retrieval_weights(self):
        self.semantic.retrieve.return_value = [
            self.semantic_result("hardware.gpu")
        ]

        retriever = HybridRetriever(
            self.lexical,
            self.semantic,
            HybridRetrievalPolicy(
                lexical_weight=2.0,
                semantic_weight=1.0,
            ),
        )

        result = retriever.retrieve("GPU")[0]

        self.assertAlmostEqual(
            result["hybrid_score"],
            3 / 11,
        )

    def test_equal_scores_are_deterministic(self):
        self.semantic.retrieve.return_value = [
            self.semantic_result("hardware.gpu")
        ]

        results = self.retriever.retrieve("CPU")

        self.assertEqual(
            [memory["key"] for memory in results],
            ["hardware.cpu", "hardware.gpu"],
        )

    def test_invalid_policy(self):
        with self.assertRaises(ValueError):
            HybridRetrievalPolicy(max_memories=0)

        with self.assertRaises(ValueError):
            HybridRetrievalPolicy(rank_constant=0)

        with self.assertRaises(ValueError):
            HybridRetrievalPolicy(
                lexical_weight=0
            )

        with self.assertRaises(ValueError):
            HybridRetrievalPolicy(
                semantic_weight=float("nan")
            )

    def test_different_managers_rejected(self):
        self.semantic.manager = Mock()

        with self.assertRaises(ValueError):
            HybridRetriever(
                self.lexical,
                self.semantic,
            )

    def test_retrieval_provenance(self):
        self.semantic.retrieve.return_value = [
            self.semantic_result("hardware.gpu")
        ]

        result = self.retriever.retrieve("GPU")[0]

        self.assertEqual(
            result["lexical_score"],
            5,
        )

        self.assertEqual(
            result["semantic_score"],
            0.8,
        )

        self.assertEqual(
            result["lexical_rank"],
            1,
        )

        self.assertEqual(
            result["semantic_rank"],
            1,
        )

        self.assertEqual(
            result["source_type"],
            "user_explicit",
        )


if __name__ == "__main__":
    unittest.main()
