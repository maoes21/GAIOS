
import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import Mock

from core.embeddings import EmbeddingError
from core.memory import MemoryManager
from core.semantic_retrieval import (
    SemanticRetriever,
    SemanticRetrievalPolicy,
)
from core.vector_sync import VectorSynchronizer
from memory.persistent import MemoryRepository
from memory.vectors import VectorRepository


class TestSemanticRetriever(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        root = Path(directory.name)

        self.manager = MemoryManager(
            MemoryRepository(
                root / "memories.db"
            )
        )

        self.repository = VectorRepository(
            root / "vectors.db"
        )

        self.manager.remember(
            "hardware.gpu",
            "NVIDIA RTX 2070",
            "hardware",
        )

        self.manager.remember(
            "development.os",
            "Native Windows",
            "preference",
        )

        self.client = Mock()

        self.client.embed_documents.side_effect = (
            self.embed_documents
        )

        self.client.embed_query.return_value = [
            1.0, 0.0
        ]

        self.identity = Mock(
            return_value="model@digest"
        )

        self.sync = VectorSynchronizer(
            self.manager,
            self.repository,
            self.client,
            self.identity,
        )

        self.retriever = SemanticRetriever(
            self.sync
        )

    @staticmethod
    def embed_documents(texts):
        vectors = []

        for text in texts:
            memory = json.loads(text)

            if memory["key"] == "hardware.gpu":
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])

        return vectors

    def test_semantic_match(self):
        results = self.retriever.retrieve(
            "Graphics accelerator"
        )

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0]["key"],
            "hardware.gpu",
        )

        self.assertAlmostEqual(
            results[0]["semantic_score"],
            1.0,
        )

    def test_irrelevant_results_excluded(self):
        self.client.embed_query.return_value = [
            -1.0, -1.0
        ]

        self.assertEqual(
            self.retriever.retrieve("Bread"),
            [],
        )

    def test_empty_query(self):
        self.assertEqual(
            self.retriever.retrieve(""),
            [],
        )

        self.client.embed_query.assert_not_called()

    def test_stop_word_only_query(self):
        self.assertEqual(
            self.retriever.retrieve(
                "What do I have?"
            ),
            [],
        )

        self.client.embed_query.assert_not_called()

    def test_empty_memory_database(self):
        self.manager.forget("hardware.gpu")
        self.manager.forget("development.os")

        self.assertEqual(
            self.retriever.retrieve("GPU"),
            [],
        )

        self.client.embed_query.assert_not_called()

    def test_automatic_synchronization(self):
        self.assertEqual(
            self.repository.list_vectors(),
            [],
        )

        self.retriever.retrieve("GPU")

        self.assertEqual(
            len(self.repository.list_vectors()),
            2,
        )

    def test_unchanged_vectors_reused(self):
        self.retriever.retrieve("GPU")

        self.client.reset_mock()

        self.retriever.retrieve("GPU")

        self.client.embed_documents.assert_not_called()

    def test_correction_reflected(self):
        self.retriever.retrieve("GPU")

        self.manager.correct(
            "hardware.gpu",
            "Updated graphics configuration",
        )

        results = self.retriever.retrieve("GPU")

        self.assertEqual(
            results[0]["content"],
            "Updated graphics configuration",
        )

    def test_deleted_memory_excluded(self):
        self.retriever.retrieve("GPU")

        self.manager.forget("hardware.gpu")

        self.assertEqual(
            self.retriever.retrieve("GPU"),
            [],
        )

    def test_stale_vector_rejected(self):
        self.sync.synchronize()

        self.manager.correct(
            "hardware.gpu",
            "Corrected GPU",
        )

        # Simulate an outdated index.
        self.sync.synchronize = Mock()

        self.assertEqual(
            self.retriever.retrieve("GPU"),
            [],
        )

    def test_model_mismatch_rejected(self):
        self.sync.synchronize()

        self.sync.synchronize = Mock()

        self.identity.return_value = (
            "model@new-digest"
        )

        with self.assertRaises(EmbeddingError):
            self.retriever.retrieve("GPU")

    def test_dimension_mismatch_rejected(self):
        self.client.embed_query.return_value = [
            1.0, 0.0, 0.0
        ]

        with self.assertRaises(EmbeddingError):
            self.retriever.retrieve("GPU")

    def test_result_limit(self):
        self.client.embed_query.return_value = [
            1.0, 1.0
        ]

        retriever = SemanticRetriever(
            self.sync,
            SemanticRetrievalPolicy(
                max_memories=1,
                min_similarity=0.5,
            ),
        )

        self.assertEqual(
            len(retriever.retrieve("Computer")),
            1,
        )

    def test_equal_scores_are_deterministic(self):
        self.client.embed_query.return_value = [
            1.0, 1.0
        ]

        results = self.retriever.retrieve(
            "Computer"
        )

        self.assertEqual(
            [memory["key"] for memory in results],
            ["development.os", "hardware.gpu"],
        )

    def test_embedding_failure_propagates(self):
        self.client.embed_query.side_effect = (
            EmbeddingError("Unavailable")
        )

        with self.assertRaises(EmbeddingError):
            self.retriever.retrieve("GPU")

    def test_invalid_policy(self):
        with self.assertRaises(ValueError):
            SemanticRetrievalPolicy(
                max_memories=0
            )

        with self.assertRaises(ValueError):
            SemanticRetrievalPolicy(
                min_similarity=1.1
            )

        with self.assertRaises(ValueError):
            SemanticRetrievalPolicy(
                min_similarity=float("nan")
            )

    def test_model_changes_during_query(self):
        self.sync.synchronize()

        self.sync.synchronize = Mock()

        self.identity.side_effect = [
            "model@digest",
            "model@changed",
        ]

        with self.assertRaises(EmbeddingError):
            self.retriever.retrieve("GPU")


if __name__ == "__main__":
    unittest.main()
