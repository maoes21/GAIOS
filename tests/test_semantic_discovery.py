
import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import Mock

from core.embeddings import EmbeddingError
from core.memory import MemoryManager
from core.semantic_retrieval import (
    SemanticDiscoveryPolicy,
    SemanticRetrievalPolicy,
    SemanticRetriever,
)
from core.vector_sync import VectorSynchronizer
from memory.persistent import MemoryRepository
from memory.vectors import VectorRepository


class TestSemanticDiscoveryPolicy(unittest.TestCase):

    def test_default_candidate_limit(self):

        policy = SemanticDiscoveryPolicy()

        self.assertEqual(
            policy.max_candidates,
            20,
        )

    def test_custom_candidate_limit(self):

        policy = SemanticDiscoveryPolicy(
            max_candidates=5
        )

        self.assertEqual(
            policy.max_candidates,
            5,
        )

    def test_nonpositive_candidate_limits(self):

        for value in (0, -1, -20):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    SemanticDiscoveryPolicy(
                        max_candidates=value
                    )

    def test_invalid_candidate_limit_types(self):

        for value in (
            True,
            False,
            1.5,
            "10",
            None,
        ):

            with self.subTest(value=value):

                with self.assertRaises(TypeError):

                    SemanticDiscoveryPolicy(
                        max_candidates=value
                    )


class TestSemanticDiscovery(unittest.TestCase):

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
            "hardware.ram",
            "16 GB DDR4 RAM",
            "hardware",
        )

        self.manager.remember(
            "development.os",
            "Native Windows",
            "preference",
        )

        self.manager.remember(
            "preference.food",
            "Rye bread",
            "preference",
        )

        self.document_vectors = {
            "hardware.gpu": [1.0, 0.0],
            "hardware.ram": [3.0, 4.0],
            "development.os": [0.0, 1.0],
            "preference.food": [-1.0, 0.0],
        }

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

    def embed_documents(self, texts):

        return [
            self.document_vectors[
                json.loads(text)["key"]
            ]
            for text in texts
        ]

    @staticmethod
    def keys(candidates):

        return [
            candidate["key"]
            for candidate in candidates
        ]

    def test_discovery_includes_below_threshold(self):

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        self.assertEqual(
            self.keys(candidates),
            [
                "hardware.gpu",
                "hardware.ram",
                "development.os",
                "preference.food",
            ],
        )

        self.assertAlmostEqual(
            candidates[1]["semantic_score"],
            0.6,
        )

    def test_discovery_includes_zero_similarity(self):

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        self.assertEqual(
            candidates[2]["semantic_score"],
            0.0,
        )

    def test_discovery_includes_negative_similarity(self):

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        self.assertEqual(
            candidates[-1]["semantic_score"],
            -1.0,
        )

    def test_discovery_candidate_limit(self):

        candidates = self.retriever.discover(
            "Computer hardware",
            SemanticDiscoveryPolicy(
                max_candidates=2
            ),
        )

        self.assertEqual(
            self.keys(candidates),
            [
                "hardware.gpu",
                "hardware.ram",
            ],
        )

    def test_discovery_preserves_memory_metadata(self):

        original = self.manager.recall(
            "hardware.gpu"
        )

        candidate = self.retriever.discover(
            "Computer hardware"
        )[0]

        self.assertEqual(
            candidate,
            {
                **original,
                "semantic_score": 1.0,
            },
        )

    def test_default_acceptance(self):

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        accepted = (
            self.retriever.accept_candidates(
                candidates
            )
        )

        self.assertEqual(
            self.keys(accepted),
            ["hardware.gpu"],
        )

    def test_relaxed_acceptance(self):

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        accepted = (
            self.retriever.accept_candidates(
                candidates,
                SemanticRetrievalPolicy(
                    min_similarity=0.59
                ),
            )
        )

        self.assertEqual(
            self.keys(accepted),
            [
                "hardware.gpu",
                "hardware.ram",
            ],
        )

    def test_acceptance_threshold_inclusive(self):

        candidates = [
            {
                "key": "hardware.ram",
                "semantic_score": 0.63,
            }
        ]

        accepted = (
            self.retriever.accept_candidates(
                candidates
            )
        )

        self.assertEqual(
            len(accepted),
            1,
        )

    def test_acceptance_result_limit(self):

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        accepted = (
            self.retriever.accept_candidates(
                candidates,
                SemanticRetrievalPolicy(
                    max_memories=1,
                    min_similarity=0.0,
                ),
            )
        )

        self.assertEqual(
            self.keys(accepted),
            ["hardware.gpu"],
        )

    def test_acceptance_excludes_negative_scores(self):

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        accepted = (
            self.retriever.accept_candidates(
                candidates,
                SemanticRetrievalPolicy(
                    min_similarity=0.0
                ),
            )
        )

        self.assertNotIn(
            "preference.food",
            self.keys(accepted),
        )

    def test_acceptance_does_not_repeat_embeddings(self):

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        self.client.reset_mock()
        self.identity.reset_mock()

        for threshold in (
            0.0,
            0.5,
            0.59,
            0.63,
            0.9,
        ):

            self.retriever.accept_candidates(
                candidates,
                SemanticRetrievalPolicy(
                    min_similarity=threshold
                ),
            )

        self.client.embed_query.assert_not_called()

        self.client.embed_documents.assert_not_called()

        self.identity.assert_not_called()

    def test_acceptance_does_not_access_storage(self):

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        self.sync.synchronize = Mock(
            side_effect=AssertionError(
                "Unexpected synchronization"
            )
        )

        self.manager.list_memories = Mock(
            side_effect=AssertionError(
                "Unexpected memory access"
            )
        )

        self.repository.list_vectors = Mock(
            side_effect=AssertionError(
                "Unexpected vector access"
            )
        )

        self.retriever.accept_candidates(
            candidates
        )

        self.sync.synchronize.assert_not_called()

        self.manager.list_memories.assert_not_called()

        self.repository.list_vectors.assert_not_called()

    def test_acceptance_does_not_mutate_candidates(self):

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        original = [
            dict(candidate)
            for candidate in candidates
        ]

        accepted = (
            self.retriever.accept_candidates(
                candidates
            )
        )

        accepted[0]["content"] = "Modified"

        self.assertEqual(
            candidates,
            original,
        )

    def test_acceptance_sorts_unsorted_candidates(self):

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        candidates.reverse()

        accepted = (
            self.retriever.accept_candidates(
                candidates,
                SemanticRetrievalPolicy(
                    min_similarity=0.0
                ),
            )
        )

        self.assertEqual(
            self.keys(accepted),
            [
                "hardware.gpu",
                "hardware.ram",
                "development.os",
            ],
        )

    def test_equal_scores_are_deterministic(self):

        self.document_vectors[
            "hardware.ram"
        ] = [1.0, 0.0]

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        self.assertEqual(
            self.keys(candidates[:2]),
            [
                "hardware.gpu",
                "hardware.ram",
            ],
        )

    def test_empty_query(self):

        self.assertEqual(
            self.retriever.discover(""),
            [],
        )

        self.client.embed_query.assert_not_called()

        self.client.embed_documents.assert_not_called()

    def test_stop_word_only_query(self):

        self.assertEqual(
            self.retriever.discover(
                "What do I have?"
            ),
            [],
        )

        self.client.embed_query.assert_not_called()

    def test_empty_memory_database(self):

        for memory in self.manager.list_memories():

            self.manager.forget(
                memory["key"]
            )

        self.assertEqual(
            self.retriever.discover("Hardware"),
            [],
        )

        self.client.embed_query.assert_not_called()

    def test_empty_candidate_acceptance(self):

        self.assertEqual(
            self.retriever.accept_candidates([]),
            [],
        )

    def test_deleted_memory_excluded(self):

        self.sync.synchronize()

        self.manager.forget(
            "hardware.gpu"
        )

        self.sync.synchronize = Mock()

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        self.assertNotIn(
            "hardware.gpu",
            self.keys(candidates),
        )

    def test_stale_memory_excluded(self):

        self.sync.synchronize()

        self.manager.correct(
            "hardware.gpu",
            "Corrected graphics configuration",
        )

        self.sync.synchronize = Mock()

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        self.assertNotIn(
            "hardware.gpu",
            self.keys(candidates),
        )

    def test_model_identity_mismatch(self):

        self.sync.synchronize()

        self.sync.synchronize = Mock()

        self.identity.return_value = (
            "model@different-digest"
        )

        with self.assertRaises(EmbeddingError):

            self.retriever.discover(
                "Computer hardware"
            )

    def test_model_identity_changes_during_discovery(self):

        self.sync.synchronize()

        self.sync.synchronize = Mock()

        self.identity.side_effect = [
            "model@digest",
            "model@changed",
        ]

        with self.assertRaises(EmbeddingError):

            self.retriever.discover(
                "Computer hardware"
            )

    def test_dimension_mismatch(self):

        self.client.embed_query.return_value = [
            1.0, 0.0, 0.0
        ]

        with self.assertRaises(EmbeddingError):

            self.retriever.discover(
                "Computer hardware"
            )

    def test_embedding_failure_propagates(self):

        self.client.embed_query.side_effect = (
            EmbeddingError("Unavailable")
        )

        with self.assertRaises(EmbeddingError):

            self.retriever.discover(
                "Computer hardware"
            )

    def test_invalid_discovery_policy(self):

        with self.assertRaises(TypeError):

            self.retriever.discover(
                "Computer hardware",
                SemanticRetrievalPolicy(),
            )

    def test_invalid_acceptance_policy(self):

        with self.assertRaises(TypeError):

            self.retriever.accept_candidates(
                [],
                SemanticDiscoveryPolicy(),
            )

    def test_production_result_compatibility(self):

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        expected = (
            self.retriever.accept_candidates(
                candidates
            )
        )

        actual = self.retriever.retrieve(
            "Computer hardware"
        )

        self.assertEqual(
            actual,
            expected,
        )

    def test_production_equivalence_across_policies(self):

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        for limit in (1, 2, 4, 10):

            for threshold in (
                0.0,
                0.5,
                0.59,
                0.63,
                1.0,
            ):

                with self.subTest(
                    limit=limit,
                    threshold=threshold,
                ):

                    policy = SemanticRetrievalPolicy(
                        max_memories=limit,
                        min_similarity=threshold,
                    )

                    retriever = SemanticRetriever(
                        self.sync,
                        policy,
                    )

                    expected = [
                        candidate
                        for candidate in candidates
                        if (
                            candidate["semantic_score"]
                            >= threshold
                        )
                    ][:limit]

                    self.assertEqual(
                        retriever.retrieve(
                            "Computer hardware"
                        ),
                        expected,
                    )

    def test_production_single_query_embedding(self):

        self.retriever.retrieve(
            "Computer hardware"
        )

        self.client.embed_query.assert_called_once_with(
            "Computer hardware"
        )

    def test_discovery_preserves_authoritative_memory(self):

        before = self.manager.list_memories()

        candidates = self.retriever.discover(
            "Computer hardware"
        )

        self.retriever.accept_candidates(
            candidates
        )

        after = self.manager.list_memories()

        self.assertEqual(
            before,
            after,
        )


if __name__ == "__main__":

    unittest.main()
