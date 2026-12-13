
import unittest

from unittest.mock import Mock, patch

from benchmarks.candidate_cache import (
    CandidateCacheBuilder,
)


class TestCandidateCache(unittest.TestCase):

    def setUp(self):

        self.memory = {
            "id": "memory-1",
            "key": "hardware.gpu",
            "category": "hardware",
            "content": "Test GPU",
        }

        self.manager = Mock()

        self.manager.list_memories.return_value = [
            self.memory
        ]

        self.synchronizer = Mock()

        self.synchronizer.memory_manager = (
            self.manager
        )

        self.synchronizer.identity_provider = Mock(
            return_value="model@digest"
        )

        self.queries = [{
            "id": "q01",
            "query": "GPU",
            "group": "exact",
            "split": "calibration",
            "expected": ["hardware.gpu"],
        }]

        self.builder = CandidateCacheBuilder(
            self.synchronizer
        )

    def test_combined_scores(self):

        with patch(
            "benchmarks.candidate_cache.MemoryRetriever"
        ) as lexical, patch(
            "benchmarks.candidate_cache.SemanticRetriever"
        ) as semantic:

            lexical.return_value.retrieve.return_value = [
                {
                    **self.memory,
                    "relevance_score": 5,
                }
            ]

            semantic.return_value.retrieve.return_value = [
                {
                    **self.memory,
                    "semantic_score": 0.61,
                }
            ]

            cached = self.builder.build(
                self.queries
            )

        self.assertEqual(len(cached), 1)

        candidate = cached[0].candidates[0]

        self.assertEqual(
            candidate.lexical_score,
            5,
        )

        self.assertEqual(
            candidate.semantic_score,
            0.61,
        )

    def test_semantic_only_candidate(self):

        with patch(
            "benchmarks.candidate_cache.MemoryRetriever"
        ) as lexical, patch(
            "benchmarks.candidate_cache.SemanticRetriever"
        ) as semantic:

            lexical.return_value.retrieve.return_value = []

            semantic.return_value.retrieve.return_value = [
                {
                    **self.memory,
                    "semantic_score": 0.55,
                }
            ]

            cached = self.builder.build(
                self.queries
            )

        self.assertEqual(
            cached[0].candidates[0].lexical_score,
            0,
        )

    def test_lexical_only_candidate(self):

        with patch(
            "benchmarks.candidate_cache.MemoryRetriever"
        ) as lexical, patch(
            "benchmarks.candidate_cache.SemanticRetriever"
        ) as semantic:

            lexical.return_value.retrieve.return_value = [
                {
                    **self.memory,
                    "relevance_score": 5,
                }
            ]

            semantic.return_value.retrieve.return_value = []

            cached = self.builder.build(
                self.queries
            )

        self.assertIsNone(
            cached[0].candidates[0].semantic_score
        )

    def test_one_retrieval_per_query(self):

        queries = [
            self.queries[0],
            {
                **self.queries[0],
                "id": "q02",
                "query": "Graphics accelerator",
            },
        ]

        with patch(
            "benchmarks.candidate_cache.MemoryRetriever"
        ) as lexical, patch(
            "benchmarks.candidate_cache.SemanticRetriever"
        ) as semantic:

            lexical.return_value.retrieve.return_value = []

            semantic.return_value.retrieve.return_value = []

            self.builder.build(queries)

            self.assertEqual(
                lexical.return_value.retrieve.call_count,
                2,
            )

            self.assertEqual(
                semantic.return_value.retrieve.call_count,
                2,
            )

            policy = semantic.call_args.args[1]

            self.assertEqual(
                policy.min_similarity,
                0.0,
            )

    def test_empty_queries_rejected(self):

        with self.assertRaises(ValueError):
            self.builder.build([])

    def test_empty_memories_rejected(self):

        self.manager.list_memories.return_value = []

        with self.assertRaises(ValueError):
            self.builder.build(self.queries)

    def test_duplicate_query_ids_rejected(self):

        with self.assertRaises(ValueError):
            self.builder.build(
                self.queries * 2
            )

    def test_model_change_rejected(self):

        self.synchronizer.identity_provider.side_effect = [
            "model@original",
            "model@changed",
        ]

        with patch(
            "benchmarks.candidate_cache.MemoryRetriever"
        ) as lexical, patch(
            "benchmarks.candidate_cache.SemanticRetriever"
        ) as semantic:

            lexical.return_value.retrieve.return_value = []

            semantic.return_value.retrieve.return_value = []

            with self.assertRaises(RuntimeError):
                self.builder.build(self.queries)

    def test_memory_change_rejected(self):

        self.manager.list_memories.side_effect = [
            [self.memory],
            [{
                **self.memory,
                "content": "Changed GPU",
            }],
        ]

        with patch(
            "benchmarks.candidate_cache.MemoryRetriever"
        ) as lexical, patch(
            "benchmarks.candidate_cache.SemanticRetriever"
        ) as semantic:

            lexical.return_value.retrieve.return_value = []

            semantic.return_value.retrieve.return_value = []

            with self.assertRaises(RuntimeError):
                self.builder.build(self.queries)

    def test_semantic_failure_propagates(self):

        with patch(
            "benchmarks.candidate_cache.MemoryRetriever"
        ) as lexical, patch(
            "benchmarks.candidate_cache.SemanticRetriever"
        ) as semantic:

            lexical.return_value.retrieve.return_value = []

            semantic.return_value.retrieve.side_effect = (
                RuntimeError("Embedding unavailable")
            )

            with self.assertRaises(RuntimeError):
                self.builder.build(self.queries)


if __name__ == "__main__":
    unittest.main()
