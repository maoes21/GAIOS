
import tempfile
import unittest
from pathlib import Path

from core.memory import MemoryManager
from core.retrieval import (
    MemoryRetriever,
    RetrievalPolicy,
)
from memory.persistent import MemoryRepository


class TestMemoryRetriever(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        self.manager = MemoryManager(
            MemoryRepository(
                Path(directory.name) / "memories.db"
            )
        )

        self.retriever = MemoryRetriever(
            self.manager
        )

        self.manager.remember(
            "hardware.gpu",
            "NVIDIA GeForce RTX 2070",
            "hardware",
        )

        self.manager.remember(
            "hardware.ram",
            "16 GB DDR4",
            "hardware",
        )

        self.manager.remember(
            "development.os",
            "Native Windows",
            "preference",
        )

    def test_retrieve_relevant_memory(self):
        results = self.retriever.retrieve(
            "What GPU do I have?"
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0]["key"],
            "hardware.gpu",
        )

        self.assertEqual(
            results[0]["relevance_score"],
            5,
        )

    def test_content_matching(self):
        results = self.retriever.retrieve(
            "NVIDIA"
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0]["key"],
            "hardware.gpu",
        )

    def test_category_matching(self):
        results = self.retriever.retrieve(
            "hardware"
        )

        self.assertEqual(len(results), 2)

        self.assertTrue(all(
            memory["category"] == "hardware"
            for memory in results
        ))

    def test_irrelevant_query(self):
        results = self.retriever.retrieve(
            "How do I bake bread?"
        )

        self.assertEqual(results, [])

    def test_case_insensitive_retrieval(self):
        results = self.retriever.retrieve(
            "GPU"
        )

        self.assertEqual(
            results[0]["key"],
            "hardware.gpu",
        )

    def test_stop_words_are_ignored(self):
        results = self.retriever.retrieve(
            "What do I have?"
        )

        self.assertEqual(results, [])

    def test_empty_query(self):
        self.assertEqual(
            self.retriever.retrieve(""),
            [],
        )

    def test_retrieval_limit(self):
        retriever = MemoryRetriever(
            self.manager,
            RetrievalPolicy(max_memories=1),
        )

        results = retriever.retrieve(
            "hardware"
        )

        self.assertEqual(len(results), 1)

    def test_relevance_ranking(self):
        results = self.retriever.retrieve(
            "hardware GPU"
        )

        self.assertEqual(
            results[0]["key"],
            "hardware.gpu",
        )

        self.assertGreater(
            results[0]["relevance_score"],
            results[1]["relevance_score"],
        )

    def test_minimum_score(self):
        retriever = MemoryRetriever(
            self.manager,
            RetrievalPolicy(min_score=6),
        )

        results = retriever.retrieve("GPU")

        self.assertEqual(results, [])

    def test_invalid_retrieval_policy(self):
        with self.assertRaises(ValueError):
            RetrievalPolicy(max_memories=0)

        with self.assertRaises(ValueError):
            RetrievalPolicy(min_score=0)

    def test_correction_is_reflected(self):
        self.manager.correct(
            "hardware.gpu",
            "Updated GPU configuration",
        )

        results = self.retriever.retrieve("GPU")

        self.assertEqual(
            results[0]["content"],
            "Updated GPU configuration",
        )

    def test_deleted_memory_is_not_retrieved(self):
        self.manager.forget("hardware.gpu")

        results = self.retriever.retrieve("GPU")

        self.assertEqual(results, [])

    def test_retrieval_does_not_modify_storage(self):
        before = self.manager.list_memories()

        self.retriever.retrieve("hardware")

        after = self.manager.list_memories()

        self.assertEqual(before, after)

    def test_equal_scores_are_deterministic(self):
        results = self.retriever.retrieve(
            "hardware"
        )

        self.assertEqual(
            [memory["key"] for memory in results],
            ["hardware.gpu", "hardware.ram"],
        )


if __name__ == "__main__":
    unittest.main()
