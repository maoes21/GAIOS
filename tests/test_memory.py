
import tempfile
import unittest
from pathlib import Path

from core.memory import MemoryManager
from memory.persistent import MemoryRepository


class TestMemoryManager(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        self.db_path = (
            Path(directory.name) / "memories.db"
        )

        self.repository = MemoryRepository(
            self.db_path
        )

        self.manager = MemoryManager(
            self.repository
        )

    def test_remember_and_recall(self):
        memory_id = self.manager.remember(
            "development.os",
            "Native Windows",
            "preference",
        )

        memory = self.manager.recall(
            "development.os"
        )

        self.assertEqual(memory["id"], memory_id)

        self.assertEqual(
            memory["content"],
            "Native Windows",
        )

    def test_duplicate_memory_requires_correction(self):
        self.manager.remember(
            "hardware.ram",
            "16 GB",
        )

        with self.assertRaises(ValueError):
            self.manager.remember(
                "hardware.ram",
                "64 GB",
            )

        self.assertEqual(
            self.manager.recall("hardware.ram")["content"],
            "16 GB",
        )

    def test_correct_memory(self):
        memory_id = self.manager.remember(
            "hardware.ram",
            "16 GB",
        )

        self.manager.correct(
            "hardware.ram",
            "64 GB",
        )

        memory = self.manager.recall(
            "hardware.ram"
        )

        self.assertEqual(memory["id"], memory_id)
        self.assertEqual(memory["content"], "64 GB")

    def test_correct_missing_memory(self):
        with self.assertRaises(KeyError):
            self.manager.correct(
                "nonexistent",
                "New content",
            )

    def test_correct_replaces_source_reference(self):
        self.manager.remember(
            "hardware.ram",
            "16 GB",
            source_reference="message:1",
        )

        self.manager.correct(
            "hardware.ram",
            "64 GB",
            source_reference="message:2",
        )

        memory = self.manager.recall(
            "hardware.ram"
        )

        self.assertEqual(
            memory["source_reference"],
            "message:2",
        )

    def test_correct_clears_old_source_reference(self):
        self.manager.remember(
            "hardware.ram",
            "16 GB",
            source_reference="message:1",
        )

        self.manager.correct(
            "hardware.ram",
            "64 GB",
        )

        memory = self.manager.recall(
            "hardware.ram"
        )

        self.assertIsNone(
            memory["source_reference"]
        )

    def test_forget_memory(self):
        self.manager.remember(
            "example",
            "Example content",
        )

        self.manager.forget("example")

        self.assertIsNone(
            self.manager.recall("example")
        )

    def test_forget_missing_memory(self):
        with self.assertRaises(KeyError):
            self.manager.forget("nonexistent")

    def test_list_memories(self):
        self.manager.remember(
            "hardware.gpu",
            "RTX 2070",
            "hardware",
        )

        self.manager.remember(
            "gaios.architecture",
            "Local-first",
            "decision",
        )

        memories = self.manager.list_memories(
            category="decision"
        )

        self.assertEqual(len(memories), 1)

        self.assertEqual(
            memories[0]["key"],
            "gaios.architecture",
        )

    def test_search_is_case_insensitive(self):
        self.manager.remember(
            "hardware.gpu",
            "NVIDIA RTX 2070",
            "hardware",
        )

        results = self.manager.search("NVIDIA")

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0]["key"],
            "hardware.gpu",
        )

    def test_empty_search_is_rejected(self):
        with self.assertRaises(ValueError):
            self.manager.search("   ")

    def test_empty_correction_is_rejected(self):
        self.manager.remember(
            "example",
            "Original content",
        )

        with self.assertRaises(ValueError):
            self.manager.correct(
                "example",
                "   ",
            )

        self.assertEqual(
            self.manager.recall("example")["content"],
            "Original content",
        )

    def test_memory_persists_between_managers(self):
        self.manager.remember(
            "gaios.objective",
            "Local-first AI ecosystem",
            "goal",
        )

        second = MemoryManager(
            MemoryRepository(self.db_path)
        )

        memory = second.recall(
            "gaios.objective"
        )

        self.assertEqual(
            memory["content"],
            "Local-first AI ecosystem",
        )


if __name__ == "__main__":
    unittest.main()
