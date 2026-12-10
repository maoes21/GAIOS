
import tempfile
import unittest
from pathlib import Path

from core.memory import MemoryManager
from interfaces.memory_commands import MemoryCommandRouter
from memory.persistent import MemoryRepository


class TestMemoryCommandRouter(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        self.db_path = (
            Path(directory.name) / "memories.db"
        )

        self.manager = MemoryManager(
            MemoryRepository(self.db_path)
        )

        self.router = MemoryCommandRouter(
            self.manager
        )

    def test_remember(self):
        result = self.router.execute(
            "/remember hardware hardware.gpu RTX 2070"
        )

        self.assertIn(
            "Memory created: hardware.gpu",
            result.output,
        )

        memory = self.manager.recall("hardware.gpu")

        self.assertEqual(memory["content"], "RTX 2070")
        self.assertEqual(memory["category"], "hardware")

    def test_remember_requires_arguments(self):
        result = self.router.execute(
            "/remember hardware"
        )

        self.assertIn("Usage:", result.output)
        self.assertEqual(
            self.manager.list_memories(),
            [],
        )

    def test_duplicate_memory(self):
        self.router.execute(
            "/remember hardware hardware.ram 16 GB"
        )

        result = self.router.execute(
            "/remember hardware hardware.ram 64 GB"
        )

        self.assertIn(
            "Memory already exists",
            result.output,
        )

        self.assertEqual(
            self.manager.recall("hardware.ram")["content"],
            "16 GB",
        )

    def test_recall(self):
        self.manager.remember(
            "development.os",
            "Native Windows",
            "preference",
        )

        result = self.router.execute(
            "/recall development.os"
        )

        self.assertIn("Native Windows", result.output)
        self.assertIn("user_explicit", result.output)

    def test_recall_missing_memory(self):
        result = self.router.execute(
            "/recall nonexistent"
        )

        self.assertEqual(
            result.output,
            "Memory not found.",
        )

    def test_list_memories(self):
        self.manager.remember(
            "hardware.gpu",
            "RTX 2070",
            "hardware",
        )

        self.manager.remember(
            "development.os",
            "Windows",
            "preference",
        )

        result = self.router.execute("/memories")

        self.assertIn("hardware.gpu", result.output)
        self.assertIn("development.os", result.output)

    def test_list_by_category(self):
        self.manager.remember(
            "hardware.gpu",
            "RTX 2070",
            "hardware",
        )

        self.manager.remember(
            "development.os",
            "Windows",
            "preference",
        )

        result = self.router.execute(
            "/memories hardware"
        )

        self.assertIn("hardware.gpu", result.output)

        self.assertNotIn(
            "development.os",
            result.output,
        )

    def test_invalid_category(self):
        result = self.router.execute(
            "/memories invalid"
        )

        self.assertIn(
            "Invalid memory category",
            result.output,
        )

    def test_search_memory(self):
        self.manager.remember(
            "hardware.gpu",
            "NVIDIA RTX 2070",
            "hardware",
        )

        result = self.router.execute(
            "/search-memory nvidia"
        )

        self.assertIn("hardware.gpu", result.output)

    def test_correct_memory(self):
        memory_id = self.manager.remember(
            "hardware.ram",
            "16 GB",
            "hardware",
        )

        result = self.router.execute(
            "/correct hardware.ram 64 GB"
        )

        memory = self.manager.recall("hardware.ram")

        self.assertIn("Memory corrected", result.output)
        self.assertEqual(memory["id"], memory_id)
        self.assertEqual(memory["content"], "64 GB")

    def test_correct_missing_memory(self):
        result = self.router.execute(
            "/correct nonexistent New content"
        )

        self.assertIn("Memory not found", result.output)

    def test_forget_requires_confirmation(self):
        self.manager.remember(
            "example",
            "Example content",
        )

        result = self.router.execute(
            "/forget example"
        )

        self.assertIn(
            "Deletion requires confirmation",
            result.output,
        )

        self.assertIsNotNone(
            self.manager.recall("example")
        )

    def test_confirmed_forget(self):
        self.manager.remember(
            "example",
            "Example content",
        )

        result = self.router.execute(
            "/forget example --confirm"
        )

        self.assertIn("Memory deleted", result.output)

        self.assertIsNone(
            self.manager.recall("example")
        )

    def test_memory_persists_between_routers(self):
        self.router.execute(
            "/remember general example Persistent content"
        )

        second_manager = MemoryManager(
            MemoryRepository(self.db_path)
        )

        second_router = MemoryCommandRouter(
            second_manager
        )

        result = second_router.execute(
            "/recall example"
        )

        self.assertIn(
            "Persistent content",
            result.output,
        )


if __name__ == "__main__":
    unittest.main()
