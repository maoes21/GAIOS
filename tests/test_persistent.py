
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from memory.persistent import MemoryRepository


class TestMemoryRepository(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        self.db_path = (
            Path(directory.name) / "memories.db"
        )

        self.repository = MemoryRepository(
            self.db_path
        )

    def test_create_memory(self):
        memory_id = self.repository.create_memory(
            key="hardware.gpu",
            content="NVIDIA GeForce RTX 2070",
            category="hardware",
        )

        memory = self.repository.get_memory(
            "hardware.gpu"
        )

        self.assertEqual(memory["id"], memory_id)
        self.assertEqual(
            memory["content"],
            "NVIDIA GeForce RTX 2070",
        )
        self.assertEqual(memory["category"], "hardware")
        self.assertEqual(
            memory["source_type"],
            "user_explicit",
        )

    def test_memory_persists_between_instances(self):
        self.repository.create_memory(
            key="gaios.architecture",
            content="Local-first",
            category="decision",
        )

        second = MemoryRepository(self.db_path)

        memory = second.get_memory(
            "gaios.architecture"
        )

        self.assertEqual(
            memory["content"],
            "Local-first",
        )

    def test_duplicate_key_is_rejected(self):
        self.repository.create_memory(
            "hardware.gpu",
            "RTX 2070",
        )

        with self.assertRaises(sqlite3.IntegrityError):
            self.repository.create_memory(
                "hardware.gpu",
                "RTX 5090",
            )

        memory = self.repository.get_memory(
            "hardware.gpu"
        )

        self.assertEqual(memory["content"], "RTX 2070")

    def test_key_normalization(self):
        self.repository.create_memory(
            " Hardware.GPU ",
            "RTX 2070",
        )

        memory = self.repository.get_memory(
            "HARDWARE.GPU"
        )

        self.assertEqual(
            memory["key"],
            "hardware.gpu",
        )

    def test_list_by_category(self):
        self.repository.create_memory(
            "hardware.gpu",
            "RTX 2070",
            "hardware",
        )

        self.repository.create_memory(
            "gaios.architecture",
            "Local-first",
            "decision",
        )

        memories = self.repository.list_memories(
            category="hardware"
        )

        self.assertEqual(len(memories), 1)
        self.assertEqual(
            memories[0]["key"],
            "hardware.gpu",
        )

    def test_invalid_category(self):
        with self.assertRaises(ValueError):
            self.repository.create_memory(
                "example",
                "Example content",
                "invalid",
            )

    def test_empty_key(self):
        with self.assertRaises(ValueError):
            self.repository.create_memory(
                "",
                "Example content",
            )

    def test_empty_content(self):
        with self.assertRaises(ValueError):
            self.repository.create_memory(
                "example",
                "   ",
            )

    def test_missing_memory(self):
        self.assertIsNone(
            self.repository.get_memory("nonexistent")
        )

    def test_source_reference(self):
        self.repository.create_memory(
            key="gaios.objective",
            content="Local-first AI ecosystem",
            category="goal",
            source_reference="conversation:example:message:1",
        )

        memory = self.repository.get_memory(
            "gaios.objective"
        )

        self.assertEqual(
            memory["source_reference"],
            "conversation:example:message:1",
        )

    def test_schema_version(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            version = conn.execute(
                "PRAGMA user_version"
            ).fetchone()[0]

        self.assertEqual(version, 1)

    def test_rejects_unrelated_database(self):
        other_path = self.db_path.parent / "other.db"

        with closing(sqlite3.connect(other_path)) as conn:
            with conn:
                conn.execute("""
                    CREATE TABLE messages (
                        id INTEGER PRIMARY KEY
                    )
                """)

        with self.assertRaises(RuntimeError):
            MemoryRepository(other_path)

    def test_update_preserves_identity(self):
        memory_id = self.repository.create_memory(
            "hardware.ram",
            "16 GB",
            "hardware",
        )

        original = self.repository.get_memory(
            "hardware.ram"
        )

        updated = self.repository.update_memory(
            "hardware.ram",
            "64 GB",
        )

        memory = self.repository.get_memory(
            "hardware.ram"
        )

        self.assertTrue(updated)
        self.assertEqual(memory["id"], memory_id)
        self.assertEqual(memory["content"], "64 GB")
        self.assertEqual(memory["category"], "hardware")

        self.assertEqual(
            memory["created_at"],
            original["created_at"],
        )

    def test_update_missing_memory(self):
        updated = self.repository.update_memory(
            "nonexistent",
            "New content",
        )

        self.assertFalse(updated)

    def test_delete_memory(self):
        self.repository.create_memory(
            "example",
            "Example content",
        )

        deleted = self.repository.delete_memory(
            "example"
        )

        self.assertTrue(deleted)

        second = MemoryRepository(self.db_path)

        self.assertIsNone(
            second.get_memory("example")
        )

    def test_delete_missing_memory(self):
        self.assertFalse(
            self.repository.delete_memory("nonexistent")
        )

    def test_search_memories(self):
        self.repository.create_memory(
            "hardware.gpu",
            "NVIDIA RTX 2070",
            "hardware",
        )

        self.repository.create_memory(
            "development.os",
            "Windows",
            "preference",
        )

        results = self.repository.search_memories(
            "nvidia"
        )

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0]["key"],
            "hardware.gpu",
        )


if __name__ == "__main__":
    unittest.main()
