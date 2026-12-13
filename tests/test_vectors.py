
import sqlite3
import tempfile
import unittest

from contextlib import closing
from pathlib import Path

from memory.vectors import (
    VectorRecord,
    VectorRepository,
    encode_vector,
    decode_vector,
)


class TestVectorRepository(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        self.path = (
            Path(directory.name) / "vectors.db"
        )

        self.repository = VectorRepository(
            self.path
        )

    @staticmethod
    def record(
        memory_id="memory-1",
        vector=None,
        identity="model@digest",
    ):
        return VectorRecord(
            memory_id=memory_id,
            fingerprint="fingerprint",
            model_identity=identity,
            vector=(
                [0.1, 0.2, 0.3]
                if vector is None
                else vector
            ),
        )

    def test_binary_round_trip(self):
        vector = [0.1, -0.2, 0.3]

        encoded = encode_vector(vector)

        self.assertEqual(len(encoded), 12)

        decoded = decode_vector(encoded, 3)

        for original, restored in zip(
            vector, decoded
        ):
            self.assertAlmostEqual(
                original, restored, places=6
            )

    def test_empty_vector(self):
        with self.assertRaises(ValueError):
            encode_vector([])

    def test_zero_vector(self):
        with self.assertRaises(ValueError):
            encode_vector([0.0, 0.0])

    def test_nonfinite_vector(self):
        with self.assertRaises(ValueError):
            encode_vector([float("nan"), 1.0])

    def test_invalid_binary_length(self):
        with self.assertRaises(ValueError):
            decode_vector(b"invalid", 3)

    def test_vector_persistence(self):
        self.repository.replace_all([
            self.record()
        ])

        second = VectorRepository(self.path)

        records = second.list_vectors()

        self.assertEqual(len(records), 1)
        self.assertEqual(
            records[0].memory_id,
            "memory-1",
        )
        self.assertEqual(
            records[0].dimensions,
            3,
        )

    def test_replace_removes_old_vectors(self):
        self.repository.replace_all([
            self.record("old")
        ])

        self.repository.replace_all([
            self.record("new")
        ])

        records = self.repository.list_vectors()

        self.assertEqual(
            [record.memory_id for record in records],
            ["new"],
        )

    def test_clear_index(self):
        self.repository.replace_all([
            self.record()
        ])

        self.repository.replace_all([])

        self.assertEqual(
            self.repository.list_vectors(),
            [],
        )

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            self.repository.replace_all([
                self.record(),
                self.record(),
            ])

    def test_mixed_models_rejected(self):
        with self.assertRaises(ValueError):
            self.repository.replace_all([
                self.record("a", identity="model-a"),
                self.record("b", identity="model-b"),
            ])

    def test_mixed_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            self.repository.replace_all([
                self.record("a", vector=[1.0]),
                self.record("b", vector=[1.0, 2.0]),
            ])

    def test_invalid_replacement_preserves_index(self):
        self.repository.replace_all([
            self.record("original")
        ])

        before = self.repository.list_vectors()

        with self.assertRaises(ValueError):
            self.repository.replace_all([
                self.record(
                    "invalid",
                    vector=[0.0],
                )
            ])

        self.assertEqual(
            self.repository.list_vectors(),
            before,
        )

    def test_unrelated_database_rejected(self):
        path = self.path.parent / "other.db"

        with closing(sqlite3.connect(path)) as conn:
            with conn:
                conn.execute(
                    "CREATE TABLE memories (id TEXT)"
                )

                conn.execute(
                    "PRAGMA user_version = 1"
                )

        with self.assertRaises(RuntimeError):
            VectorRepository(path)


if __name__ == "__main__":
    unittest.main()
