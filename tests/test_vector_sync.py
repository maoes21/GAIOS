
import io
import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import Mock, patch

from config.settings import Settings, load_settings
from core.embeddings import EmbeddingError
from core.memory import MemoryManager
from core.model_identity import (
    get_embedding_model_identity,
)
from core.vector_sync import (
    VectorSynchronizer,
    memory_fingerprint,
)
from memory.persistent import MemoryRepository
from memory.vectors import VectorRepository


class TestVectorSynchronizer(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        self.root = Path(directory.name)

        self.manager = MemoryManager(
            MemoryRepository(
                self.root / "memories.db"
            )
        )

        self.repository = VectorRepository(
            self.root / "vectors.db"
        )

        self.client = Mock()

        self.client.embed_documents.side_effect = (
            lambda texts: [
                [0.1, 0.2, 0.3]
                for _ in texts
            ]
        )

        self.identity = Mock(
            return_value="model@digest-a"
        )

        self.sync = VectorSynchronizer(
            self.manager,
            self.repository,
            self.client,
            self.identity,
        )

        self.manager.remember(
            "hardware.gpu",
            "RTX 2070",
            "hardware",
        )

    def test_initial_synchronization(self):
        result = self.sync.synchronize()

        self.assertEqual(result.total, 1)
        self.assertEqual(result.generated, 1)
        self.assertEqual(result.reused, 0)
        self.assertEqual(result.dimensions, 3)

    def test_unchanged_memory_reused(self):
        self.sync.synchronize()

        self.client.reset_mock()

        result = self.sync.synchronize()

        self.assertEqual(result.generated, 0)
        self.assertEqual(result.reused, 1)

        self.client.embed_documents.assert_not_called()

    def test_new_memory_generates_one_vector(self):
        self.sync.synchronize()

        self.manager.remember(
            "hardware.ram",
            "16 GB",
            "hardware",
        )

        result = self.sync.synchronize()

        self.assertEqual(result.generated, 1)
        self.assertEqual(result.reused, 1)
        self.assertEqual(result.total, 2)

    def test_correction_regenerates_vector(self):
        self.sync.synchronize()

        before = self.repository.list_vectors()[0]

        self.manager.correct(
            "hardware.gpu",
            "Updated GPU",
        )

        result = self.sync.synchronize()

        after = self.repository.list_vectors()[0]

        self.assertEqual(result.generated, 1)

        self.assertNotEqual(
            before.fingerprint,
            after.fingerprint,
        )

        self.assertEqual(
            before.memory_id,
            after.memory_id,
        )

    def test_deleted_memory_removed(self):
        self.sync.synchronize()

        self.manager.forget("hardware.gpu")

        result = self.sync.synchronize()

        self.assertEqual(result.removed, 1)
        self.assertEqual(result.total, 0)

        self.assertEqual(
            self.repository.list_vectors(),
            [],
        )

    def test_model_change_rebuilds_index(self):
        self.sync.synchronize()

        self.identity.return_value = "model@digest-b"

        result = self.sync.synchronize()

        self.assertEqual(result.generated, 1)
        self.assertEqual(result.reused, 0)

        self.assertEqual(
            self.repository.list_vectors()[0]
            .model_identity,
            "model@digest-b",
        )

    def test_embedding_failure_preserves_index(self):
        self.sync.synchronize()

        before = self.repository.list_vectors()

        self.manager.correct(
            "hardware.gpu",
            "Corrected GPU",
        )

        self.client.embed_documents.side_effect = (
            EmbeddingError("Unavailable")
        )

        with self.assertRaises(EmbeddingError):
            self.sync.synchronize()

        self.assertEqual(
            self.repository.list_vectors(),
            before,
        )

        self.assertEqual(
            self.manager.recall("hardware.gpu")
            ["content"],
            "Corrected GPU",
        )

    def test_restart_reuses_vectors(self):
        self.sync.synchronize()

        self.client.reset_mock()

        second = VectorSynchronizer(
            self.manager,
            VectorRepository(
                self.root / "vectors.db"
            ),
            self.client,
            self.identity,
        )

        result = second.synchronize()

        self.assertEqual(result.reused, 1)

        self.client.embed_documents.assert_not_called()

    def test_source_reference_not_embedded(self):
        memory = self.manager.recall(
            "hardware.gpu"
        )

        before = memory_fingerprint(memory)

        memory["source_reference"] = "new-source"

        self.assertEqual(
            memory_fingerprint(memory),
            before,
        )

    def test_model_change_during_sync_rejected(self):
        self.identity.side_effect = [
            "model@digest-a",
            "model@digest-b",
        ]

        with self.assertRaises(EmbeddingError):
            self.sync.synchronize()

        self.assertEqual(
            self.repository.list_vectors(),
            [],
        )

    def test_memory_change_during_sync_rejected(self):
        def embed(texts):
            self.manager.correct(
                "hardware.gpu",
                "Changed during inference",
            )

            return [
                [0.1, 0.2, 0.3]
                for _ in texts
            ]

        self.client.embed_documents.side_effect = embed

        with self.assertRaises(RuntimeError):
            self.sync.synchronize()

        self.assertEqual(
            self.repository.list_vectors(),
            [],
        )

    def test_batch_size(self):
        self.manager.remember(
            "hardware.ram", "16 GB", "hardware"
        )

        self.manager.remember(
            "hardware.cpu", "i7-9700K", "hardware"
        )

        sync = VectorSynchronizer(
            self.manager,
            self.repository,
            self.client,
            self.identity,
            batch_size=2,
        )

        result = sync.synchronize()

        self.assertEqual(result.generated, 3)

        self.assertEqual(
            self.client.embed_documents.call_count,
            2,
        )

    def test_invalid_batch_size(self):
        with self.assertRaises(ValueError):
            VectorSynchronizer(
                self.manager,
                self.repository,
                self.client,
                self.identity,
                batch_size=0,
            )

    def test_inconsistent_dimensions_rejected(self):
        self.sync.synchronize()

        before = self.repository.list_vectors()

        self.manager.remember(
            "hardware.ram",
            "16 GB",
            "hardware",
        )

        self.client.embed_documents.side_effect = (
            lambda texts: [[1.0, 2.0]]
        )

        with self.assertRaises(EmbeddingError):
            self.sync.synchronize()

        self.assertEqual(
            self.repository.list_vectors(),
            before,
        )


class TestModelIdentity(unittest.TestCase):

    @patch("core.model_identity.urlopen")
    def test_model_digest(self, mock_urlopen):
        digest = "a" * 64

        mock_urlopen.return_value = io.BytesIO(
            json.dumps({
                "models": [{
                    "name": "nomic-embed-text:latest",
                    "digest": digest,
                }]
            }).encode("utf-8")
        )

        identity = get_embedding_model_identity(
            Settings()
        )

        self.assertEqual(
            identity,
            f"nomic-embed-text:latest@{digest}",
        )

        self.assertEqual(
            mock_urlopen.call_args.args[0],
            "http://127.0.0.1:11434/api/tags",
        )

    @patch("core.model_identity.urlopen")
    def test_missing_model(self, mock_urlopen):
        mock_urlopen.return_value = io.BytesIO(
            b'{"models": []}'
        )

        with self.assertRaises(EmbeddingError):
            get_embedding_model_identity(
                Settings()
            )

    @patch("core.model_identity.urlopen")
    def test_invalid_digest(self, mock_urlopen):
        mock_urlopen.return_value = io.BytesIO(
            json.dumps({
                "models": [{
                    "name": "nomic-embed-text:latest",
                    "digest": "invalid",
                }]
            }).encode("utf-8")
        )

        with self.assertRaises(EmbeddingError):
            get_embedding_model_identity(
                Settings()
            )


class TestVectorSettings(unittest.TestCase):

    @patch.dict("os.environ", {
        "GAIOS_VECTOR_DATABASE_PATH": "test-vectors.db"
    })
    def test_vector_database_path_override(self):
        self.assertEqual(
            load_settings().vector_database_path,
            Path("test-vectors.db"),
        )


if __name__ == "__main__":
    unittest.main()
