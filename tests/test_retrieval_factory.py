
import sqlite3
import tempfile
import unittest

from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from config.settings import Settings

from core.embedding_transport import (
    EmbeddingEndpointError,
)

from core.embeddings import EmbeddingError

from core.retrieval_factory import (
    create_retrieval_service,
    LEXICAL_ONLY_POLICY,
    HYBRID_LEXICAL_POLICY,
    PRODUCTION_SEMANTIC_POLICY,
    PRODUCTION_HYBRID_POLICY,
)

from core.retrieval_service import (
    RetrievalService,
)

from memory.database_safety import (
    MEMORY_APPLICATION_ID,
    VECTOR_APPLICATION_ID,
    DatabaseSafetyError,
)

from memory.persistent import MemoryRepository

from memory.repository import (
    ConversationRepository,
)


class TestRetrievalFactory(unittest.TestCase):

    def setUp(self):

        directory = tempfile.TemporaryDirectory()

        self.addCleanup(directory.cleanup)

        self.root = Path(directory.name)

        self.settings = replace(
            Settings(),
            database_path=(
                self.root / "conversations.db"
            ),
            memory_database_path=(
                self.root / "memories.db"
            ),
            vector_database_path=(
                self.root / "vectors.db"
            ),
        )

    def hybrid_settings(self, **overrides):

        return replace(
            self.settings,
            retrieval_mode="hybrid",
            **overrides,
        )

    def application_id(self, path):

        with closing(
            sqlite3.connect(path)
        ) as conn:

            return conn.execute(
                "PRAGMA application_id"
            ).fetchone()[0]

    def test_default_lexical_service(self):

        service = create_retrieval_service(
            self.settings
        )

        self.assertIsInstance(
            service,
            RetrievalService,
        )

        self.assertEqual(
            service.mode,
            "lexical",
        )

    def test_lexical_memory_database_created(self):

        create_retrieval_service(
            self.settings
        )

        self.assertTrue(
            self.settings.memory_database_path.exists()
        )

        self.assertEqual(
            self.application_id(
                self.settings.memory_database_path
            ),
            MEMORY_APPLICATION_ID,
        )

    def test_lexical_no_vector_database(self):

        create_retrieval_service(
            self.settings
        )

        self.assertFalse(
            self.settings.vector_database_path.exists()
        )

    def test_no_conversation_database_created(self):

        create_retrieval_service(
            self.settings
        )

        self.assertFalse(
            self.settings.database_path.exists()
        )

    @patch(
        "core.retrieval_factory.EmbeddingClient"
    )
    def test_lexical_no_embedding_client(
        self,
        mock_client,
    ):

        create_retrieval_service(
            self.settings
        )

        mock_client.assert_not_called()

    @patch(
        "core.retrieval_factory.VectorRepository"
    )
    def test_lexical_no_vector_repository(
        self,
        mock_repository,
    ):

        create_retrieval_service(
            self.settings
        )

        mock_repository.assert_not_called()

    def test_lexical_ignores_unused_endpoint(self):

        settings = replace(
            self.settings,
            embedding_url="invalid",
        )

        service = create_retrieval_service(
            settings
        )

        self.assertEqual(
            service.mode,
            "lexical",
        )

    def test_lexical_result_limit(self):

        service = create_retrieval_service(
            self.settings
        )

        for number in range(8):

            service.manager.remember(
                f"test.gpu{number}",
                "Synthetic GPU memory",
                "hardware",
            )

        results = service.retrieve("GPU")

        self.assertEqual(
            len(results),
            5,
        )

    def test_hybrid_service(self):

        service = create_retrieval_service(
            self.hybrid_settings()
        )

        self.assertEqual(
            service.mode,
            "hybrid",
        )

    def test_hybrid_vector_database_created(self):

        create_retrieval_service(
            self.hybrid_settings()
        )

        self.assertTrue(
            self.settings.vector_database_path.exists()
        )

        self.assertEqual(
            self.application_id(
                self.settings.vector_database_path
            ),
            VECTOR_APPLICATION_ID,
        )

    @patch(
        "core.retrieval_factory.get_embedding_model_identity"
    )
    @patch(
        "core.retrieval_factory.EmbeddingClient"
    )
    def test_hybrid_construction_no_inference(
        self,
        mock_client,
        mock_identity,
    ):

        create_retrieval_service(
            self.hybrid_settings()
        )

        mock_identity.assert_not_called()

        mock_client.return_value.embed.assert_not_called()

        mock_client.return_value.embed_query.assert_not_called()

        mock_client.return_value.embed_documents.assert_not_called()

    def test_path_collision_rejected(self):

        settings = replace(
            self.settings,
            vector_database_path=(
                self.settings.memory_database_path
            ),
        )

        with self.assertRaises(ValueError):

            create_retrieval_service(
                settings
            )

        self.assertEqual(
            list(self.root.iterdir()),
            [],
        )

    def test_external_endpoint_rejected(self):

        settings = self.hybrid_settings(
            embedding_url=(
                "https://example.com/api/embed"
            ),
        )

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            create_retrieval_service(
                settings
            )

        self.assertEqual(
            list(self.root.iterdir()),
            [],
        )

    def test_external_http_rejected(self):

        settings = self.hybrid_settings(
            embedding_url=(
                "http://example.com/api/embed"
            ),
            allow_external_embeddings=True,
        )

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            create_retrieval_service(
                settings
            )

    @patch(
        "core.retrieval_factory.EmbeddingClient"
    )
    def test_authorized_external_https(
        self,
        mock_client,
    ):

        settings = self.hybrid_settings(
            embedding_url=(
                "https://example.com/api/embed"
            ),
            allow_external_embeddings=True,
        )

        service = create_retrieval_service(
            settings
        )

        self.assertEqual(
            service.mode,
            "hybrid",
        )

        passed_settings = (
            mock_client.call_args.args[0]
        )

        self.assertTrue(
            passed_settings.allow_external_embeddings
        )

    @patch(
        "core.retrieval_factory.EmbeddingClient"
    )
    def test_localhost_normalized(
        self,
        mock_client,
    ):

        settings = self.hybrid_settings(
            embedding_url=(
                "http://localhost:11434/api/embed"
            ),
        )

        create_retrieval_service(
            settings
        )

        passed_settings = (
            mock_client.call_args.args[0]
        )

        self.assertEqual(
            passed_settings.embedding_url,
            "http://127.0.0.1:11434/api/embed",
        )

    def test_wrong_embedding_api_path(self):

        settings = self.hybrid_settings(
            embedding_url=(
                "http://127.0.0.1:11434/api/chat"
            ),
        )

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            create_retrieval_service(
                settings
            )

        self.assertEqual(
            list(self.root.iterdir()),
            [],
        )

    def test_incompatible_memory_database(self):

        ConversationRepository(
            self.settings.memory_database_path
        )

        with self.assertRaises(
            DatabaseSafetyError
        ):

            create_retrieval_service(
                self.settings
            )

    def test_incompatible_vector_database(self):

        MemoryRepository(
            self.settings.vector_database_path
        )

        with self.assertRaises(
            DatabaseSafetyError
        ):

            create_retrieval_service(
                self.hybrid_settings()
            )

    def test_existing_memories_preserved(self):

        first = create_retrieval_service(
            self.settings
        )

        first.manager.remember(
            "test.fact",
            "Synthetic persistent information",
            "fact",
        )

        before = first.manager.list_memories()

        second = create_retrieval_service(
            self.settings
        )

        self.assertEqual(
            second.manager.list_memories(),
            before,
        )

    @patch(
        "core.retrieval_factory.get_embedding_model_identity"
    )
    def test_empty_hybrid_memory_no_inference(
        self,
        mock_identity,
    ):

        service = create_retrieval_service(
            self.hybrid_settings()
        )

        self.assertEqual(
            service.retrieve("GPU"),
            [],
        )

        mock_identity.assert_not_called()

        self.assertEqual(
            service.last_diagnostics.status,
            "success",
        )

    @patch(
        "core.retrieval_factory.get_embedding_model_identity"
    )
    @patch(
        "core.retrieval_factory.EmbeddingClient"
    )
    def test_hybrid_retrieval_pipeline(
        self,
        mock_client,
        mock_identity,
    ):

        mock_identity.return_value = (
            "synthetic-model@"
            + "a" * 64
        )

        client = mock_client.return_value

        client.embed_documents.return_value = [
            [1.0, 0.0],
        ]

        client.embed_query.return_value = [
            1.0, 0.0,
        ]

        service = create_retrieval_service(
            self.hybrid_settings()
        )

        service.manager.remember(
            "hardware.gpu",
            "Synthetic graphics processor",
            "hardware",
        )

        results = service.retrieve("GPU")

        self.assertEqual(
            results[0]["key"],
            "hardware.gpu",
        )

        self.assertEqual(
            service.last_diagnostics.retrieval_methods,
            ("lexical", "semantic"),
        )

        self.assertEqual(
            service.last_diagnostics.status,
            "success",
        )

    @patch(
        "core.retrieval_factory.get_embedding_model_identity"
    )
    def test_runtime_semantic_fallback(
        self,
        mock_identity,
    ):

        mock_identity.side_effect = (
            EmbeddingError(
                "Synthetic model failure"
            )
        )

        service = create_retrieval_service(
            self.hybrid_settings()
        )

        service.manager.remember(
            "hardware.gpu",
            "Synthetic GPU",
            "hardware",
        )

        results = service.retrieve("GPU")

        self.assertEqual(
            results[0]["key"],
            "hardware.gpu",
        )

        self.assertTrue(
            service.last_diagnostics.fallback_used
        )

        self.assertEqual(
            service.last_diagnostics.status,
            "degraded",
        )

    def test_frozen_lexical_policy(self):

        self.assertEqual(
            LEXICAL_ONLY_POLICY.max_memories,
            5,
        )

        self.assertEqual(
            LEXICAL_ONLY_POLICY.min_score,
            1,
        )

        self.assertEqual(
            HYBRID_LEXICAL_POLICY.max_memories,
            10,
        )

        self.assertEqual(
            HYBRID_LEXICAL_POLICY.min_score,
            1,
        )

    def test_frozen_semantic_policy(self):

        self.assertEqual(
            PRODUCTION_SEMANTIC_POLICY.max_memories,
            10,
        )

        self.assertEqual(
            PRODUCTION_SEMANTIC_POLICY.min_similarity,
            0.63,
        )

    def test_frozen_hybrid_policy(self):

        policy = PRODUCTION_HYBRID_POLICY

        self.assertEqual(
            policy.max_memories,
            5,
        )

        self.assertEqual(
            policy.rank_constant,
            10,
        )

        self.assertEqual(
            policy.lexical_weight,
            1.0,
        )

        self.assertEqual(
            policy.semantic_weight,
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
