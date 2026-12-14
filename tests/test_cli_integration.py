
import io
import json
import tempfile
import unittest

from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from config.settings import Settings

from core.conversation import ConversationManager
from core.embeddings import EmbeddingError
from core.memory import MemoryManager

from core.retrieval_factory import (
    create_retrieval_service,
)

from interfaces.cli import main
from interfaces.commands import CommandRouter

from memory.persistent import MemoryRepository
from memory.repository import ConversationRepository


def extract_context(messages):

    payload = messages[0]["content"].split(
        "\nConversation context:\n",
        1,
    )[1]

    context, _ = (
        json.JSONDecoder().raw_decode(payload)
    )

    return context


class IntegrationTestCase(unittest.TestCase):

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
            retrieval_mode="lexical",
            embedding_url=(
                "http://127.0.0.1:11434/api/embed"
            ),
            allow_external_embeddings=False,
        )

        self.inference = Mock(
            return_value="Synthetic response"
        )

    def create_components(self, mode="lexical"):

        settings = replace(
            self.settings,
            retrieval_mode=mode,
        )

        service = create_retrieval_service(
            settings
        )

        manager = ConversationManager(
            ConversationRepository(
                settings.database_path
            ),
            inference=self.inference,
            memory_retriever=service,
        )

        router = CommandRouter(
            manager,
            retrieval_service=service,
        )

        return service, manager, router

    def latest_memories(self):

        messages = self.inference.call_args.args[0]

        context = extract_context(messages)

        return context["persistent_memories"]


class TestRetrievalCommand(IntegrationTestCase):

    def test_status_without_service(self):

        manager = ConversationManager(
            ConversationRepository(
                self.settings.database_path
            ),
            inference=self.inference,
        )

        router = CommandRouter(manager)

        result = router.execute(
            "/retrieval-status"
        )

        self.assertEqual(
            result.output,
            "Retrieval diagnostics are unavailable.",
        )

    def test_status_before_first_retrieval(self):

        service, manager, router = (
            self.create_components()
        )

        result = router.execute(
            "/retrieval-status"
        )

        self.assertIn(
            "Retrieval mode: lexical",
            result.output,
        )

        self.assertIn(
            "Last status: not_started",
            result.output,
        )

        self.assertIn(
            "Returned memories: 0",
            result.output,
        )

        self.assertIsNone(
            manager.conversation_id
        )

        self.inference.assert_not_called()

    def test_status_rejects_arguments(self):

        _, _, router = self.create_components()

        result = router.execute(
            "/retrieval-status extra"
        )

        self.assertEqual(
            result.output,
            "Usage: /retrieval-status",
        )

    def test_status_is_case_insensitive(self):

        _, _, router = self.create_components()

        result = router.execute(
            "/RETRIEVAL-STATUS"
        )

        self.assertIn(
            "Last status: not_started",
            result.output,
        )

    def test_help_includes_retrieval_command(self):

        _, _, router = self.create_components()

        result = router.execute("/help")

        self.assertIn(
            "/retrieval-status",
            result.output,
        )

        self.assertIn(
            "/remember",
            result.output,
        )

    def test_status_after_lexical_retrieval(self):

        _, manager, router = (
            self.create_components()
        )

        router.execute(
            "/remember hardware hardware.gpu "
            "Synthetic GPU"
        )

        router.execute("/new Test")

        manager.send_message("GPU")

        result = router.execute(
            "/retrieval-status"
        )

        self.assertIn(
            "Last status: success",
            result.output,
        )

        self.assertIn(
            "Returned memories: 1",
            result.output,
        )

        self.assertIn(
            "Retrieval methods: lexical",
            result.output,
        )

        self.assertIn(
            "Fallback used: No",
            result.output,
        )

    def test_status_does_not_repeat_retrieval(self):

        service, manager, router = (
            self.create_components()
        )

        router.execute("/new Test")

        manager.send_message("GPU")

        before = service.last_diagnostics

        with patch.object(
            service,
            "retrieve",
            wraps=service.retrieve,
        ) as retrieve:

            router.execute("/retrieval-status")
            router.execute("/retrieval-status")

            retrieve.assert_not_called()

        self.assertIs(
            service.last_diagnostics,
            before,
        )

        self.assertEqual(
            self.inference.call_count,
            1,
        )

    def test_status_excludes_private_data(self):

        _, manager, router = (
            self.create_components()
        )

        router.execute(
            "/remember general private.note "
            "PRIVATE_SYNTHETIC_CONTENT"
        )

        router.execute("/new Test")

        manager.send_message(
            "private PRIVATE_SYNTHETIC_QUERY"
        )

        output = router.execute(
            "/retrieval-status"
        ).output

        self.assertNotIn(
            "PRIVATE_SYNTHETIC_CONTENT",
            output,
        )

        self.assertNotIn(
            "PRIVATE_SYNTHETIC_QUERY",
            output,
        )

        self.assertNotIn(
            "private.note",
            output,
        )

        self.assertNotIn(
            str(self.root),
            output,
        )

    def test_skipped_retrieval_status(self):

        _, manager, router = (
            self.create_components()
        )

        router.execute("/new Test")

        manager.send_message("the")

        output = router.execute(
            "/retrieval-status"
        ).output

        self.assertIn(
            "Last status: skipped",
            output,
        )

        self.assertIn(
            "Returned memories: 0",
            output,
        )


class TestSharedMemoryAuthority(
    IntegrationTestCase
):

    def test_memory_manager_is_shared(self):

        service, _, router = (
            self.create_components()
        )

        self.assertIs(
            router.memory_router.manager,
            service.manager,
        )

    def test_different_memory_manager_rejected(self):

        service, manager, _ = (
            self.create_components()
        )

        other_manager = MemoryManager(
            MemoryRepository(
                self.root / "other.db"
            )
        )

        with self.assertRaises(ValueError):

            CommandRouter(
                manager,
                memory_manager=other_manager,
                retrieval_service=service,
            )

    def test_different_retrieval_service_rejected(self):

        _, manager, _ = (
            self.create_components()
        )

        other_service = create_retrieval_service(
            self.settings
        )

        with self.assertRaises(ValueError):

            CommandRouter(
                manager,
                retrieval_service=other_service,
            )

    def test_remember_visible_to_conversation(self):

        _, manager, router = (
            self.create_components()
        )

        router.execute(
            "/remember hardware hardware.gpu "
            "Synthetic GPU"
        )

        router.execute("/new Test")

        manager.send_message("GPU")

        memories = self.latest_memories()

        self.assertEqual(
            memories[0]["content"],
            "Synthetic GPU",
        )

    def test_correction_visible_to_conversation(self):

        _, manager, router = (
            self.create_components()
        )

        router.execute(
            "/remember hardware hardware.gpu "
            "Old GPU"
        )

        router.execute("/new Test")

        manager.send_message("GPU")

        router.execute(
            "/correct hardware.gpu New GPU"
        )

        manager.send_message("GPU")

        memories = self.latest_memories()

        self.assertEqual(
            memories[0]["content"],
            "New GPU",
        )

    def test_deletion_visible_to_conversation(self):

        _, manager, router = (
            self.create_components()
        )

        router.execute(
            "/remember hardware hardware.gpu "
            "Synthetic GPU"
        )

        router.execute("/new Test")

        manager.send_message("GPU")

        router.execute(
            "/forget hardware.gpu --confirm"
        )

        manager.send_message("GPU")

        self.assertEqual(
            self.latest_memories(),
            [],
        )

    def test_commands_do_not_invoke_inference(self):

        service, _, router = (
            self.create_components()
        )

        router.execute(
            "/remember general example Test content"
        )

        router.execute("/recall example")

        router.execute(
            "/correct example Updated content"
        )

        router.execute("/memories")

        router.execute(
            "/forget example --confirm"
        )

        self.inference.assert_not_called()

        self.assertEqual(
            service.last_diagnostics.status,
            "not_started",
        )


class TestHybridCommandIntegration(
    IntegrationTestCase
):

    @patch(
        "core.retrieval_factory.get_embedding_model_identity"
    )
    @patch(
        "core.retrieval_factory.EmbeddingClient"
    )
    def test_hybrid_semantic_recall(
        self,
        mock_client,
        mock_identity,
    ):

        mock_identity.return_value = (
            "synthetic-model@" + "a" * 64
        )

        mock_client.return_value.embed_documents.return_value = [
            [1.0, 0.0],
        ]

        mock_client.return_value.embed_query.return_value = [
            1.0, 0.0,
        ]

        service, manager, router = (
            self.create_components("hybrid")
        )

        router.execute(
            "/remember hardware hardware.gpu "
            "Synthetic GPU"
        )

        router.execute("/new Test")

        manager.send_message(
            "What graphics accelerator do I have?"
        )

        memories = self.latest_memories()

        self.assertEqual(
            memories[0]["retrieval"]["methods"],
            ["semantic"],
        )

        self.assertEqual(
            service.last_diagnostics.status,
            "success",
        )

        output = router.execute(
            "/retrieval-status"
        ).output

        self.assertIn(
            "Retrieval methods: semantic",
            output,
        )

    @patch(
        "core.retrieval_factory.get_embedding_model_identity"
    )
    def test_hybrid_fallback_status(
        self,
        mock_identity,
    ):

        mock_identity.side_effect = EmbeddingError(
            "PRIVATE_EMBEDDING_FAILURE"
        )

        _, manager, router = (
            self.create_components("hybrid")
        )

        router.execute(
            "/remember hardware hardware.cpu "
            "Synthetic CPU"
        )

        router.execute("/new Test")

        answer = manager.send_message("CPU")

        self.assertEqual(
            answer,
            "Synthetic response",
        )

        output = router.execute(
            "/retrieval-status"
        ).output

        self.assertIn(
            "Last status: degraded",
            output,
        )

        self.assertIn(
            "Fallback used: Yes",
            output,
        )

        self.assertIn(
            "semantic_retrieval_failed",
            output,
        )

        self.assertNotIn(
            "PRIVATE_EMBEDDING_FAILURE",
            output,
        )

        self.assertEqual(
            len(manager.get_history()),
            2,
        )

    @patch(
        "core.retrieval_factory.get_embedding_model_identity"
    )
    @patch(
        "core.retrieval_factory.EmbeddingClient"
    )
    def test_hybrid_recovery(
        self,
        mock_client,
        mock_identity,
    ):

        mock_identity.side_effect = EmbeddingError(
            "Synthetic failure"
        )

        mock_client.return_value.embed_documents.return_value = [
            [1.0, 0.0],
        ]

        mock_client.return_value.embed_query.return_value = [
            1.0, 0.0,
        ]

        service, manager, router = (
            self.create_components("hybrid")
        )

        router.execute(
            "/remember hardware hardware.gpu "
            "Synthetic GPU"
        )

        router.execute("/new Test")

        manager.send_message("GPU")

        self.assertTrue(
            service.last_diagnostics.fallback_used
        )

        mock_identity.side_effect = None

        mock_identity.return_value = (
            "synthetic-model@" + "a" * 64
        )

        manager.send_message("GPU")

        output = router.execute(
            "/retrieval-status"
        ).output

        self.assertIn(
            "Last status: success",
            output,
        )

        self.assertIn(
            "Fallback used: No",
            output,
        )

        self.assertIn(
            "Error code: None",
            output,
        )

        self.assertEqual(
            len(manager.get_history()),
            4,
        )


class TestCLIEntryPoint(IntegrationTestCase):

    def run_cli(self, inputs, settings=None):

        settings = settings or self.settings

        output = io.StringIO()

        def create_manager(
            repository,
            **kwargs,
        ):

            return ConversationManager(
                repository,
                inference=self.inference,
                **kwargs,
            )

        with (
            patch(
                "interfaces.cli.load_settings",
                return_value=settings,
            ),
            patch(
                "interfaces.cli.ConversationManager",
                side_effect=create_manager,
            ),
            patch(
                "builtins.input",
                side_effect=inputs,
            ),
            redirect_stdout(output),
        ):

            main()

        return output.getvalue()

    def test_lexical_startup(self):

        output = self.run_cli([
            "/retrieval-status",
            "/exit",
        ])

        self.assertIn(
            "Retrieval mode: lexical",
            output,
        )

        self.assertIn(
            "Last status: not_started",
            output,
        )

        self.assertFalse(
            self.settings.vector_database_path.exists()
        )

        self.inference.assert_not_called()

    def test_lexical_conversation(self):

        output = self.run_cli([
            "/remember hardware hardware.gpu "
            "Synthetic GPU",
            "/new Test",
            "GPU",
            "/retrieval-status",
            "/exit",
        ])

        self.assertIn(
            "GAIOS: Synthetic response",
            output,
        )

        self.assertIn(
            "Last status: success",
            output,
        )

        self.assertNotIn(
            "[Retrieval notice:",
            output,
        )

        self.assertEqual(
            self.latest_memories()[0]["content"],
            "Synthetic GPU",
        )

    def test_hybrid_startup_without_inference(self):

        settings = replace(
            self.settings,
            retrieval_mode="hybrid",
        )

        with patch(
            "core.retrieval_factory.get_embedding_model_identity"
        ) as identity:

            output = self.run_cli(
                [
                    "/retrieval-status",
                    "/exit",
                ],
                settings,
            )

            identity.assert_not_called()

        self.assertIn(
            "Retrieval mode: hybrid",
            output,
        )

        self.assertIn(
            "External embedding access: Disabled",
            output,
        )

        self.assertTrue(
            settings.vector_database_path.exists()
        )

        self.inference.assert_not_called()

    @patch(
        "core.retrieval_factory.get_embedding_model_identity"
    )
    def test_cli_fallback_notice(
        self,
        mock_identity,
    ):

        mock_identity.side_effect = EmbeddingError(
            "PRIVATE_EMBEDDING_FAILURE"
        )

        settings = replace(
            self.settings,
            retrieval_mode="hybrid",
        )

        output = self.run_cli(
            [
                "/remember hardware hardware.cpu "
                "Synthetic CPU",
                "/new Test",
                "CPU",
                "/retrieval-status",
                "/exit",
            ],
            settings,
        )

        self.assertIn(
            "[Retrieval notice:",
            output,
        )

        self.assertIn(
            "GAIOS: Synthetic response",
            output,
        )

        self.assertIn(
            "Last status: degraded",
            output,
        )

        self.assertNotIn(
            "PRIVATE_EMBEDDING_FAILURE",
            output,
        )

        self.inference.assert_called_once()

    def test_invalid_embedding_endpoint_rejected(self):

        settings = replace(
            self.settings,
            retrieval_mode="hybrid",
            embedding_url=(
                "https://example.com/api/embed"
            ),
            allow_external_embeddings=False,
        )

        output = self.run_cli([], settings)

        self.assertIn(
            "GAIOS initialization error:",
            output,
        )

        self.assertFalse(
            settings.vector_database_path.exists()
        )

        self.assertFalse(
            settings.memory_database_path.exists()
        )

        self.assertFalse(
            settings.database_path.exists()
        )

        self.inference.assert_not_called()

    def test_database_collision_rejected(self):

        settings = replace(
            self.settings,
            vector_database_path=(
                self.settings.memory_database_path
            ),
        )

        output = self.run_cli([], settings)

        self.assertIn(
            "GAIOS initialization error:",
            output,
        )

        self.assertFalse(
            settings.memory_database_path.exists()
        )

        self.assertFalse(
            settings.database_path.exists()
        )

    def test_conversation_persists_across_restarts(self):

        self.run_cli([
            "/new Persistence test",
            "First message",
            "/exit",
        ])

        repository = ConversationRepository(
            self.settings.database_path
        )

        conversations = (
            repository.list_conversations()
        )

        conversation_id = conversations[0]["id"]

        output = self.run_cli([
            f"/resume {conversation_id}",
            "Second message",
            "/history",
            "/exit",
        ])

        self.assertIn(
            "USER: First message",
            output,
        )

        self.assertIn(
            "USER: Second message",
            output,
        )

        messages = repository.get_messages(
            conversation_id
        )

        self.assertEqual(len(messages), 4)


if __name__ == "__main__":
    unittest.main()
