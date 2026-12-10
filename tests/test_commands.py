
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from core.conversation import ConversationManager
from interfaces.commands import CommandRouter
from memory.repository import ConversationRepository

from core.memory import MemoryManager
from memory.persistent import MemoryRepository


class TestCommandRouter(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        repository = ConversationRepository(
            Path(directory.name) / "test.db"
        )

        self.inference = Mock(
            return_value="Test response"
        )

        self.manager = ConversationManager(
            repository,
            inference=self.inference,
        )

        self.router = CommandRouter(self.manager)

    def test_new_conversation(self):
        result = self.router.execute("/new Development")

        self.assertIn(
            "Created conversation: Development",
            result.output,
        )

        self.assertIsNotNone(
            self.manager.conversation_id
        )

        self.inference.assert_not_called()

    def test_list_conversations(self):
        self.router.execute("/new Development")
        self.router.execute("/new Gaming")

        result = self.router.execute("/list")

        self.assertIn("Development", result.output)
        self.assertIn("Gaming", result.output)
        self.assertIn("[active]", result.output)

    def test_resume_conversation(self):
        first = self.manager.new_conversation("First")

        self.manager.new_conversation("Second")

        result = self.router.execute(
            f"/resume {first}"
        )

        self.assertEqual(
            self.manager.conversation_id,
            first,
        )

        self.assertIn("Resumed: First", result.output)

    def test_resume_unknown_conversation(self):
        result = self.router.execute(
            "/resume nonexistent"
        )

        self.assertEqual(
            result.output,
            "Conversation not found.",
        )

    def test_history_requires_conversation(self):
        result = self.router.execute("/history")

        self.assertEqual(
            result.output,
            "No active conversation.",
        )

    def test_history_displays_messages(self):
        self.manager.new_conversation("History test")
        self.manager.send_message("Hello")

        result = self.router.execute("/history")

        self.assertIn("USER: Hello", result.output)
        self.assertIn(
            "ASSISTANT: Test response",
            result.output,
        )

    def test_evidence_excludes_assistant_claims(self):
        self.manager.new_conversation("Evidence test")

        self.inference.return_value = (
            "Test phrase: blue comet two"
        )

        self.manager.send_message(
            "Test phrase: silver orbit seven"
        )

        self.inference.reset_mock()

        result = self.router.execute(
            "/evidence test phrase"
        )

        self.assertIn(
            "silver orbit seven",
            result.output,
        )

        self.assertNotIn(
            "blue comet two",
            result.output,
        )

        self.inference.assert_not_called()

    def test_unknown_command(self):
        result = self.router.execute("/unknown")

        self.assertIn(
            "Unknown command",
            result.output,
        )

    def test_exit_command(self):
        result = self.router.execute("/exit")

        self.assertTrue(result.should_exit)

    def test_memory_command_delegation(self):
        memory_path = (
            self.manager.repository.db_path.parent
            / "memories.db"
        )

        memory_manager = MemoryManager(
            MemoryRepository(memory_path)
        )

        router = CommandRouter(
            self.manager,
            memory_manager=memory_manager,
        )

        result = router.execute(
            "/remember general example Test content"
        )

        self.assertIn("Memory created", result.output)

        self.assertEqual(
            memory_manager.recall("example")["content"],
            "Test content",
        )

        self.inference.assert_not_called()

    def test_memory_without_active_conversation(self):
        memory_path = (
            self.manager.repository.db_path.parent
            / "memories.db"
        )

        memory_manager = MemoryManager(
            MemoryRepository(memory_path)
        )

        router = CommandRouter(
            self.manager,
            memory_manager=memory_manager,
        )

        self.assertIsNone(self.manager.conversation_id)

        router.execute(
            "/remember general example Test content"
        )

        result = router.execute("/recall example")

        self.assertIn("Test content", result.output)
        self.assertIsNone(self.manager.conversation_id)

        self.inference.assert_not_called()

    def test_memory_unavailable(self):
        result = self.router.execute("/memories")

        self.assertEqual(
            result.output,
            "Persistent memory is unavailable.",
        )

    def test_help_includes_memory_commands(self):
        memory_path = (
            self.manager.repository.db_path.parent
            / "memories.db"
        )

        memory_manager = MemoryManager(
            MemoryRepository(memory_path)
        )

        router = CommandRouter(
            self.manager,
            memory_manager=memory_manager,
        )

        result = router.execute("/help")

        self.assertIn("/new", result.output)
        self.assertIn("/remember", result.output)
        self.assertIn("/forget", result.output)


if __name__ == "__main__":
    unittest.main()
