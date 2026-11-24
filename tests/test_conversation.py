
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from core.conversation import ConversationManager
from memory.repository import ConversationRepository


class TestConversationManager(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        self.repository = ConversationRepository(
            Path(directory.name) / "test.db"
        )

        self.inference = Mock(
            return_value="Test response"
        )

        self.manager = ConversationManager(
            self.repository,
            inference=self.inference,
        )

    def test_send_message(self):
        conversation = self.manager.new_conversation(
            "Test conversation"
        )

        answer = self.manager.send_message("Hello")

        self.assertEqual(answer, "Test response")

        self.inference.assert_called_once_with([
            {"role": "user", "content": "Hello"}
        ])

        history = self.repository.get_messages(
            conversation
        )

        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["content"], "Hello")
        self.assertEqual(
            history[1]["content"],
            "Test response",
        )

    def test_resume_creates_new_session(self):
        conversation = self.manager.new_conversation(
            "Persistent conversation"
        )

        original_session = self.manager.session_id

        self.manager.send_message("First message")

        self.manager.resume_conversation(conversation)

        self.assertNotEqual(
            original_session,
            self.manager.session_id,
        )

        history = self.manager.get_history()

        self.assertEqual(len(history), 2)
        self.assertEqual(
            history[0]["session_id"],
            original_session,
        )

    def test_requires_active_conversation(self):
        with self.assertRaises(RuntimeError):
            self.manager.send_message("Hello")

    def test_failed_inference_does_not_save_exchange(self):
        self.manager.new_conversation("Failure test")

        self.inference.side_effect = RuntimeError(
            "Inference failed"
        )

        with self.assertRaises(RuntimeError):
            self.manager.send_message("Hello")

        self.assertEqual(
            self.manager.get_history(),
            [],
        )


if __name__ == "__main__":
    unittest.main()
