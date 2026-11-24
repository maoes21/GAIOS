
import tempfile
import unittest
from pathlib import Path

from memory.repository import ConversationRepository


class TestConversationRepository(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        self.repository = ConversationRepository(
            Path(directory.name) / "test.db"
        )

    def test_create_conversation(self):
        conversation_id = (
            self.repository.create_conversation("GAIOS")
        )

        conversations = (
            self.repository.list_conversations()
        )

        self.assertEqual(len(conversations), 1)
        self.assertEqual(
            conversations[0]["id"],
            conversation_id,
        )
        self.assertEqual(
            conversations[0]["title"],
            "GAIOS",
        )

    def test_conversation_isolation(self):
        first = self.repository.create_conversation(
            "Development"
        )
        second = self.repository.create_conversation(
            "Gaming"
        )

        first_session = self.repository.create_session(first)
        second_session = self.repository.create_session(second)

        self.repository.add_message(
            first_session,
            "user",
            "Development message",
        )

        self.repository.add_message(
            second_session,
            "user",
            "Gaming message",
        )

        messages = self.repository.get_messages(first)

        self.assertEqual(len(messages), 1)
        self.assertEqual(
            messages[0]["content"],
            "Development message",
        )

    def test_session_provenance(self):
        conversation = (
            self.repository.create_conversation("GAIOS")
        )

        first = self.repository.create_session(conversation)
        second = self.repository.create_session(conversation)

        self.repository.add_message(
            first, "user", "First session"
        )

        self.repository.add_message(
            second, "user", "Second session"
        )

        messages = self.repository.get_messages(
            conversation
        )

        self.assertEqual(messages[0]["session_id"], first)
        self.assertEqual(messages[1]["session_id"], second)

    def test_user_message_retrieval(self):
        conversation = (
            self.repository.create_conversation("Memory test")
        )

        session = self.repository.create_session(conversation)

        self.repository.add_exchange(
            session,
            "Remember silver orbit seven.",
            "The phrase is blue comet two.",
        )

        messages = self.repository.get_user_messages(
            conversation
        )

        self.assertEqual(len(messages), 1)
        self.assertEqual(
            messages[0]["content"],
            "Remember silver orbit seven.",
        )


if __name__ == "__main__":
    unittest.main()
