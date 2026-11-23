
import tempfile
import unittest
from pathlib import Path

from memory.storage import ConversationStore


class TestConversationStore(unittest.TestCase):

    def test_messages_persist_between_instances(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "test.db"

            first = ConversationStore(db_path)
            first.add_message("user", "Hello")
            first.add_message("assistant", "Hi!")

            second = ConversationStore(db_path)

            self.assertEqual(
                second.get_messages(),
                [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi!"},
                ],
            )

    def test_invalid_role_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "test.db"
            store = ConversationStore(db_path)

            with self.assertRaises(ValueError):
                store.add_message("system", "Invalid")


if __name__ == "__main__":
    unittest.main()
