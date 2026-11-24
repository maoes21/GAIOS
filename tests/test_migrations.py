
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from memory.migrations import migrate_database
from memory.storage import ConversationStore


class TestDatabaseMigration(unittest.TestCase):

    def test_new_database(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "test.db"

            migrate_database(db_path)

            with closing(sqlite3.connect(db_path)) as conn:
                tables = conn.execute("""
                    SELECT name FROM sqlite_master
                    WHERE type = 'table'
                """).fetchall()

                names = {row[0] for row in tables}

                self.assertIn("conversations", names)
                self.assertIn("sessions", names)
                self.assertIn("messages", names)

                version = conn.execute(
                    "PRAGMA user_version"
                ).fetchone()[0]

                self.assertEqual(version, 2)

    def test_existing_messages_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "test.db"

            store = ConversationStore(db_path)
            store.add_message(
                "user",
                "Remember silver orbit seven."
            )
            store.add_message(
                "assistant",
                "Understood."
            )

            migrate_database(db_path)

            with closing(sqlite3.connect(db_path)) as conn:
                messages = conn.execute("""
                    SELECT role, content
                    FROM messages
                    ORDER BY id
                """).fetchall()

                self.assertEqual(messages, [
                    ("user", "Remember silver orbit seven."),
                    ("assistant", "Understood."),
                ])

                conversations = conn.execute("""
                    SELECT COUNT(*) FROM conversations
                """).fetchone()[0]

                self.assertEqual(conversations, 1)

    def test_migration_can_run_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "test.db"

            migrate_database(db_path)
            migrate_database(db_path)

            with closing(sqlite3.connect(db_path)) as conn:
                version = conn.execute(
                    "PRAGMA user_version"
                ).fetchone()[0]

                self.assertEqual(version, 2)


if __name__ == "__main__":
    unittest.main()
