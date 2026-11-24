
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

from memory.migrations import migrate_database


class ConversationRepository:

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        migrate_database(self.db_path)

    @contextmanager
    def _connection(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")

            with conn:
                yield conn

    def create_conversation(self, title: str) -> str:
        conversation_id = str(uuid4())

        with self._connection() as conn:
            conn.execute("""
                INSERT INTO conversations (id, title)
                VALUES (?, ?)
            """, (conversation_id, title))

        return conversation_id

    def list_conversations(self) -> list[dict]:
        with self._connection() as conn:
            rows = conn.execute("""
                SELECT id, title, created_at
                FROM conversations
                ORDER BY created_at DESC, id
            """).fetchall()

        return [dict(row) for row in rows]

    def create_session(self, conversation_id: str) -> str:
        session_id = str(uuid4())

        with self._connection() as conn:
            conn.execute("""
                INSERT INTO sessions (id, conversation_id)
                VALUES (?, ?)
            """, (session_id, conversation_id))

        return session_id

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> int:

        if role not in ("user", "assistant"):
            raise ValueError("Invalid message role")

        with self._connection() as conn:
            cursor = conn.execute("""
                INSERT INTO messages (
                    session_id, role, content
                )
                VALUES (?, ?, ?)
            """, (session_id, role, content))

            return cursor.lastrowid

    def add_exchange(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:

        with self._connection() as conn:
            conn.executemany("""
                INSERT INTO messages (
                    session_id, role, content
                )
                VALUES (?, ?, ?)
            """, [
                (session_id, "user", user_message),
                (session_id, "assistant", assistant_message),
            ])

    def get_messages(
        self,
        conversation_id: str,
    ) -> list[dict]:

        with self._connection() as conn:
            rows = conn.execute("""
                SELECT
                    messages.id,
                    messages.session_id,
                    messages.role,
                    messages.content,
                    messages.created_at
                FROM messages
                JOIN sessions
                    ON messages.session_id = sessions.id
                WHERE sessions.conversation_id = ?
                ORDER BY messages.id
            """, (conversation_id,)).fetchall()

        return [dict(row) for row in rows]

    def get_user_messages(
        self,
        conversation_id: str,
    ) -> list[dict]:

        return [
            message
            for message in self.get_messages(conversation_id)
            if message["role"] == "user"
        ]
