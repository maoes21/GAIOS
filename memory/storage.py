
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


DEFAULT_DB_PATH = Path(
    r"E:\GAIOS-Data\Memory\conversations.db"
)


class ConversationStore:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                yield conn

    def _initialize(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL
                        CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP
                )
            """)

    def add_message(self, role: str, content: str):
        if role not in ("user", "assistant"):
            raise ValueError("Invalid message role")

        with self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (role, content) VALUES (?, ?)",
                (role, content),
            )

    def get_messages(self) -> list[dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content FROM messages ORDER BY id"
            ).fetchall()

        return [
            {"role": role, "content": content}
            for role, content in rows
        ]
