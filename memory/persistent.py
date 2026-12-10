
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4


MEMORY_SCHEMA_VERSION = 1

MEMORY_CATEGORIES = frozenset({
    "fact",
    "preference",
    "hardware",
    "decision",
    "goal",
    "project",
    "general",
})


class MemoryRepository:

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize()

    @contextmanager
    def _connection(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row

            with conn:
                yield conn

    def _initialize(self):
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")

            version = conn.execute(
                "PRAGMA user_version"
            ).fetchone()[0]

            if version == MEMORY_SCHEMA_VERSION:
                return

            if version != 0:
                raise RuntimeError(
                    f"Unsupported memory schema: {version}"
                )

            existing_tables = conn.execute("""
                SELECT name FROM sqlite_master
                WHERE type = 'table'
                AND name NOT LIKE 'sqlite_%'
            """).fetchall()

            if existing_tables:
                raise RuntimeError(
                    "Expected an empty memory database"
                )

            conn.execute("""
                CREATE TABLE memories (
                    id TEXT PRIMARY KEY,
                    key TEXT NOT NULL UNIQUE,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source_type TEXT NOT NULL
                        CHECK (source_type = 'user_explicit'),
                    source_reference TEXT,
                    created_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP
                )
            """)

            conn.execute("""
                CREATE INDEX idx_memories_category
                ON memories(category)
            """)

            conn.execute("PRAGMA user_version = 1")

    def create_memory(
        self,
        key: str,
        content: str,
        category: str = "general",
        source_reference: str | None = None,
    ) -> str:

        key = key.strip().casefold()
        content = content.strip()
        category = category.strip().casefold()

        if not key:
            raise ValueError("Memory key cannot be empty")

        if not content:
            raise ValueError("Memory content cannot be empty")

        if category not in MEMORY_CATEGORIES:
            raise ValueError(
                f"Invalid memory category: {category}"
            )

        memory_id = str(uuid4())

        with self._connection() as conn:
            conn.execute("""
                INSERT INTO memories (
                    id,
                    key,
                    category,
                    content,
                    source_type,
                    source_reference
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                memory_id,
                key,
                category,
                content,
                "user_explicit",
                source_reference,
            ))

        return memory_id

    def get_memory(self, key: str) -> dict | None:
        key = key.strip().casefold()

        with self._connection() as conn:
            row = conn.execute("""
                SELECT *
                FROM memories
                WHERE key = ?
            """, (key,)).fetchone()

        return dict(row) if row is not None else None

    def list_memories(
        self,
        category: str | None = None,
    ) -> list[dict]:

        with self._connection() as conn:

            if category is None:
                rows = conn.execute("""
                    SELECT *
                    FROM memories
                    ORDER BY category, key
                """).fetchall()

            else:
                rows = conn.execute("""
                    SELECT *
                    FROM memories
                    WHERE category = ?
                    ORDER BY key
                """, (
                    category.strip().casefold(),
                )).fetchall()

        return [dict(row) for row in rows]

    def update_memory(
        self,
        key: str,
        content: str,
        source_reference: str | None = None,
    ) -> bool:

        key = key.strip().casefold()
        content = content.strip()

        if not key:
            raise ValueError("Memory key cannot be empty")

        if not content:
            raise ValueError("Memory content cannot be empty")

        with self._connection() as conn:
            cursor = conn.execute("""
                UPDATE memories
                SET content = ?,
                    source_reference = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE key = ?
            """, (
                content,
                source_reference,
                key,
            ))

            return cursor.rowcount == 1

    def delete_memory(self, key: str) -> bool:
        key = key.strip().casefold()

        if not key:
            raise ValueError("Memory key cannot be empty")

        with self._connection() as conn:
            cursor = conn.execute("""
                DELETE FROM memories
                WHERE key = ?
            """, (key,))

            return cursor.rowcount == 1

    def search_memories(self, query: str) -> list[dict]:
        query = query.strip().casefold()

        if not query:
            raise ValueError("Search query cannot be empty")

        memories = self.list_memories()

        return [
            memory
            for memory in memories
            if any(
                query in memory[field].casefold()
                for field in ("key", "content", "category")
            )
        ]
