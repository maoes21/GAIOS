
import sqlite3

from contextlib import closing
from pathlib import Path
from uuid import uuid4

from memory.database_safety import (
    CONVERSATION_APPLICATION_ID,
    LEGACY_CONVERSATION_SCHEMA,
    DatabaseSafetyError,
    claim_database,
    get_application_id,
    get_schema_version,
    get_user_objects,
    require_application_id,
    require_conversation_schema,
    require_empty_database,
    require_schema,
)


SCHEMA_VERSION = 2


def migrate_database(db_path: Path) -> None:
    """Initialize or migrate a recognized conversation database."""

    db_path = Path(db_path)

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with closing(
        sqlite3.connect(db_path)
    ) as conn:

        conn.execute("PRAGMA foreign_keys = ON")

        with conn:

            conn.execute("BEGIN IMMEDIATE")

            version = get_schema_version(conn)

            require_application_id(
                conn,
                CONVERSATION_APPLICATION_ID,
                allow_legacy=True,
            )

            if version == SCHEMA_VERSION:

                require_conversation_schema(conn)

                claim_database(
                    conn,
                    CONVERSATION_APPLICATION_ID,
                )

                return

            if version not in (0, 1):
                raise DatabaseSafetyError(
                    f"Unsupported conversation "
                    f"schema version: {version}"
                )

            if get_application_id(conn) != 0:
                raise DatabaseSafetyError(
                    "Unexpected identifier on "
                    "legacy conversation database"
                )

            objects = get_user_objects(conn)

            legacy_exists = bool(objects)

            if legacy_exists:

                require_schema(
                    conn,
                    LEGACY_CONVERSATION_SCHEMA,
                )

            else:

                require_empty_database(conn)

            if legacy_exists:

                conn.execute("""
                    ALTER TABLE messages
                    RENAME TO legacy_messages
                """)

            conn.execute("""
                CREATE TABLE conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP
                )
            """)

            conn.execute("""
                CREATE TABLE sessions (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    started_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id)
                )
            """)

            conn.execute("""
                CREATE TABLE messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL
                        CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id)
                        REFERENCES sessions(id)
                )
            """)

            if legacy_exists:

                conversation_id = str(uuid4())

                session_id = str(uuid4())

                conn.execute("""
                    INSERT INTO conversations (id, title)
                    VALUES (?, ?)
                """, (
                    conversation_id,
                    "Imported conversation history",
                ))

                conn.execute("""
                    INSERT INTO sessions (
                        id,
                        conversation_id
                    )
                    VALUES (?, ?)
                """, (
                    session_id,
                    conversation_id,
                ))

                conn.execute("""
                    INSERT INTO messages (
                        id,
                        session_id,
                        role,
                        content,
                        created_at
                    )
                    SELECT
                        id,
                        ?,
                        role,
                        content,
                        created_at
                    FROM legacy_messages
                    ORDER BY id
                """, (session_id,))

                conn.execute(
                    "DROP TABLE legacy_messages"
                )

            conn.execute("""
                CREATE INDEX idx_sessions_conversation
                ON sessions(conversation_id)
            """)

            conn.execute("""
                CREATE INDEX idx_messages_session
                ON messages(session_id)
            """)

            require_conversation_schema(conn)

            claim_database(
                conn,
                CONVERSATION_APPLICATION_ID,
            )

            conn.execute(
                f"PRAGMA user_version = {SCHEMA_VERSION}"
            )
