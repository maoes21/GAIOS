
import os
import sqlite3
import tempfile
import unittest

from contextlib import closing
from dataclasses import replace
from pathlib import Path

from config.settings import Settings

from memory.database_safety import (
    CONVERSATION_APPLICATION_ID,
    MEMORY_APPLICATION_ID,
    VECTOR_APPLICATION_ID,
    DatabaseSafetyError,
    validate_database_paths,
)

from memory.repository import ConversationRepository
from memory.persistent import MemoryRepository
from memory.vectors import VectorRepository


class DatabaseSafetyTestCase(unittest.TestCase):

    def setUp(self):

        directory = tempfile.TemporaryDirectory()

        self.addCleanup(directory.cleanup)

        self.root = Path(directory.name)

        self.conversation_path = (
            self.root / "conversations.db"
        )

        self.memory_path = (
            self.root / "memories.db"
        )

        self.vector_path = (
            self.root / "vectors.db"
        )

        self.settings = replace(
            Settings(),
            database_path=self.conversation_path,
            memory_database_path=self.memory_path,
            vector_database_path=self.vector_path,
        )

    def execute_sql(self, path, sql):

        with closing(sqlite3.connect(path)) as conn:

            with conn:

                conn.executescript(sql)

    def application_id(self, path):

        with closing(sqlite3.connect(path)) as conn:

            return conn.execute(
                "PRAGMA application_id"
            ).fetchone()[0]

    def schema_version(self, path):

        with closing(sqlite3.connect(path)) as conn:

            return conn.execute(
                "PRAGMA user_version"
            ).fetchone()[0]

    def assert_rejected_unchanged(
        self,
        repository,
        path,
    ):

        original = path.read_bytes()

        with self.assertRaises(DatabaseSafetyError):

            repository(path)

        self.assertEqual(
            path.read_bytes(),
            original,
        )


class TestDatabasePathIsolation(
    DatabaseSafetyTestCase
):

    def test_distinct_paths_accepted(self):

        paths = validate_database_paths(
            self.settings
        )

        self.assertEqual(len(paths), 3)

        self.assertEqual(len(set(paths)), 3)

    def test_conversation_memory_collision(self):

        settings = replace(
            self.settings,
            memory_database_path=self.conversation_path,
        )

        with self.assertRaises(ValueError):

            validate_database_paths(settings)

    def test_conversation_vector_collision(self):

        settings = replace(
            self.settings,
            vector_database_path=self.conversation_path,
        )

        with self.assertRaises(ValueError):

            validate_database_paths(settings)

    def test_memory_vector_collision(self):

        settings = replace(
            self.settings,
            vector_database_path=self.memory_path,
        )

        with self.assertRaises(ValueError):

            validate_database_paths(settings)

    def test_equivalent_paths_rejected(self):

        alias = (
            self.root
            / "subdirectory"
            / ".."
            / "conversations.db"
        )

        settings = replace(
            self.settings,
            memory_database_path=alias,
        )

        with self.assertRaises(ValueError):

            validate_database_paths(settings)

    def test_existing_directory_rejected(self):

        settings = replace(
            self.settings,
            database_path=self.root,
        )

        with self.assertRaises(ValueError):

            validate_database_paths(settings)

    def test_hard_link_collision(self):

        self.conversation_path.touch()

        try:

            os.link(
                self.conversation_path,
                self.memory_path,
            )

        except (OSError, NotImplementedError):

            self.skipTest(
                "Hard links unavailable"
            )

        with self.assertRaises(ValueError):

            validate_database_paths(self.settings)

    def test_symbolic_link_collision(self):

        self.conversation_path.touch()

        try:

            self.memory_path.symlink_to(
                self.conversation_path
            )

        except (OSError, NotImplementedError):

            self.skipTest(
                "Symbolic links unavailable"
            )

        with self.assertRaises(ValueError):

            validate_database_paths(self.settings)

    def test_wal_collision(self):

        settings = replace(
            self.settings,
            memory_database_path=Path(
                str(self.conversation_path) + "-wal"
            ),
        )

        with self.assertRaises(ValueError):

            validate_database_paths(settings)

    def test_journal_collision(self):

        settings = replace(
            self.settings,
            vector_database_path=Path(
                str(self.memory_path) + "-journal"
            ),
        )

        with self.assertRaises(ValueError):

            validate_database_paths(settings)

    def test_shm_collision(self):

        settings = replace(
            self.settings,
            memory_database_path=Path(
                str(self.conversation_path) + "-shm"
            ),
        )

        with self.assertRaises(ValueError):

            validate_database_paths(settings)

    def test_validation_does_not_create_files(self):

        validate_database_paths(self.settings)

        self.assertEqual(
            list(self.root.iterdir()),
            [],
        )


class TestDatabaseIdentity(
    DatabaseSafetyTestCase
):

    def test_conversation_identifier(self):

        ConversationRepository(
            self.conversation_path
        )

        self.assertEqual(
            self.application_id(
                self.conversation_path
            ),
            CONVERSATION_APPLICATION_ID,
        )

        self.assertEqual(
            self.schema_version(
                self.conversation_path
            ),
            2,
        )

    def test_memory_identifier(self):

        MemoryRepository(self.memory_path)

        self.assertEqual(
            self.application_id(self.memory_path),
            MEMORY_APPLICATION_ID,
        )

        self.assertEqual(
            self.schema_version(self.memory_path),
            1,
        )

    def test_vector_identifier(self):

        VectorRepository(self.vector_path)

        self.assertEqual(
            self.application_id(self.vector_path),
            VECTOR_APPLICATION_ID,
        )

    def test_cross_repository_rejection(self):

        repositories = (
            (
                ConversationRepository,
                self.conversation_path,
            ),
            (
                MemoryRepository,
                self.memory_path,
            ),
            (
                VectorRepository,
                self.vector_path,
            ),
        )

        for repository, path in repositories:

            repository(path)

        for owner, path in repositories:

            for other, _ in repositories:

                if owner is other:
                    continue

                with self.subTest(
                    owner=owner.__name__,
                    other=other.__name__,
                ):

                    self.assert_rejected_unchanged(
                        other,
                        path,
                    )

    def test_foreign_identifier_rejected(self):

        self.execute_sql(
            self.memory_path,
            "PRAGMA application_id = 12345;",
        )

        self.assert_rejected_unchanged(
            MemoryRepository,
            self.memory_path,
        )

    def test_unknown_database_rejected(self):

        self.execute_sql(
            self.conversation_path,
            "CREATE TABLE unrelated (value TEXT);",
        )

        self.assert_rejected_unchanged(
            ConversationRepository,
            self.conversation_path,
        )

    def test_unknown_memory_version_rejected(self):

        self.execute_sql(
            self.memory_path,
            "PRAGMA user_version = 99;",
        )

        self.assert_rejected_unchanged(
            MemoryRepository,
            self.memory_path,
        )


class TestLegacyDatabaseCompatibility(
    DatabaseSafetyTestCase
):

    def test_existing_conversations_preserved(self):

        repository = ConversationRepository(
            self.conversation_path
        )

        conversation_id = (
            repository.create_conversation(
                "Synthetic conversation"
            )
        )

        session_id = repository.create_session(
            conversation_id
        )

        repository.add_exchange(
            session_id,
            "Synthetic question",
            "Synthetic answer",
        )

        before = repository.get_messages(
            conversation_id
        )

        self.execute_sql(
            self.conversation_path,
            "PRAGMA application_id = 0;",
        )

        reopened = ConversationRepository(
            self.conversation_path
        )

        self.assertEqual(
            reopened.get_messages(conversation_id),
            before,
        )

        self.assertEqual(
            self.application_id(
                self.conversation_path
            ),
            CONVERSATION_APPLICATION_ID,
        )

    def test_existing_memories_preserved(self):

        repository = MemoryRepository(
            self.memory_path
        )

        repository.create_memory(
            "test.fact",
            "Synthetic memory",
            "fact",
        )

        before = repository.list_memories()

        self.execute_sql(
            self.memory_path,
            "PRAGMA application_id = 0;",
        )

        reopened = MemoryRepository(
            self.memory_path
        )

        self.assertEqual(
            reopened.list_memories(),
            before,
        )

        self.assertEqual(
            self.application_id(self.memory_path),
            MEMORY_APPLICATION_ID,
        )

    def test_unidentified_vector_rejected(self):

        VectorRepository(self.vector_path)

        self.execute_sql(
            self.vector_path,
            "PRAGMA application_id = 0;",
        )

        self.assert_rejected_unchanged(
            VectorRepository,
            self.vector_path,
        )

    def test_legacy_memory_not_conversation(self):

        MemoryRepository(self.memory_path)

        self.execute_sql(
            self.memory_path,
            "PRAGMA application_id = 0;",
        )

        self.assert_rejected_unchanged(
            ConversationRepository,
            self.memory_path,
        )

    def test_legacy_conversation_not_memory(self):

        ConversationRepository(
            self.conversation_path
        )

        self.execute_sql(
            self.conversation_path,
            "PRAGMA application_id = 0;",
        )

        self.assert_rejected_unchanged(
            MemoryRepository,
            self.conversation_path,
        )

    def test_repeated_initialization(self):

        for _ in range(3):

            ConversationRepository(
                self.conversation_path
            )

            MemoryRepository(self.memory_path)

            VectorRepository(self.vector_path)


class TestSchemaValidation(
    DatabaseSafetyTestCase
):

    def test_wrong_memory_columns(self):

        self.execute_sql(
            self.memory_path,
            """
            CREATE TABLE memories (
                id TEXT PRIMARY KEY
            );
            PRAGMA user_version = 1;
            """,
        )

        self.assert_rejected_unchanged(
            MemoryRepository,
            self.memory_path,
        )

    def test_missing_memory_uniqueness(self):

        self.execute_sql(
            self.memory_path,
            """
            CREATE TABLE memories (
                id TEXT PRIMARY KEY,
                key TEXT,
                category TEXT,
                content TEXT,
                source_type TEXT,
                source_reference TEXT,
                created_at TEXT,
                updated_at TEXT
            );
            PRAGMA user_version = 1;
            """,
        )

        self.assert_rejected_unchanged(
            MemoryRepository,
            self.memory_path,
        )

    def test_wrong_conversation_schema(self):

        self.execute_sql(
            self.conversation_path,
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY
            );
            PRAGMA user_version = 2;
            """,
        )

        self.assert_rejected_unchanged(
            ConversationRepository,
            self.conversation_path,
        )

    def test_wrong_vector_schema(self):

        self.execute_sql(
            self.vector_path,
            f"""
            CREATE TABLE memory_vectors (
                memory_id TEXT PRIMARY KEY
            );
            PRAGMA user_version = 1;
            PRAGMA application_id = {VECTOR_APPLICATION_ID};
            """,
        )

        self.assert_rejected_unchanged(
            VectorRepository,
            self.vector_path,
        )

    def test_unexpected_table_rejected(self):

        MemoryRepository(self.memory_path)

        self.execute_sql(
            self.memory_path,
            "CREATE TABLE unrelated (value TEXT);",
        )

        self.assert_rejected_unchanged(
            MemoryRepository,
            self.memory_path,
        )

    def test_unexpected_view_rejected(self):

        MemoryRepository(self.memory_path)

        self.execute_sql(
            self.memory_path,
            """
            CREATE VIEW unexpected_view
            AS SELECT * FROM memories;
            """,
        )

        self.assert_rejected_unchanged(
            MemoryRepository,
            self.memory_path,
        )

    def test_unexpected_trigger_rejected(self):

        MemoryRepository(self.memory_path)

        self.execute_sql(
            self.memory_path,
            """
            CREATE TRIGGER unexpected_trigger
            AFTER INSERT ON memories
            BEGIN
                DELETE FROM memories;
            END;
            """,
        )

        self.assert_rejected_unchanged(
            MemoryRepository,
            self.memory_path,
        )

    def test_identified_database_still_validated(self):

        MemoryRepository(self.memory_path)

        self.execute_sql(
            self.memory_path,
            "ALTER TABLE memories ADD COLUMN extra TEXT;",
        )

        self.assert_rejected_unchanged(
            MemoryRepository,
            self.memory_path,
        )


if __name__ == "__main__":
    unittest.main()
