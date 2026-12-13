
import os
import sqlite3

from itertools import combinations
from pathlib import Path


CONVERSATION_APPLICATION_ID = 0x47414943
MEMORY_APPLICATION_ID = 0x4741494D
VECTOR_APPLICATION_ID = 0x47414956


CONVERSATION_SCHEMA = {
    "conversations": (
        ("id", "TEXT", 1),
        ("title", "TEXT", 0),
        ("created_at", "TEXT", 0),
    ),
    "sessions": (
        ("id", "TEXT", 1),
        ("conversation_id", "TEXT", 0),
        ("started_at", "TEXT", 0),
    ),
    "messages": (
        ("id", "INTEGER", 1),
        ("session_id", "TEXT", 0),
        ("role", "TEXT", 0),
        ("content", "TEXT", 0),
        ("created_at", "TEXT", 0),
    ),
}


LEGACY_CONVERSATION_SCHEMA = {
    "messages": (
        ("id", "INTEGER", 1),
        ("role", "TEXT", 0),
        ("content", "TEXT", 0),
        ("created_at", "TEXT", 0),
    ),
}


MEMORY_SCHEMA = {
    "memories": (
        ("id", "TEXT", 1),
        ("key", "TEXT", 0),
        ("category", "TEXT", 0),
        ("content", "TEXT", 0),
        ("source_type", "TEXT", 0),
        ("source_reference", "TEXT", 0),
        ("created_at", "TEXT", 0),
        ("updated_at", "TEXT", 0),
    ),
}


VECTOR_SCHEMA = {
    "memory_vectors": (
        ("memory_id", "TEXT", 1),
        ("fingerprint", "TEXT", 0),
        ("model_identity", "TEXT", 0),
        ("dimensions", "INTEGER", 0),
        ("vector", "BLOB", 0),
    ),
}


class DatabaseSafetyError(RuntimeError):
    pass


def validate_database_paths(settings) -> tuple[Path, ...]:

    paths = tuple(
        Path(path).resolve()
        for path in (
            settings.database_path,
            settings.memory_database_path,
            settings.vector_database_path,
        )
    )

    # Include SQLite's associated journal files.
    reserved_paths = []

    for path in paths:

        if path.exists() and not path.is_file():
            raise ValueError(
                "Database path must refer to a file"
            )

        reserved_paths.extend([
            path,
            Path(str(path) + "-journal").resolve(),
            Path(str(path) + "-wal").resolve(),
            Path(str(path) + "-shm").resolve(),
        ])

    normalized = [
        os.path.normcase(str(path))
        for path in reserved_paths
    ]

    if len(set(normalized)) != len(normalized):
        raise ValueError(
            "Database paths and SQLite sidecar files "
            "must use separate files"
        )

    for first, second in combinations(
        reserved_paths, 2
    ):

        if (
            first.exists()
            and second.exists()
            and first.samefile(second)
        ):
            raise ValueError(
                "Database paths refer to the same file"
            )

    return paths


def get_application_id(
    conn: sqlite3.Connection,
) -> int:

    return conn.execute(
        "PRAGMA application_id"
    ).fetchone()[0]


def get_schema_version(
    conn: sqlite3.Connection,
) -> int:

    return conn.execute(
        "PRAGMA user_version"
    ).fetchone()[0]


def get_user_objects(
    conn: sqlite3.Connection,
) -> list[tuple]:

    return [
        tuple(row)
        for row in conn.execute("""
            SELECT type, name, tbl_name
            FROM sqlite_master
            WHERE name NOT GLOB 'sqlite_*'
            ORDER BY type, name
        """)
    ]


def require_application_id(
    conn: sqlite3.Connection,
    expected: int,
    allow_legacy: bool = False,
) -> None:

    actual = get_application_id(conn)

    allowed = (
        {0, expected}
        if allow_legacy
        else {expected}
    )

    if actual not in allowed:
        raise DatabaseSafetyError(
            "Database application identifier mismatch"
        )


def require_empty_database(
    conn: sqlite3.Connection,
) -> None:

    if (
        get_application_id(conn) != 0
        or get_schema_version(conn) != 0
        or get_user_objects(conn)
    ):
        raise DatabaseSafetyError(
            "Expected an empty, unclaimed database"
        )


def require_schema(
    conn: sqlite3.Connection,
    expected_schema: dict,
) -> None:

    objects = get_user_objects(conn)

    tables = {
        name
        for kind, name, _ in objects
        if kind == "table"
    }

    if tables != set(expected_schema):
        raise DatabaseSafetyError(
            "Unexpected database tables"
        )

    # GAIOS does not currently use views or triggers.
    if any(
        kind not in {"table", "index"}
        for kind, _, _ in objects
    ):
        raise DatabaseSafetyError(
            "Unexpected database schema objects"
        )

    for table, expected_columns in (
        expected_schema.items()
    ):

        quoted_table = (
            '"' + table.replace('"', '""') + '"'
        )

        columns = conn.execute(
            f"PRAGMA table_xinfo({quoted_table})"
        ).fetchall()

        actual_columns = tuple(
            (
                row[1],
                row[2].upper(),
                row[5],
            )
            for row in columns
        )

        if actual_columns != expected_columns:
            raise DatabaseSafetyError(
                f"Unexpected column structure: {table}"
            )

        if any(row[6] != 0 for row in columns):
            raise DatabaseSafetyError(
                "Unexpected hidden or generated columns"
            )


def claim_database(
    conn: sqlite3.Connection,
    application_id: int,
) -> None:

    require_application_id(
        conn,
        application_id,
        allow_legacy=True,
    )

    if get_application_id(conn) == 0:

        conn.execute(
            f"PRAGMA application_id = "
            f"{int(application_id)}"
        )


def require_conversation_schema(
    conn: sqlite3.Connection,
) -> None:

    require_schema(
        conn,
        CONVERSATION_SCHEMA,
    )

    expected_relationships = {
        "sessions": {
            (
                "conversations",
                "conversation_id",
                "id",
            ),
        },
        "messages": {
            (
                "sessions",
                "session_id",
                "id",
            ),
        },
    }

    for table, expected in (
        expected_relationships.items()
    ):

        actual = {
            (row[2], row[3], row[4])
            for row in conn.execute(
                f"PRAGMA foreign_key_list({table})"
            )
        }

        if actual != expected:
            raise DatabaseSafetyError(
                "Unexpected conversation relationships"
            )


def require_memory_schema(
    conn: sqlite3.Connection,
) -> None:

    require_schema(
        conn,
        MEMORY_SCHEMA,
    )

    unique_key_found = False

    for index in conn.execute(
        "PRAGMA index_list(memories)"
    ):

        # Only complete, unique indexes qualify.
        if not index[2] or index[4]:
            continue

        index_name = (
            '"' + index[1].replace('"', '""') + '"'
        )

        columns = [
            row[2]
            for row in conn.execute(
                f"PRAGMA index_info({index_name})"
            )
        ]

        if columns == ["key"]:
            unique_key_found = True
            break

    if not unique_key_found:
        raise DatabaseSafetyError(
            "Memory key uniqueness constraint missing"
        )


def require_vector_schema(
    conn: sqlite3.Connection,
) -> None:

    require_schema(
        conn,
        VECTOR_SCHEMA,
    )
