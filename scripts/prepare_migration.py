
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from config.settings import load_settings
from memory.migrations import migrate_database


def backup_database(source: Path, destination: Path):
    if not source.is_file():
        raise FileNotFoundError(source)

    if destination.exists():
        raise FileExistsError(destination)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with closing(sqlite3.connect(
        source.resolve().as_uri() + "?mode=ro",
        uri=True,
    )) as source_conn:

        with closing(sqlite3.connect(
            destination
        )) as destination_conn:

            source_conn.backup(destination_conn)


def read_messages(db_path: Path) -> list[tuple]:
    with closing(sqlite3.connect(
        db_path.resolve().as_uri() + "?mode=ro",
        uri=True,
    )) as conn:

        return conn.execute("""
            SELECT id, role, content, created_at
            FROM messages
            ORDER BY id
        """).fetchall()


def validate_database(db_path: Path):
    with closing(sqlite3.connect(
        db_path.resolve().as_uri() + "?mode=ro",
        uri=True,
    )) as conn:

        integrity = conn.execute(
            "PRAGMA integrity_check"
        ).fetchall()

        if integrity != [("ok",)]:
            raise RuntimeError(
                f"Integrity check failed: {integrity}"
            )

        violations = conn.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        if violations:
            raise RuntimeError(
                f"Foreign key violations: {violations}"
            )

        version = conn.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        if version != 2:
            raise RuntimeError(
                f"Unexpected schema version: {version}"
            )


def main():
    source = load_settings().database_path

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup = (
        source.parent
        / "Backups"
        / f"{source.stem}_{timestamp}.db"
    )

    candidate = (
        source.parent
        / f"{source.stem}_candidate_{timestamp}.db"
    )

    print(f"Source: {source}")

    backup_database(source, backup)
    print(f"Backup created: {backup}")

    original_messages = read_messages(backup)

    backup_database(backup, candidate)
    print(f"Candidate created: {candidate}")

    migrate_database(candidate)
    validate_database(candidate)

    migrated_messages = read_messages(candidate)

    if original_messages != migrated_messages:
        raise RuntimeError(
            "Migration changed original message records"
        )

    print()
    print(f"Original messages: {len(original_messages)}")
    print(f"Migrated messages: {len(migrated_messages)}")
    print("Schema version: 2")
    print("Integrity check: PASSED")
    print("Foreign key check: PASSED")
    print("Message preservation: PASSED")
    print()
    print("Migration candidate validated successfully.")
    print("Original database remains unchanged.")


if __name__ == "__main__":
    main()
