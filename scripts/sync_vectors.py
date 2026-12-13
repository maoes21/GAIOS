
import sqlite3
import time

from contextlib import closing
from itertools import combinations

from config.settings import load_settings
from core.embeddings import EmbeddingClient
from core.memory import MemoryManager
from core.model_identity import (
    get_embedding_model_identity,
)
from core.vector_sync import VectorSynchronizer
from memory.persistent import MemoryRepository
from memory.vectors import VectorRepository


def validate_paths(settings):
    paths = [
        settings.database_path.resolve(),
        settings.memory_database_path.resolve(),
        settings.vector_database_path.resolve(),
    ]

    if len(set(paths)) != len(paths):
        raise ValueError(
            "Conversation, memory and vector databases "
            "must use separate files"
        )

    for first, second in combinations(paths, 2):
        if (
            first.exists()
            and second.exists()
            and first.samefile(second)
        ):
            raise ValueError(
                "Database paths refer to the same file"
            )

    memory_path = paths[1]

    if not memory_path.is_file():
        raise ValueError(
            "Memory database does not exist. "
            "Initialize it through GAIOS first."
        )

    # Inspect the source without modifying it.
    uri = memory_path.as_uri() + "?mode=ro"

    with closing(
        sqlite3.connect(uri, uri=True)
    ) as conn:

        version = conn.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        tables = {
            row[0]
            for row in conn.execute("""
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                AND name NOT LIKE 'sqlite_%'
            """)
        }

        if version != 1 or tables != {"memories"}:
            raise RuntimeError(
                "Unexpected memory database schema"
            )


def main() -> int:
    try:
        settings = load_settings()

        validate_paths(settings)

        manager = MemoryManager(
            MemoryRepository(
                settings.memory_database_path
            )
        )

        repository = VectorRepository(
            settings.vector_database_path
        )

        client = EmbeddingClient(settings)

        synchronizer = VectorSynchronizer(
            manager,
            repository,
            client,
            identity_provider=lambda: (
                get_embedding_model_identity(settings)
            ),
        )

        print("GAIOS — Vector Synchronization")
        print(
            f"Memory database: "
            f"{settings.memory_database_path}"
        )
        print(
            f"Vector database: "
            f"{settings.vector_database_path}"
        )
        print(
            f"Embedding model: "
            f"{settings.embedding_model}"
        )

        started = time.perf_counter()

        result = synchronizer.synchronize()

        elapsed = time.perf_counter() - started

        print()
        print(f"Total vectors: {result.total}")
        print(f"Generated: {result.generated}")
        print(f"Reused: {result.reused}")
        print(f"Removed: {result.removed}")
        print(f"Dimensions: {result.dimensions}")
        print(f"Elapsed: {elapsed:.3f}s")

        return 0

    except (
        RuntimeError,
        ValueError,
        OSError,
        sqlite3.Error,
    ) as exc:

        print(f"Synchronization failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
