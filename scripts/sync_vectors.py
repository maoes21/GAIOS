
import sqlite3
import time

from contextlib import closing
from memory.database_safety import (
    MEMORY_APPLICATION_ID,
    get_schema_version,
    require_application_id,
    require_memory_schema,
    validate_database_paths,
)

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

    paths = validate_database_paths(settings)

    memory_path = paths[1]

    if not memory_path.is_file():

        raise ValueError(
            "Memory database does not exist. "
            "Initialize it through GAIOS first."
        )

    uri = memory_path.as_uri() + "?mode=ro"

    with closing(
        sqlite3.connect(uri, uri=True)
    ) as conn:

        if get_schema_version(conn) != 1:

            raise RuntimeError(
                "Unexpected memory database schema"
            )

        require_application_id(
            conn,
            MEMORY_APPLICATION_ID,
            allow_legacy=True,
        )

        require_memory_schema(conn)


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
