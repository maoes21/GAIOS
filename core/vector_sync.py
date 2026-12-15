
from collections.abc import Callable
from dataclasses import dataclass

from core.embeddings import (
    EmbeddingClient,
    EmbeddingError,
)

from core.memory import MemoryManager

from core.memory_representation import (
    MemoryRepresentation,
    PRODUCTION_REPRESENTATION,
    PRODUCTION_REPRESENTATION_VERSION,
)

from memory.vectors import (
    VectorRecord,
    VectorRepository,
)


DOCUMENT_FORMAT_VERSION = (
    PRODUCTION_REPRESENTATION_VERSION
)


def memory_document(memory: dict) -> str:

    return PRODUCTION_REPRESENTATION.render(
        memory
    )


def memory_fingerprint(memory: dict) -> str:

    return PRODUCTION_REPRESENTATION.fingerprint(
        memory
    )


@dataclass(frozen=True)
class SyncResult:

    total: int
    generated: int
    reused: int
    removed: int
    dimensions: int | None


class VectorSynchronizer:

    def __init__(
        self,
        memory_manager: MemoryManager,
        vector_repository: VectorRepository,
        embedding_client: EmbeddingClient,
        identity_provider: Callable[[], str],
        batch_size: int = 16,
        *,
        representation: MemoryRepresentation = (
            PRODUCTION_REPRESENTATION
        ),
    ):

        if batch_size <= 0:

            raise ValueError(
                "Batch size must be positive"
            )

        if not isinstance(
            representation,
            MemoryRepresentation,
        ):

            raise TypeError(
                "Invalid memory representation"
            )

        self.memory_manager = memory_manager
        self.vector_repository = vector_repository
        self.embedding_client = embedding_client
        self.identity_provider = identity_provider
        self.batch_size = batch_size

        self._representation = representation

    @property
    def representation(self) -> MemoryRepresentation:

        return self._representation

    def fingerprint(self, memory: dict) -> str:

        return self.representation.fingerprint(
            memory
        )

    def _snapshot(self, memories: list[dict]) -> dict:

        return {
            memory["id"]: self.fingerprint(memory)
            for memory in memories
        }

    def synchronize(self) -> SyncResult:

        memories = self.memory_manager.list_memories()

        snapshot = self._snapshot(memories)

        existing = {
            record.memory_id: record
            for record in
            self.vector_repository.list_vectors()
        }

        removed = len(
            set(existing) - set(snapshot)
        )

        if not memories:

            if existing:

                self.vector_repository.replace_all([])

            return SyncResult(
                total=0,
                generated=0,
                reused=0,
                removed=removed,
                dimensions=None,
            )

        model_identity = self.identity_provider()

        records = []
        pending = []

        for memory in memories:

            memory_id = memory["id"]

            fingerprint = snapshot[memory_id]

            previous = existing.get(memory_id)

            if (
                previous is not None
                and previous.fingerprint == fingerprint
                and previous.model_identity
                == model_identity
            ):

                records.append(previous)

            else:

                pending.append(memory)

        reused = len(records)

        for start in range(
            0,
            len(pending),
            self.batch_size,
        ):

            batch = pending[
                start:start + self.batch_size
            ]

            vectors = (
                self.embedding_client.embed_documents(
                    [
                        self.representation.render(memory)
                        for memory in batch
                    ]
                )
            )

            if len(vectors) != len(batch):

                raise EmbeddingError(
                    "Unexpected embedding batch size"
                )

            for memory, vector in zip(batch, vectors):

                records.append(
                    VectorRecord(
                        memory_id=memory["id"],
                        fingerprint=snapshot[memory["id"]],
                        model_identity=model_identity,
                        vector=vector,
                    )
                )

        dimensions = {
            record.dimensions
            for record in records
        }

        if len(dimensions) != 1:

            raise EmbeddingError(
                "Inconsistent synchronized dimensions"
            )

        if self.identity_provider() != model_identity:

            raise EmbeddingError(
                "Embedding model changed during "
                "synchronization"
            )

        current_snapshot = self._snapshot(
            self.memory_manager.list_memories()
        )

        if current_snapshot != snapshot:

            raise RuntimeError(
                "Memories changed during synchronization. "
                "Run synchronization again."
            )

        if pending or removed:

            self.vector_repository.replace_all(
                records
            )

        return SyncResult(
            total=len(records),
            generated=len(pending),
            reused=reused,
            removed=removed,
            dimensions=next(iter(dimensions)),
        )
