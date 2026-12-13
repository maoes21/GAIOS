
import math

from dataclasses import dataclass

from core.embeddings import EmbeddingError
from core.retrieval import MemoryRetriever
from core.similarity import cosine_similarity
from core.vector_sync import (
    VectorSynchronizer,
    memory_fingerprint,
)


@dataclass(frozen=True)
class SemanticRetrievalPolicy:
    max_memories: int = 10
    min_similarity: float = 0.63

    def __post_init__(self):
        if self.max_memories <= 0:
            raise ValueError(
                "Maximum memories must be positive"
            )

        if (
            not math.isfinite(self.min_similarity)
            or not 0 <= self.min_similarity <= 1
        ):
            raise ValueError(
                "Minimum similarity must be "
                "between 0 and 1"
            )


class SemanticRetriever:

    def __init__(
        self,
        synchronizer: VectorSynchronizer,
        policy: SemanticRetrievalPolicy | None = None,
    ):
        self.synchronizer = synchronizer

        self.manager = (
            synchronizer.memory_manager
        )

        self.repository = (
            synchronizer.vector_repository
        )

        self.client = (
            synchronizer.embedding_client
        )

        self.identity_provider = (
            synchronizer.identity_provider
        )

        self.policy = (
            policy or SemanticRetrievalPolicy()
        )

    def retrieve(
        self,
        query: str,
    ) -> list[dict]:

        query = query.strip()

        if not query:
            return []

        if not MemoryRetriever.tokenize(query):
            return []

        if not self.manager.list_memories():
            return []

        self.synchronizer.synchronize()

        identity = self.identity_provider()

        records = self.repository.list_vectors()

        if not records:
            return []

        if any(
            record.model_identity != identity
            for record in records
        ):
            raise EmbeddingError(
                "Incompatible vector model identity"
            )

        query_vector = self.client.embed_query(
            query
        )

        if self.identity_provider() != identity:
            raise EmbeddingError(
                "Embedding model changed "
                "during retrieval"
            )

        memories = {
            memory["id"]: memory
            for memory in
            self.manager.list_memories()
        }

        ranked = []

        for record in records:

            memory = memories.get(
                record.memory_id
            )

            if memory is None:
                continue

            if (
                memory_fingerprint(memory)
                != record.fingerprint
            ):
                continue

            if (
                len(query_vector)
                != record.dimensions
            ):
                raise EmbeddingError(
                    "Query and stored vector "
                    "dimensions do not match"
                )

            similarity = cosine_similarity(
                query_vector,
                record.vector,
            )

            if (
                similarity
                >= self.policy.min_similarity
            ):
                ranked.append({
                    **memory,
                    "semantic_score": similarity,
                })

        ranked.sort(
            key=lambda memory: (
                -memory["semantic_score"],
                memory["key"],
            )
        )

        return ranked[
            :self.policy.max_memories
        ]
