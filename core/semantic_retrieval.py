
import math

from dataclasses import dataclass

from core.embeddings import EmbeddingError
from core.retrieval import MemoryRetriever
from core.similarity import cosine_similarity
from core.vector_sync import VectorSynchronizer


@dataclass(frozen=True)
class SemanticDiscoveryPolicy:
    """
    Controls the size of the semantic candidate pool.

    Discovery does not apply a minimum similarity
    threshold. Discovered candidates are not necessarily
    relevant or sufficient evidence.
    """

    max_candidates: int = 20

    def __post_init__(self):

        if type(self.max_candidates) is not int:

            raise TypeError(
                "Maximum candidates must be an integer"
            )

        if self.max_candidates <= 0:

            raise ValueError(
                "Maximum candidates must be positive"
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

    def discover(
        self,
        query: str,
        policy: SemanticDiscoveryPolicy | None = None,
    ) -> list[dict]:
        """
        Discover ranked semantic candidates without
        applying an acceptance threshold.

        Candidates are snapshots of authoritative
        memory records at discovery time.

        A candidate's presence in this result does not
        establish relevance, factual correctness,
        evidence sufficiency or authorization.
        """

        if policy is None:

            policy = SemanticDiscoveryPolicy()

        if not isinstance(
            policy,
            SemanticDiscoveryPolicy,
        ):

            raise TypeError(
                "Expected SemanticDiscoveryPolicy"
            )

        ranked = self._rank_candidates(query)

        return ranked[:policy.max_candidates]

    def _rank_candidates(
        self,
        query: str,
    ) -> list[dict]:
        """
        Calculate and rank valid semantic candidates.

        This method deliberately performs no acceptance
        filtering.
        """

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
                self.synchronizer.fingerprint(memory)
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

        return ranked

    def accept_candidates(
        self,
        candidates: list[dict],
        policy: SemanticRetrievalPolicy | None = None,
    ) -> list[dict]:
        """
        Apply threshold-based acceptance to an existing
        candidate pool without performing inference,
        embedding or database operations.

        This operation assumes candidates originate
        from a trusted internal discovery operation.

        It does not revalidate candidate freshness.
        """

        if policy is None:

            policy = self.policy

        if not isinstance(
            policy,
            SemanticRetrievalPolicy,
        ):

            raise TypeError(
                "Expected SemanticRetrievalPolicy"
            )

        accepted = [
            dict(candidate)
            for candidate in candidates
            if (
                candidate["semantic_score"]
                >= policy.min_similarity
            )
        ]

        accepted.sort(
            key=lambda memory: (
                -memory["semantic_score"],
                memory["key"],
            )
        )

        return accepted[:policy.max_memories]

    def retrieve(
        self,
        query: str,
    ) -> list[dict]:
        """
        Preserve the existing production retrieval
        behavior by discovering and accepting candidates
        using the configured production policy.
        """

        candidates = self.discover(
            query,
            SemanticDiscoveryPolicy(
                max_candidates=self.policy.max_memories
            ),
        )

        return self.accept_candidates(candidates)
