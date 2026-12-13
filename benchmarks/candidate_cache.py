
import time

from dataclasses import dataclass

from core.retrieval import (
    MemoryRetriever,
    RetrievalPolicy,
)

from core.semantic_retrieval import (
    SemanticRetriever,
    SemanticRetrievalPolicy,
)

from core.vector_sync import memory_fingerprint


@dataclass(frozen=True)
class CandidateScore:
    key: str
    lexical_score: int = 0
    semantic_score: float | None = None


@dataclass(frozen=True)
class CachedQuery:
    query_id: str
    query: str
    group: str
    split: str
    expected: tuple[str, ...]
    candidates: tuple[CandidateScore, ...]
    elapsed_seconds: float


def memory_snapshot(manager) -> dict:

    return {
        memory["id"]: memory_fingerprint(memory)
        for memory in manager.list_memories()
    }


class CandidateCacheBuilder:

    def __init__(self, synchronizer):

        self.synchronizer = synchronizer

        self.manager = (
            synchronizer.memory_manager
        )

    def build(
        self,
        queries: list[dict],
    ) -> list[CachedQuery]:

        if not queries:
            raise ValueError(
                "At least one query is required"
            )

        if len({
            query["id"] for query in queries
        }) != len(queries):
            raise ValueError(
                "Duplicate query IDs"
            )

        snapshot = memory_snapshot(
            self.manager
        )

        if not snapshot:
            raise ValueError(
                "Candidate cache requires memories"
            )

        identity_provider = (
            self.synchronizer.identity_provider
        )

        model_identity = identity_provider()

        self.synchronizer.synchronize()

        lexical = MemoryRetriever(
            self.manager,
            RetrievalPolicy(
                max_memories=len(snapshot),
                min_score=1,
            ),
        )

        semantic = SemanticRetriever(
            self.synchronizer,
            SemanticRetrievalPolicy(
                max_memories=len(snapshot),
                min_similarity=0.0,
            ),
        )

        cached = []

        for query in queries:

            started = time.perf_counter()

            lexical_results = lexical.retrieve(
                query["query"]
            )

            semantic_results = semantic.retrieve(
                query["query"]
            )

            candidates = {}

            for memory in lexical_results:

                candidates[memory["key"]] = {
                    "lexical_score": memory[
                        "relevance_score"
                    ],
                    "semantic_score": None,
                }

            for memory in semantic_results:

                candidate = candidates.setdefault(
                    memory["key"],
                    {
                        "lexical_score": 0,
                        "semantic_score": None,
                    },
                )

                candidate["semantic_score"] = (
                    memory["semantic_score"]
                )

            if (
                memory_snapshot(self.manager)
                != snapshot
            ):
                raise RuntimeError(
                    "Memories changed while "
                    "building candidate cache"
                )

            elapsed = (
                time.perf_counter() - started
            )

            cached.append(
                CachedQuery(
                    query_id=query["id"],
                    query=query["query"],
                    group=query["group"],
                    split=query["split"],
                    expected=tuple(
                        query["expected"]
                    ),
                    candidates=tuple(
                        CandidateScore(
                            key=key,
                            **scores,
                        )
                        for key, scores
                        in sorted(
                            candidates.items()
                        )
                    ),
                    elapsed_seconds=elapsed,
                )
            )

        if identity_provider() != model_identity:
            raise RuntimeError(
                "Embedding model changed "
                "while building candidate cache"
            )

        return cached
