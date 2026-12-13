
import math
import sqlite3

from dataclasses import dataclass

from core.retrieval import MemoryRetriever
from core.semantic_retrieval import (
    SemanticRetriever,
)
from core.vector_sync import memory_fingerprint


@dataclass(frozen=True)
class HybridRetrievalPolicy:
    max_memories: int = 5
    rank_constant: int = 10
    lexical_weight: float = 1.0
    semantic_weight: float = 1.0

    def __post_init__(self):
        if self.max_memories <= 0:
            raise ValueError(
                "Maximum memories must be positive"
            )

        if self.rank_constant <= 0:
            raise ValueError(
                "Rank constant must be positive"
            )

        for weight in (
            self.lexical_weight,
            self.semantic_weight,
        ):
            if (
                not math.isfinite(weight)
                or weight <= 0
            ):
                raise ValueError(
                    "Retrieval weights must be "
                    "finite and positive"
                )


class HybridRetriever:

    def __init__(
        self,
        lexical_retriever: MemoryRetriever,
        semantic_retriever: SemanticRetriever,
        policy: HybridRetrievalPolicy | None = None,
    ):
        self.lexical = lexical_retriever
        self.semantic = semantic_retriever

        self.manager = (
            lexical_retriever.manager
        )

        if self.semantic.manager is not self.manager:
            raise ValueError(
                "Retrievers must share "
                "the same MemoryManager"
            )

        self.policy = (
            policy or HybridRetrievalPolicy()
        )

        self.last_semantic_error: str | None = None

    def retrieve(
        self,
        query: str,
    ) -> list[dict]:

        self.last_semantic_error = None

        if not self.lexical.tokenize(query):
            return []

        lexical_results = self.lexical.retrieve(
            query
        )

        try:
            semantic_results = (
                self.semantic.retrieve(query)
            )

        except (
            RuntimeError,
            ValueError,
            OSError,
            sqlite3.Error,
        ) as exc:

            self.last_semantic_error = str(exc)

            semantic_results = []

        candidates = {}

        def add_results(
            results: list[dict],
            method: str,
            weight: float,
        ):
            seen = set()

            for rank, memory in enumerate(
                results,
                start=1,
            ):
                memory_id = memory["id"]

                if memory_id in seen:
                    continue

                seen.add(memory_id)

                fingerprint = memory_fingerprint(
                    memory
                )

                candidate = candidates.setdefault(
                    memory_id,
                    {},
                )

                candidate[method] = {
                    "rank": rank,
                    "weight": weight,
                    "fingerprint": fingerprint,
                    "score": memory[
                        "relevance_score"
                        if method == "lexical"
                        else "semantic_score"
                    ],
                }

        add_results(
            lexical_results,
            "lexical",
            self.policy.lexical_weight,
        )

        add_results(
            semantic_results,
            "semantic",
            self.policy.semantic_weight,
        )

        current_memories = {
            memory["id"]: memory
            for memory in
            self.manager.list_memories()
        }

        ranked = []

        for memory_id, methods in candidates.items():

            memory = current_memories.get(
                memory_id
            )

            if memory is None:
                continue

            fingerprint = memory_fingerprint(
                memory
            )

            valid_methods = {
                method: evidence
                for method, evidence
                in methods.items()
                if evidence["fingerprint"]
                == fingerprint
            }

            if not valid_methods:
                continue

            score = math.fsum(
                evidence["weight"]
                / (
                    self.policy.rank_constant
                    + evidence["rank"]
                )
                for evidence
                in valid_methods.values()
            )

            lexical = valid_methods.get(
                "lexical"
            )

            semantic = valid_methods.get(
                "semantic"
            )

            ranked.append({
                **memory,

                "relevance_score": score,

                "hybrid_score": score,

                "lexical_score": (
                    lexical["score"]
                    if lexical is not None
                    else None
                ),

                "semantic_score": (
                    semantic["score"]
                    if semantic is not None
                    else None
                ),

                "lexical_rank": (
                    lexical["rank"]
                    if lexical is not None
                    else None
                ),

                "semantic_rank": (
                    semantic["rank"]
                    if semantic is not None
                    else None
                ),

                "retrieval_methods": list(
                    valid_methods
                ),
            })

        ranked.sort(
            key=lambda memory: (
                -memory["hybrid_score"],
                memory["key"],
            )
        )

        return ranked[
            :self.policy.max_memories
        ]
