
import math

from dataclasses import dataclass

from benchmarks.candidate_cache import CandidateScore


ALGORITHMS = frozenset({
    "standard_rrf",
    "weighted_rrf",
    "score_aware_rrf",
})


@dataclass(frozen=True)
class ExperimentalRankingPolicy:

    algorithm: str = "standard_rrf"

    semantic_threshold: float = 0.63

    lexical_weight: float = 1.0

    semantic_weight: float = 1.0

    rank_constant: int = 10

    lexical_limit: int = 10

    semantic_limit: int = 10

    max_memories: int = 5

    lexical_saturation: float = 5.0

    def __post_init__(self):

        if self.algorithm not in ALGORITHMS:
            raise ValueError(
                "Unknown ranking algorithm"
            )

        if (
            not math.isfinite(
                self.semantic_threshold
            )
            or not 0 <= self.semantic_threshold <= 1
        ):
            raise ValueError(
                "Invalid semantic threshold"
            )

        for value in (
            self.lexical_weight,
            self.semantic_weight,
            self.lexical_saturation,
        ):
            if (
                not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    "Weights and saturation "
                    "must be finite and positive"
                )

        for value in (
            self.rank_constant,
            self.lexical_limit,
            self.semantic_limit,
            self.max_memories,
        ):
            if (
                type(value) is not int
                or value <= 0
            ):
                raise ValueError(
                    "Ranking limits must be "
                    "positive integers"
                )

        if (
            self.algorithm == "standard_rrf"
            and (
                self.lexical_weight != 1.0
                or self.semantic_weight != 1.0
            )
        ):
            raise ValueError(
                "Standard RRF requires unit weights"
            )


def rank_candidates(
    candidates: tuple[CandidateScore, ...],
    policy: ExperimentalRankingPolicy,
) -> list[dict]:

    if len({
        candidate.key for candidate in candidates
    }) != len(candidates):
        raise ValueError(
            "Duplicate candidate keys"
        )

    for candidate in candidates:

        if (
            type(candidate.lexical_score) is not int
            or candidate.lexical_score < 0
        ):
            raise ValueError(
                "Invalid lexical score"
            )

        similarity = candidate.semantic_score

        if similarity is not None:

            if (
                not math.isfinite(similarity)
                or not -1 <= similarity <= 1
            ):
                raise ValueError(
                    "Invalid semantic score"
                )

    lexical = sorted(
        (
            candidate
            for candidate in candidates
            if candidate.lexical_score >= 1
        ),
        key=lambda candidate: (
            -candidate.lexical_score,
            candidate.key,
        ),
    )[:policy.lexical_limit]

    semantic = sorted(
        (
            candidate
            for candidate in candidates
            if (
                candidate.semantic_score
                is not None
                and candidate.semantic_score
                >= policy.semantic_threshold
            )
        ),
        key=lambda candidate: (
            -candidate.semantic_score,
            candidate.key,
        ),
    )[:policy.semantic_limit]

    evidence = {}

    for rank, candidate in enumerate(
        lexical,
        start=1,
    ):

        factor = 1.0

        if policy.algorithm == "score_aware_rrf":

            factor = (
                candidate.lexical_score
                / (
                    candidate.lexical_score
                    + policy.lexical_saturation
                )
            )

        contribution = (
            policy.lexical_weight
            * factor
            / (policy.rank_constant + rank)
        )

        evidence.setdefault(
            candidate.key,
            {},
        )["lexical"] = {
            "rank": rank,
            "score": candidate.lexical_score,
            "contribution": contribution,
        }

    for rank, candidate in enumerate(
        semantic,
        start=1,
    ):

        factor = 1.0

        if policy.algorithm == "score_aware_rrf":
            factor = candidate.semantic_score

        contribution = (
            policy.semantic_weight
            * factor
            / (policy.rank_constant + rank)
        )

        evidence.setdefault(
            candidate.key,
            {},
        )["semantic"] = {
            "rank": rank,
            "score": candidate.semantic_score,
            "contribution": contribution,
        }

    results = []

    for key, methods in evidence.items():

        lexical_evidence = methods.get(
            "lexical"
        )

        semantic_evidence = methods.get(
            "semantic"
        )

        score = math.fsum(
            method["contribution"]
            for method in methods.values()
        )

        results.append({
            "key": key,

            "hybrid_score": score,

            "lexical_score": (
                lexical_evidence["score"]
                if lexical_evidence is not None
                else None
            ),

            "semantic_score": (
                semantic_evidence["score"]
                if semantic_evidence is not None
                else None
            ),

            "lexical_rank": (
                lexical_evidence["rank"]
                if lexical_evidence is not None
                else None
            ),

            "semantic_rank": (
                semantic_evidence["rank"]
                if semantic_evidence is not None
                else None
            ),

            "retrieval_methods": list(methods),

            "contributions": {
                method: values["contribution"]
                for method, values
                in methods.items()
            },
        })

    results.sort(
        key=lambda result: (
            -result["hybrid_score"],
            result["key"],
        )
    )

    return results[:policy.max_memories]
