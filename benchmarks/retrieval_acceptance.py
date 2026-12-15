
import math

from dataclasses import asdict, dataclass
from numbers import Real


ACCEPTANCE_VERSION = "1.0.0"

STRATEGIES = frozenset({
    "absolute",
    "relative_margin",
    "conditional_recovery",
    "lexical_corroboration",
})


def validate_number(
    value,
    name,
    minimum,
    maximum,
):

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
    ):

        raise TypeError(
            f"{name} must be numeric"
        )

    if (
        not math.isfinite(value)
        or not minimum <= value <= maximum
    ):

        raise ValueError(
            f"Invalid {name}"
        )


@dataclass(frozen=True)
class AcceptancePolicy:

    identifier: str
    strategy: str
    threshold: float = 0.63
    recovery_floor: float = 0.60
    minimum_margin: float = 0.05
    max_memories: int = 10

    def __post_init__(self):

        if (
            not isinstance(self.identifier, str)
            or not self.identifier.strip()
        ):

            raise ValueError(
                "Policy identifier is required"
            )

        if self.strategy not in STRATEGIES:

            raise ValueError(
                "Unknown acceptance strategy"
            )

        validate_number(
            self.threshold,
            "threshold",
            0.0,
            1.0,
        )

        validate_number(
            self.recovery_floor,
            "recovery floor",
            0.0,
            1.0,
        )

        validate_number(
            self.minimum_margin,
            "minimum margin",
            0.0,
            2.0,
        )

        if (
            self.recovery_floor
            > self.threshold
        ):

            raise ValueError(
                "Recovery floor exceeds threshold"
            )

        if type(self.max_memories) is not int:

            raise TypeError(
                "Maximum memories must be an integer"
            )

        if self.max_memories <= 0:

            raise ValueError(
                "Maximum memories must be positive"
            )

    def to_dict(self):

        return {
            "version": ACCEPTANCE_VERSION,
            **asdict(self),
        }


POLICIES = (
    AcceptancePolicy(
        identifier="A0",
        strategy="absolute",
    ),
    AcceptancePolicy(
        identifier="A1",
        strategy="absolute",
        threshold=0.60,
    ),
    AcceptancePolicy(
        identifier="A2",
        strategy="relative_margin",
        recovery_floor=0.55,
    ),
    AcceptancePolicy(
        identifier="A3",
        strategy="conditional_recovery",
    ),
    AcceptancePolicy(
        identifier="A4",
        strategy="lexical_corroboration",
    ),
)


def get_policy(identifier):

    for policy in POLICIES:

        if policy.identifier == identifier:

            return policy

    raise ValueError(
        "Unknown acceptance policy"
    )


def normalize_candidates(candidates):

    ranked = []

    seen_keys = set()

    for candidate in candidates:

        if not isinstance(candidate, dict):

            raise TypeError(
                "Candidate must be a dictionary"
            )

        key = candidate.get("key")

        if (
            not isinstance(key, str)
            or not key.strip()
        ):

            raise ValueError(
                "Candidate key is required"
            )

        if key in seen_keys:

            raise ValueError(
                "Duplicate candidate key"
            )

        score = candidate.get(
            "semantic_score"
        )

        validate_number(
            score,
            "semantic score",
            -1.0,
            1.0,
        )

        seen_keys.add(key)

        ranked.append(
            dict(candidate)
        )

    ranked.sort(
        key=lambda candidate: (
            -candidate["semantic_score"],
            candidate["key"],
        )
    )

    return ranked


def normalize_lexical_keys(results):

    keys = set()

    for result in results:

        if not isinstance(result, dict):

            raise TypeError(
                "Lexical result must be a dictionary"
            )

        key = result.get("key")

        if (
            not isinstance(key, str)
            or not key.strip()
        ):

            raise ValueError(
                "Lexical result key is required"
            )

        score = result.get(
            "relevance_score"
        )

        if (
            isinstance(score, bool)
            or not isinstance(score, Real)
        ):

            raise TypeError(
                "Lexical score must be numeric"
            )

        if not math.isfinite(score):

            raise ValueError(
                "Invalid lexical score"
            )

        if score > 0:

            keys.add(key)

    return keys


@dataclass(frozen=True)
class CandidateDecision:

    key: str
    semantic_rank: int
    semantic_score: float
    lexical_corroborated: bool
    accepted: bool
    reason: str

    def to_dict(self):

        return asdict(self)


@dataclass(frozen=True)
class AcceptanceResult:

    policy: AcceptancePolicy
    candidates: tuple[dict, ...]
    decisions: tuple[CandidateDecision, ...]
    top_margin: float | None

    @property
    def accepted_keys(self):

        return [
            candidate["key"]
            for candidate in self.candidates
        ]

    def to_dict(self):

        return {
            "policy": self.policy.to_dict(),
            "top_margin": self.top_margin,
            "discovered_count": len(
                self.decisions
            ),
            "accepted_count": len(
                self.candidates
            ),
            "accepted_keys": self.accepted_keys,
            "decisions": [
                decision.to_dict()
                for decision in self.decisions
            ],
        }


def evaluate_candidate(
    policy,
    rank,
    score,
    top_margin,
    lexical_corroborated,
):

    absolute_pass = (
        score >= policy.threshold
    )

    recovery_pass = (
        score >= policy.recovery_floor
    )

    margin_pass = (
        top_margin is not None
        and top_margin >= policy.minimum_margin
    )

    if policy.strategy == "absolute":

        if absolute_pass:

            return True, "absolute_threshold"

        return False, "below_threshold"

    if policy.strategy == "relative_margin":

        if rank != 1:

            return False, "not_top_candidate"

        if not recovery_pass:

            return False, "below_recovery_floor"

        if top_margin is None:

            return False, "margin_unavailable"

        if not margin_pass:

            return False, "insufficient_margin"

        return True, "relative_margin"

    if absolute_pass:

        return True, "absolute_threshold"

    if not recovery_pass:

        return False, "below_recovery_floor"

    if policy.strategy == "conditional_recovery":

        if rank != 1:

            return False, "not_top_candidate"

        if top_margin is None:

            return False, "margin_unavailable"

        if not margin_pass:

            return False, "insufficient_margin"

        return True, "conditional_recovery"

    if policy.strategy == "lexical_corroboration":

        if lexical_corroborated:

            return True, "lexical_corroboration"

        return False, "no_lexical_corroboration"

    raise ValueError(
        "Unsupported acceptance strategy"
    )


def evaluate_acceptance(
    candidates,
    policy,
    lexical_results=(),
):
    """
    Evaluate a temporary semantic candidate pool.

    This operation performs no database access,
    embedding requests or generative inference.

    Acceptance represents a retrieval decision,
    not factual confidence or evidence sufficiency.
    """

    if not isinstance(
        policy,
        AcceptancePolicy,
    ):

        raise TypeError(
            "Expected AcceptancePolicy"
        )

    ranked = normalize_candidates(
        candidates
    )

    lexical_keys = normalize_lexical_keys(
        lexical_results
    )

    top_margin = None

    if len(ranked) >= 2:

        top_margin = (
            ranked[0]["semantic_score"]
            - ranked[1]["semantic_score"]
        )

    accepted = []

    decisions = []

    for rank, candidate in enumerate(
        ranked,
        start=1,
    ):

        key = candidate["key"]

        score = candidate["semantic_score"]

        corroborated = key in lexical_keys

        passed, reason = evaluate_candidate(
            policy,
            rank,
            score,
            top_margin,
            corroborated,
        )

        if (
            passed
            and len(accepted)
            >= policy.max_memories
        ):

            passed = False

            reason = "result_limit"

        if passed:

            accepted.append(
                dict(candidate)
            )

        decisions.append(
            CandidateDecision(
                key=key,
                semantic_rank=rank,
                semantic_score=score,
                lexical_corroborated=corroborated,
                accepted=passed,
                reason=reason,
            )
        )

    return AcceptanceResult(
        policy=policy,
        candidates=tuple(accepted),
        decisions=tuple(decisions),
        top_margin=top_margin,
    )
