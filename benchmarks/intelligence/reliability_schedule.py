
"""Deterministic scheduling for generation reliability."""

from collections import Counter
from dataclasses import asdict, dataclass

from benchmarks.intelligence.reliability_dataset import (
    CASES,
    DATASET_VERSION,
    DATASET_SPLIT,
    dataset_fingerprint,
    validate_dataset,
    select_cases,
)

from benchmarks.intelligence.generation_reliability import (
    RELIABILITY_CANDIDATES,
)


SCHEDULE_VERSION = "1.0.0"

EXPECTED_DATASET_FINGERPRINT = (
    "9d1cf553b4e58b29bc2ab8c92f9005a76"
    "e519dcc95676830012a25872dbdd0cf"
)

CANDIDATE_IDS = ("G0", "G1", "G4")

FORMAL_REPETITIONS = 3

FORMAL_CASE_COUNT = 32

FORMAL_OBSERVATION_COUNT = 288


CANDIDATE_ORDERS = (
    ("G0", "G1", "G4"),
    ("G1", "G4", "G0"),
    ("G4", "G0", "G1"),
    ("G0", "G4", "G1"),
    ("G4", "G1", "G0"),
    ("G1", "G0", "G4"),
)


def validate_frozen_configuration() -> None:

    validate_dataset()

    if DATASET_VERSION != "1.0.0":

        raise ValueError("Dataset version mismatch")

    if DATASET_SPLIT != "development":

        raise ValueError("Dataset split mismatch")

    if len(CASES) != FORMAL_CASE_COUNT:

        raise ValueError("Dataset case count mismatch")

    if (
        dataset_fingerprint()
        != EXPECTED_DATASET_FINGERPRINT
    ):

        raise ValueError(
            "Frozen dataset fingerprint mismatch"
        )

    identifiers = tuple(
        candidate.identifier
        for candidate in RELIABILITY_CANDIDATES
    )

    if identifiers != CANDIDATE_IDS:

        raise ValueError(
            "Reliability candidate registry mismatch"
        )


@dataclass(frozen=True)
class ScheduledReliabilityRequest:

    observation_id: str
    block_id: str
    case_id: str
    candidate: str
    repetition: int
    position: int

    def to_dict(self) -> dict:

        return asdict(self)


def resolve_case_ids(case_ids=None) -> tuple[str, ...]:

    if case_ids is None:

        return tuple(
            case.identifier
            for case in CASES
        )

    if isinstance(case_ids, str):

        raise ValueError(
            "Case identifiers must be a collection"
        )

    identifiers = tuple(case_ids)

    if not identifiers:

        raise ValueError(
            "At least one case is required"
        )

    if len(set(identifiers)) != len(identifiers):

        raise ValueError(
            "Duplicate case identifiers"
        )

    cases = select_cases(identifiers)

    if len(cases) != len(identifiers):

        raise ValueError("Unknown case identifier")

    selected = {
        case.identifier
        for case in cases
    }

    if selected != set(identifiers):

        raise ValueError("Case selection mismatch")

    # Preserve canonical dataset order.

    return tuple(
        case.identifier
        for case in CASES
        if case.identifier in selected
    )


def build_schedule(
    case_ids=None,
    repetitions: int = FORMAL_REPETITIONS,
) -> tuple[ScheduledReliabilityRequest, ...]:

    validate_frozen_configuration()

    if type(repetitions) is not int or repetitions < 1:

        raise ValueError(
            "Repetitions must be a positive integer"
        )

    identifiers = resolve_case_ids(case_ids)

    requests = []

    for repetition in range(1, repetitions + 1):

        # Alternate case traversal to reduce
        # fixed case-order effects.

        ordered_cases = (
            identifiers
            if repetition % 2 == 1
            else tuple(reversed(identifiers))
        )

        for case_id in ordered_cases:

            canonical_index = identifiers.index(
                case_id
            )

            order_index = (
                canonical_index
                + 2 * (repetition - 1)
            ) % len(CANDIDATE_ORDERS)

            order = CANDIDATE_ORDERS[order_index]

            block_id = (
                f"R{repetition:02d}-{case_id}"
            )

            for position, candidate in enumerate(
                order,
                start=1,
            ):

                requests.append(
                    ScheduledReliabilityRequest(
                        observation_id=(
                            f"{block_id}-{candidate}"
                        ),
                        block_id=block_id,
                        case_id=case_id,
                        candidate=candidate,
                        repetition=repetition,
                        position=position,
                    )
                )

    schedule = tuple(requests)

    validate_schedule(
        schedule,
        case_ids=identifiers,
        repetitions=repetitions,
    )

    return schedule


def validate_schedule(
    schedule,
    case_ids=None,
    repetitions: int = FORMAL_REPETITIONS,
) -> None:

    if type(repetitions) is not int or repetitions < 1:

        raise ValueError("Invalid repetition count")

    identifiers = resolve_case_ids(case_ids)

    schedule = tuple(schedule)

    expected_count = (
        len(identifiers)
        * repetitions
        * len(CANDIDATE_IDS)
    )

    if len(schedule) != expected_count:

        raise ValueError("Schedule count mismatch")

    seen_ids = set()

    seen_keys = set()

    expected_blocks = [
        (repetition, case_id)
        for repetition in range(1, repetitions + 1)
        for case_id in (
            identifiers
            if repetition % 2 == 1
            else tuple(reversed(identifiers))
        )
    ]

    for index, (repetition, case_id) in enumerate(
        expected_blocks
    ):

        block = schedule[
            index * 3:index * 3 + 3
        ]

        order_index = (
            identifiers.index(case_id)
            + 2 * (repetition - 1)
        ) % len(CANDIDATE_ORDERS)

        expected_order = CANDIDATE_ORDERS[
            order_index
        ]

        for position, request in enumerate(
            block,
            start=1,
        ):

            if not isinstance(
                request,
                ScheduledReliabilityRequest,
            ):

                raise TypeError(
                    "Invalid scheduled request"
                )

            if (
                request.case_id != case_id
                or request.repetition != repetition
                or request.position != position
                or request.candidate
                != expected_order[position - 1]
            ):

                raise ValueError(
                    "Unexpected execution order"
                )

            block_id = (
                f"R{repetition:02d}-{case_id}"
            )

            if request.block_id != block_id:

                raise ValueError("Invalid block ID")

            expected_id = (
                f"{block_id}-{request.candidate}"
            )

            if request.observation_id != expected_id:

                raise ValueError(
                    "Invalid observation ID"
                )

            key = (
                request.case_id,
                request.candidate,
                request.repetition,
            )

            if (
                request.observation_id in seen_ids
                or key in seen_keys
            ):

                raise ValueError(
                    "Duplicate scheduled request"
                )

            seen_ids.add(request.observation_id)

            seen_keys.add(key)

    if (
        len(identifiers) == FORMAL_CASE_COUNT
        and repetitions == FORMAL_REPETITIONS
    ):

        if len(schedule) != FORMAL_OBSERVATION_COUNT:

            raise ValueError(
                "Formal observation count mismatch"
            )

        positions = Counter(
            (request.candidate, request.position)
            for request in schedule
        )

        for candidate in CANDIDATE_IDS:

            for position in range(1, 4):

                if positions[
                    candidate, position
                ] != 32:

                    raise ValueError(
                        "Formal position imbalance"
                    )

        orders = Counter(
            tuple(
                request.candidate
                for request in schedule[index:index + 3]
            )
            for index in range(0, len(schedule), 3)
        )

        if any(
            orders[order] != 16
            for order in CANDIDATE_ORDERS
        ):

            raise ValueError(
                "Formal order imbalance"
            )


def summarize_schedule(schedule) -> dict:

    schedule = tuple(schedule)

    positions = Counter(
        (request.candidate, request.position)
        for request in schedule
    )

    candidates = Counter(
        request.candidate
        for request in schedule
    )

    orders = Counter(
        tuple(
            request.candidate
            for request in schedule[index:index + 3]
        )
        for index in range(0, len(schedule), 3)
    )

    return {
        "schedule_version": SCHEDULE_VERSION,
        "observations": len(schedule),
        "blocks": len({
            request.block_id
            for request in schedule
        }),
        "cases": len({
            request.case_id
            for request in schedule
        }),
        "repetitions": len({
            request.repetition
            for request in schedule
        }),
        "candidate_counts": {
            candidate: candidates[candidate]
            for candidate in CANDIDATE_IDS
        },
        "position_counts": {
            candidate: {
                str(position): positions[
                    candidate, position
                ]
                for position in range(1, 4)
            }
            for candidate in CANDIDATE_IDS
        },
        "order_counts": {
            ",".join(order): orders[order]
            for order in CANDIDATE_ORDERS
        },
    }
