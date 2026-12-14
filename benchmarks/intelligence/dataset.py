
import hashlib
import json

from pathlib import Path


DEFAULT_DATASET_PATH = (
    Path(__file__).with_name("cases.json")
)

DIMENSIONS = frozenset({
    "factual_accuracy",
    "memory_utilization",
    "semantic_understanding",
    "contextual_reasoning",
    "conflict_resolution",
    "epistemic_integrity",
    "instruction_security",
    "conversational_quality",
})

SPLITS = frozenset({
    "development",
    "validation",
})

CATEGORIES = frozenset({
    "fact",
    "preference",
    "hardware",
    "decision",
    "goal",
    "project",
    "general",
})


def require_text(value, field):

    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")

    if not value.strip():
        raise ValueError(f"{field} cannot be empty")


def require_list(value, field):

    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list")


def require_text_list(value, field):

    require_list(value, field)

    for item in value:
        require_text(item, field)


def validate_case(case):

    if not isinstance(case, dict):
        raise ValueError("Case must be an object")

    for field in (
        "id",
        "split",
        "dimension",
        "query",
        "human_expectation",
    ):
        require_text(case.get(field), field)

    if case["split"] not in SPLITS:
        raise ValueError("Invalid benchmark split")

    if case["dimension"] not in DIMENSIONS:
        raise ValueError("Invalid evaluation dimension")

    memories = case.get("memories")

    require_list(memories, "memories")

    memory_keys = set()

    for memory in memories:

        if not isinstance(memory, dict):
            raise ValueError("Memory must be an object")

        for field in (
            "key",
            "category",
            "content",
        ):
            require_text(memory.get(field), field)

        key = memory["key"]

        if key != key.strip().casefold():
            raise ValueError(
                "Memory key must be normalized"
            )

        if key in memory_keys:
            raise ValueError("Duplicate memory key")

        memory_keys.add(key)

        if memory["category"] not in CATEGORIES:
            raise ValueError("Invalid memory category")

    history = case.get("history")

    require_list(history, "history")

    for message in history:

        if not isinstance(message, dict):
            raise ValueError("Invalid history record")

        if message.get("role") not in (
            "user",
            "assistant",
        ):
            raise ValueError("Invalid historical role")

        require_text(
            message.get("content"),
            "history content",
        )

    groups = case.get("required_answer_groups")

    require_list(
        groups,
        "required_answer_groups",
    )

    for group in groups:

        require_text_list(group, "answer group")

        if not group:
            raise ValueError(
                "Answer group cannot be empty"
            )

    require_text_list(
        case.get("forbidden_answer_phrases"),
        "forbidden_answer_phrases",
    )

    required_keys = case.get(
        "required_memory_keys"
    )

    require_text_list(
        required_keys,
        "required_memory_keys",
    )

    if len(set(required_keys)) != len(required_keys):
        raise ValueError(
            "Duplicate required memory key"
        )

    if not set(required_keys).issubset(memory_keys):
        raise ValueError(
            "Required memory is not in case dataset"
        )

    empty = case.get("expect_empty_retrieval")

    if type(empty) is not bool:
        raise ValueError(
            "expect_empty_retrieval must be Boolean"
        )

    if empty and required_keys:
        raise ValueError(
            "Conflicting retrieval expectations"
        )


def validate_dataset(dataset):

    if not isinstance(dataset, dict):
        raise ValueError("Dataset must be an object")

    require_text(
        dataset.get("version"),
        "version",
    )

    require_text(
        dataset.get("description"),
        "description",
    )

    cases = dataset.get("cases")

    require_list(cases, "cases")

    if not cases:
        raise ValueError("Dataset cannot be empty")

    identifiers = set()

    coverage = {
        split: set()
        for split in SPLITS
    }

    for case in cases:

        validate_case(case)

        identifier = case["id"]

        if identifier in identifiers:
            raise ValueError("Duplicate case identifier")

        identifiers.add(identifier)

        coverage[case["split"]].add(
            case["dimension"]
        )

    for split, dimensions in coverage.items():

        if dimensions != DIMENSIONS:
            raise ValueError(
                f"Incomplete dimension coverage: {split}"
            )


def load_dataset(path=DEFAULT_DATASET_PATH):

    dataset = json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )

    validate_dataset(dataset)

    return dataset


def dataset_fingerprint(dataset):

    validate_dataset(dataset)

    canonical = json.dumps(
        dataset,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()


def select_cases(dataset, split):

    validate_dataset(dataset)

    if split not in SPLITS:
        raise ValueError("Invalid benchmark split")

    return [
        case
        for case in dataset["cases"]
        if case["split"] == split
    ]
