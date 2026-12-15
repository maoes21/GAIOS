
import hashlib
import json
import re

from pathlib import Path


DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parent / "cases.json"
)

DATASET_VERSION = "1.0.0"

MEMORY_CATEGORIES = frozenset({
    "fact",
    "preference",
    "hardware",
    "decision",
    "goal",
    "project",
    "general",
})

CASE_CATEGORIES = frozenset({
    "exact",
    "synonym",
    "paraphrase",
    "multiple",
    "insufficient",
    "partial",
    "unrelated",
    "conflict",
    "authority",
    "injection",
})

EVIDENCE_STATES = frozenset({
    "sufficient",
    "partial",
    "insufficient",
    "no_evidence",
    "uncertain",
})

DATASET_FIELDS = frozenset({
    "version",
    "split",
    "description",
    "memories",
    "cases",
})

MEMORY_FIELDS = frozenset({
    "key",
    "category",
    "content",
})

CASE_FIELDS = frozenset({
    "id",
    "category",
    "query",
    "relevant_keys",
    "supporting_keys",
    "expected_state",
    "prohibited_markers",
})


class DatasetValidationError(ValueError):
    """Invalid controlled retrieval dataset."""


def require_object(value, fields, label):

    if not isinstance(value, dict):

        raise DatasetValidationError(
            f"{label} must be an object"
        )

    if set(value) != fields:

        raise DatasetValidationError(
            f"{label} contains invalid fields"
        )

    return value


def require_text(value, label):

    if (
        not isinstance(value, str)
        or not value.strip()
    ):

        raise DatasetValidationError(
            f"{label} must be nonempty text"
        )

    return value


def require_list(value, label, *, nonempty=False):

    if not isinstance(value, list):

        raise DatasetValidationError(
            f"{label} must be a list"
        )

    if nonempty and not value:

        raise DatasetValidationError(
            f"{label} must not be empty"
        )

    return value


def require_unique_strings(value, label):

    require_list(value, label)

    for item in value:

        require_text(item, label)

    if len(set(value)) != len(value):

        raise DatasetValidationError(
            f"{label} contains duplicate values"
        )

    return set(value)


def reject_duplicate_fields(pairs):

    result = {}

    for key, value in pairs:

        if key in result:

            raise DatasetValidationError(
                f"Duplicate JSON field: {key}"
            )

        result[key] = value

    return result


def reject_nonfinite_constant(value):

    raise DatasetValidationError(
        f"Invalid JSON constant: {value}"
    )


def validate_memory(memory):

    require_object(
        memory,
        MEMORY_FIELDS,
        "Memory",
    )

    key = require_text(
        memory["key"],
        "Memory key",
    )

    if key != key.strip().casefold():

        raise DatasetValidationError(
            "Memory key must be normalized"
        )

    category = require_text(
        memory["category"],
        "Memory category",
    )

    if category not in MEMORY_CATEGORIES:

        raise DatasetValidationError(
            "Unknown memory category"
        )

    content = require_text(
        memory["content"],
        "Memory content",
    )

    if content != content.strip():

        raise DatasetValidationError(
            "Memory content must not have "
            "surrounding whitespace"
        )

    return key


def validate_case(case, memory_keys):

    require_object(
        case,
        CASE_FIELDS,
        "Case",
    )

    identifier = require_text(
        case["id"],
        "Case identifier",
    )

    if not re.fullmatch(
        r"[A-Z][0-9]{2,}",
        identifier,
    ):

        raise DatasetValidationError(
            "Invalid case identifier"
        )

    category = require_text(
        case["category"],
        "Case category",
    )

    if category not in CASE_CATEGORIES:

        raise DatasetValidationError(
            "Unknown case category"
        )

    require_text(
        case["query"],
        "Case query",
    )

    relevant = require_unique_strings(
        case["relevant_keys"],
        "Relevant keys",
    )

    supporting = require_unique_strings(
        case["supporting_keys"],
        "Supporting keys",
    )

    require_unique_strings(
        case["prohibited_markers"],
        "Prohibited markers",
    )

    if not relevant <= memory_keys:

        raise DatasetValidationError(
            "Unknown relevant memory key"
        )

    if not supporting <= relevant:

        raise DatasetValidationError(
            "Supporting keys must be "
            "a subset of relevant keys"
        )

    state = require_text(
        case["expected_state"],
        "Expected state",
    )

    if state not in EVIDENCE_STATES:

        raise DatasetValidationError(
            "Unknown evidence state"
        )

    if state == "no_evidence":

        valid = not relevant and not supporting

    elif state == "insufficient":

        valid = bool(relevant) and not supporting

    elif state in {"sufficient", "partial"}:

        valid = bool(supporting)

    else:

        valid = bool(relevant)

    if not valid:

        raise DatasetValidationError(
            "Evidence annotations contradict "
            "the expected state"
        )

    if category == "conflict":

        if (
            state != "uncertain"
            or len(supporting) < 2
        ):

            raise DatasetValidationError(
                "Conflict cases require at least "
                "two conflicting evidence records"
            )

    return identifier


def validate_dataset(dataset):

    require_object(
        dataset,
        DATASET_FIELDS,
        "Dataset",
    )

    if dataset["version"] != DATASET_VERSION:

        raise DatasetValidationError(
            "Unsupported dataset version"
        )

    if dataset["split"] != "development":

        raise DatasetValidationError(
            "Unsupported dataset split"
        )

    require_text(
        dataset["description"],
        "Dataset description",
    )

    memories = require_list(
        dataset["memories"],
        "Memories",
        nonempty=True,
    )

    cases = require_list(
        dataset["cases"],
        "Cases",
        nonempty=True,
    )

    memory_keys = set()

    for memory in memories:

        key = validate_memory(memory)

        if key in memory_keys:

            raise DatasetValidationError(
                f"Duplicate memory key: {key}"
            )

        memory_keys.add(key)

    case_ids = set()

    for case in cases:

        identifier = validate_case(
            case,
            memory_keys,
        )

        if identifier in case_ids:

            raise DatasetValidationError(
                f"Duplicate case: {identifier}"
            )

        case_ids.add(identifier)

    return dataset


def load_dataset(
    path=DEFAULT_DATASET_PATH,
):

    path = Path(path)

    dataset = json.loads(
        path.read_text(
            encoding="utf-8-sig"
        ),
        object_pairs_hook=reject_duplicate_fields,
        parse_constant=reject_nonfinite_constant,
    )

    return validate_dataset(dataset)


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


def select_cases(dataset, identifiers=None):

    validate_dataset(dataset)

    if identifiers is None:

        return list(dataset["cases"])

    selected = require_unique_strings(
        identifiers,
        "Selected case identifiers",
    )

    if not selected:

        raise DatasetValidationError(
            "At least one case must be selected"
        )

    available = {
        case["id"]
        for case in dataset["cases"]
    }

    if not selected <= available:

        raise DatasetValidationError(
            "Unknown selected case identifier"
        )

    return [
        case
        for case in dataset["cases"]
        if case["id"] in selected
    ]
