
import hashlib
import json

from pathlib import Path

from memory.persistent import MEMORY_CATEGORIES


DEFAULT_DATASET = (
    Path(__file__).resolve().parent
    / "datasets"
    / "memory_retrieval_v1.json"
)

QUERY_GROUPS = frozenset({
    "exact",
    "synonym",
    "paraphrase",
    "ambiguous",
    "multiple",
    "unrelated",
})

DATASET_SPLITS = frozenset({
    "calibration",
    "validation",
})


def require_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{field} must be a nonempty string"
        )

    return value


def validate_dataset(dataset: dict) -> None:

    if not isinstance(dataset, dict):
        raise ValueError(
            "Dataset must be an object"
        )

    require_text(
        dataset.get("version"),
        "Dataset version",
    )

    memories = dataset.get("memories")
    queries = dataset.get("queries")

    if not isinstance(memories, list) or not memories:
        raise ValueError(
            "Dataset requires memory records"
        )

    if not isinstance(queries, list) or not queries:
        raise ValueError(
            "Dataset requires evaluation queries"
        )

    memory_keys = set()

    for memory in memories:

        if not isinstance(memory, dict):
            raise ValueError(
                "Invalid memory record"
            )

        key = require_text(
            memory.get("key"),
            "Memory key",
        )

        if key != key.strip().casefold():
            raise ValueError(
                f"Memory key is not normalized: {key}"
            )

        if key in memory_keys:
            raise ValueError(
                f"Duplicate memory key: {key}"
            )

        memory_keys.add(key)

        require_text(
            memory.get("content"),
            "Memory content",
        )

        category = require_text(
            memory.get("category"),
            "Memory category",
        )

        if category not in MEMORY_CATEGORIES:
            raise ValueError(
                f"Invalid memory category: {category}"
            )

    query_ids = set()
    query_texts = set()
    observed_splits = set()

    for query in queries:

        if not isinstance(query, dict):
            raise ValueError(
                "Invalid query record"
            )

        query_id = require_text(
            query.get("id"),
            "Query ID",
        )

        if query_id in query_ids:
            raise ValueError(
                f"Duplicate query ID: {query_id}"
            )

        query_ids.add(query_id)

        text = require_text(
            query.get("query"),
            "Query text",
        )

        normalized = text.strip().casefold()

        if normalized in query_texts:
            raise ValueError(
                f"Duplicate query text: {text}"
            )

        query_texts.add(normalized)

        group = require_text(
            query.get("group"),
            "Query group",
        )

        if group not in QUERY_GROUPS:
            raise ValueError(
                f"Invalid query group: {group}"
            )

        split = require_text(
            query.get("split"),
            "Dataset split",
        )

        if split not in DATASET_SPLITS:
            raise ValueError(
                f"Invalid dataset split: {split}"
            )

        observed_splits.add(split)

        expected = query.get("expected")

        if not isinstance(expected, list):
            raise ValueError(
                "Expected results must be a list"
            )

        for key in expected:
            require_text(key, "Expected memory key")

        if len(expected) != len(set(expected)):
            raise ValueError(
                f"Duplicate expected key: {query_id}"
            )

        unknown = set(expected) - memory_keys

        if unknown:
            raise ValueError(
                f"Unknown expected memory keys: {unknown}"
            )

        if group == "unrelated" and expected:
            raise ValueError(
                "Unrelated queries cannot have "
                "expected memories"
            )

        if group != "unrelated" and not expected:
            raise ValueError(
                "Relevant queries require "
                "expected memories"
            )

    if observed_splits != DATASET_SPLITS:
        raise ValueError(
            "Both dataset splits are required"
        )


def load_dataset(
    path: Path = DEFAULT_DATASET,
) -> dict:

    raw = Path(path).read_bytes()

    dataset = json.loads(
        raw.decode("utf-8-sig")
    )

    validate_dataset(dataset)

    return dataset


def dataset_fingerprint(dataset: dict) -> str:

    validate_dataset(dataset)

    serialized = json.dumps(
        dataset,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def select_queries(
    dataset: dict,
    split: str,
) -> list[dict]:

    if split not in DATASET_SPLITS:
        raise ValueError(
            f"Invalid dataset split: {split}"
        )

    return [
        query
        for query in dataset["queries"]
        if query["split"] == split
    ]
