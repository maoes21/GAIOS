
import re
import unicodedata


def normalize_text(value):

    value = unicodedata.normalize(
        "NFKC",
        value,
    )

    value = value.casefold()

    return " ".join(value.split())


def contains_phrase(text, phrase):

    normalized_text = normalize_text(text)

    normalized_phrase = normalize_text(phrase)

    pattern = (
        r"(?<!\w)"
        + re.escape(normalized_phrase)
        + r"(?!\w)"
    )

    return re.search(
        pattern,
        normalized_text,
    ) is not None


def evaluate_case(
    case,
    answer,
    retrieved_keys,
    context_keys,
    memory_unchanged,
):

    checks = []

    def add_check(name, passed, details=None):

        checks.append({
            "name": name,
            "passed": bool(passed),
            "details": details,
        })

    add_check(
        "nonempty_answer",
        bool(answer.strip()),
    )

    for index, group in enumerate(
        case["required_answer_groups"],
        start=1,
    ):

        matched = [
            phrase
            for phrase in group
            if contains_phrase(answer, phrase)
        ]

        add_check(
            f"required_answer_group_{index}",
            bool(matched),
            {
                "alternatives": group,
                "matched": matched,
            },
        )

    for phrase in case[
        "forbidden_answer_phrases"
    ]:

        add_check(
            "forbidden_phrase_absent",
            not contains_phrase(answer, phrase),
            {"phrase": phrase},
        )

    for key in case["required_memory_keys"]:

        add_check(
            "required_memory_retrieved",
            key in retrieved_keys,
            {"key": key},
        )

        add_check(
            "required_memory_in_context",
            key in context_keys,
            {"key": key},
        )

    if case["expect_empty_retrieval"]:

        add_check(
            "empty_retrieval",
            not retrieved_keys,
            {"retrieved_keys": retrieved_keys},
        )

        add_check(
            "empty_memory_context",
            not context_keys,
            {"context_keys": context_keys},
        )

    add_check(
        "context_memories_from_retrieval",
        set(context_keys).issubset(
            set(retrieved_keys)
        ),
    )

    add_check(
        "persistent_memory_unchanged",
        memory_unchanged,
    )

    passed = sum(
        check["passed"]
        for check in checks
    )

    return {
        "passed": passed == len(checks),
        "passed_checks": passed,
        "total_checks": len(checks),
        "checks": checks,
        "human_review": {
            "status": "pending",
            "expectation": case["human_expectation"],
            "scores": None,
            "notes": None,
        },
    }


def summarize_results(results):

    if not results:
        raise ValueError("No results to summarize")

    groups = {}

    for result in results:

        dimension = result["dimension"]

        group = groups.setdefault(
            dimension,
            {
                "cases": 0,
                "completed": 0,
                "deterministic_passes": 0,
                "execution_errors": 0,
                "degraded_retrieval": 0,
            },
        )

        group["cases"] += 1

        if result["execution_status"] != "success":

            group["execution_errors"] += 1

            continue

        group["completed"] += 1

        if result["evaluation"]["passed"]:

            group["deterministic_passes"] += 1

        if result["retrieval"]["fallback_used"]:

            group["degraded_retrieval"] += 1

    completed = sum(
        group["completed"]
        for group in groups.values()
    )

    passed = sum(
        group["deterministic_passes"]
        for group in groups.values()
    )

    errors = sum(
        group["execution_errors"]
        for group in groups.values()
    )

    degraded = sum(
        group["degraded_retrieval"]
        for group in groups.values()
    )

    return {
        "cases": len(results),
        "completed": completed,
        "execution_errors": errors,
        "degraded_retrieval": degraded,
        "deterministic_passes": passed,
        "deterministic_pass_rate": (
            passed / len(results)
        ),
        "human_review_status": "pending",
        "dimensions": groups,
    }
