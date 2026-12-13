
import math
import statistics


def unique_keys(keys: list[str]) -> list[str]:
    return list(dict.fromkeys(keys))


def evaluate_query(
    expected: list[str],
    retrieved: list[str],
) -> dict:

    relevant = set(expected)

    ranked = unique_keys(retrieved)[:5]

    if not relevant:
        return {
            "positive": False,
            "top1": None,
            "hit_at_3": None,
            "recall_at_5": None,
            "precision_at_5": None,
            "reciprocal_rank": None,
            "false_positive": bool(ranked),
        }

    first_relevant_rank = next(
        (
            rank
            for rank, key in enumerate(
                ranked,
                start=1,
            )
            if key in relevant
        ),
        None,
    )

    relevant_retrieved = len(
        relevant.intersection(ranked)
    )

    return {
        "positive": True,

        "top1": int(
            bool(ranked)
            and ranked[0] in relevant
        ),

        "hit_at_3": int(
            any(
                key in relevant
                for key in ranked[:3]
            )
        ),

        "recall_at_5": (
            relevant_retrieved
            / len(relevant)
        ),

        "precision_at_5": (
            relevant_retrieved / 5
        ),

        "reciprocal_rank": (
            1 / first_relevant_rank
            if first_relevant_rank is not None
            else 0.0
        ),

        "false_positive": None,
    }


def percentile(
    values: list[float],
    percentage: float,
) -> float | None:

    if (
        not math.isfinite(percentage)
        or not 0 <= percentage <= 100
    ):
        raise ValueError(
            "Percentile must be between 0 and 100"
        )

    if not values:
        return None

    if any(
        not math.isfinite(value)
        or value < 0
        for value in values
    ):
        raise ValueError(
            "Latency values must be finite "
            "and nonnegative"
        )

    ordered = sorted(values)

    index = max(
        0,
        math.ceil(
            percentage / 100 * len(ordered)
        ) - 1,
    )

    return ordered[index]


def mean_or_none(values):
    if not values:
        return None

    return statistics.fmean(values)


def summarize_results(
    records: list[dict],
) -> dict:

    positive = [
        record
        for record in records
        if record["metrics"]["positive"]
    ]

    negative = [
        record
        for record in records
        if not record["metrics"]["positive"]
    ]

    latencies = [
        record["elapsed_seconds"]
        for record in records
    ]

    if any(
        not math.isfinite(value)
        or value < 0
        for value in latencies
    ):
        raise ValueError(
            "Invalid retrieval latency"
        )

    def positive_mean(field):
        return mean_or_none([
            record["metrics"][field]
            for record in positive
        ])

    return {
        "query_count": len(records),

        "positive_count": len(positive),

        "negative_count": len(negative),

        "top1_accuracy": positive_mean(
            "top1"
        ),

        "hit_at_3": positive_mean(
            "hit_at_3"
        ),

        "recall_at_5": positive_mean(
            "recall_at_5"
        ),

        "precision_at_5": positive_mean(
            "precision_at_5"
        ),

        "mrr_at_5": positive_mean(
            "reciprocal_rank"
        ),

        "false_positive_rate": mean_or_none([
            int(
                record["metrics"]["false_positive"]
            )
            for record in negative
        ]),

        "mean_latency_seconds": mean_or_none(
            latencies
        ),

        "median_latency_seconds": (
            statistics.median(latencies)
            if latencies
            else None
        ),

        "p95_latency_seconds": percentile(
            latencies,
            95,
        ),

        "max_latency_seconds": (
            max(latencies)
            if latencies
            else None
        ),
    }
