
import math
import time

from dataclasses import asdict
from itertools import product

from benchmarks.candidate_cache import CachedQuery

from benchmarks.experimental_ranking import (
    ExperimentalRankingPolicy,
    rank_candidates,
)

from benchmarks.metrics import (
    evaluate_query,
    summarize_results,
)


BASELINE_POLICY = ExperimentalRankingPolicy()


SEMANTIC_THRESHOLDS = tuple(
    sorted({
        *(
            value / 1000
            for value in range(
                500,
                751,
                25,
            )
        ),
        0.63,
    })
)

LEXICAL_WEIGHTS = (
    0.25,
    0.5,
    0.75,
    1.0,
    1.5,
)

RANK_CONSTANTS = (
    5,
    10,
    20,
    60,
)


def generate_policies():

    policies = []

    for threshold, constant in product(
        SEMANTIC_THRESHOLDS,
        RANK_CONSTANTS,
    ):

        policies.append(
            ExperimentalRankingPolicy(
                algorithm="standard_rrf",
                semantic_threshold=threshold,
                rank_constant=constant,
            )
        )

        for weight in LEXICAL_WEIGHTS:

            # Unit-weight RRF is already represented
            # by standard RRF.
            if weight != 1.0:

                policies.append(
                    ExperimentalRankingPolicy(
                        algorithm="weighted_rrf",
                        semantic_threshold=threshold,
                        lexical_weight=weight,
                        rank_constant=constant,
                    )
                )

            policies.append(
                ExperimentalRankingPolicy(
                    algorithm="score_aware_rrf",
                    semantic_threshold=threshold,
                    lexical_weight=weight,
                    rank_constant=constant,
                )
            )

    return policies


def evaluate_policy(
    policy: ExperimentalRankingPolicy,
    cached_queries: list[CachedQuery],
    include_details: bool = False,
) -> dict:

    if not cached_queries:
        raise ValueError(
            "At least one cached query is required"
        )

    records = []

    relevant_count = 0
    irrelevant_count = 0
    returned_count = 0

    for query in cached_queries:

        started = time.perf_counter()

        results = rank_candidates(
            query.candidates,
            policy,
        )

        elapsed = (
            time.perf_counter() - started
        )

        keys = [
            result["key"]
            for result in results
        ]

        expected = set(query.expected)

        relevant = len(
            expected.intersection(keys)
        )

        irrelevant = len(keys) - relevant

        relevant_count += relevant
        irrelevant_count += irrelevant
        returned_count += len(keys)

        record = {
            "query_id": query.query_id,

            "query": query.query,

            "group": query.group,

            "expected": list(query.expected),

            "retrieved": keys,

            "elapsed_seconds": elapsed,

            "metrics": evaluate_query(
                list(query.expected),
                keys,
            ),

            "relevant_count": relevant,

            "irrelevant_count": irrelevant,

            "returned_count": len(keys),
        }

        if include_details:
            record["results"] = results

        records.append(record)

    summary = summarize_results(
        records
    )

    summary.update({
        "returned_precision": (
            relevant_count / returned_count
            if returned_count
            else None
        ),

        "mean_irrelevant_results": (
            irrelevant_count / len(records)
        ),

        "mean_returned_results": (
            returned_count / len(records)
        ),
    })

    report = {
        "policy": asdict(policy),

        "summary": summary,
    }

    if include_details:

        report["queries"] = records

        report["groups"] = {
            group: summarize_results([
                record
                for record in records
                if record["group"] == group
            ])
            for group in sorted({
                record["group"]
                for record in records
            })
        }

    return report


def selection_key(report: dict):

    summary = report["summary"]

    # Round only the selection values, not the
    # stored measurements.
    def metric(name):

        value = summary[name]

        if value is None:
            raise ValueError(
                f"Missing selection metric: {name}"
            )

        return round(value, 12)

    precision = summary["returned_precision"]

    return (
        metric("false_positive_rate"),

        -metric("recall_at_5"),

        -metric("top1_accuracy"),

        -metric("mrr_at_5"),

        -metric("hit_at_3"),

        metric("mean_irrelevant_results"),

        -round(
            precision if precision is not None
            else 0.0,
            12,
        ),
    )


def policy_distance(policy: dict):

    # Prefer the established baseline when
    # measured quality is identical.
    return (
        int(
            policy["algorithm"]
            != BASELINE_POLICY.algorithm
        ),

        abs(
            policy["semantic_threshold"]
            - BASELINE_POLICY.semantic_threshold
        ),

        abs(
            policy["lexical_weight"]
            - BASELINE_POLICY.lexical_weight
        ),

        abs(
            policy["rank_constant"]
            - BASELINE_POLICY.rank_constant
        ),
    )


def verify_baseline(
    baseline: dict,
    historical_report: dict,
):

    historical = historical_report[
        "methods"
    ]["hybrid"]

    expected_records = historical["queries"]

    actual_records = baseline["queries"]

    if len(expected_records) != len(actual_records):
        raise RuntimeError(
            "Baseline query count mismatch"
        )

    mismatches = []

    for expected, actual in zip(
        expected_records,
        actual_records,
    ):

        if (
            expected["query_id"]
            != actual["query_id"]
            or expected["query"]
            != actual["query"]
            or expected["expected"]
            != actual["expected"]
            or expected["retrieved"]
            != actual["retrieved"]
        ):

            mismatches.append({
                "query_id": actual["query_id"],

                "historical": expected[
                    "retrieved"
                ],

                "reproduced": actual[
                    "retrieved"
                ],
            })

    if mismatches:
        raise RuntimeError(
            "Baseline ranking mismatch: "
            + repr(mismatches)
        )

    for name in (
        "top1_accuracy",
        "hit_at_3",
        "recall_at_5",
        "precision_at_5",
        "mrr_at_5",
        "false_positive_rate",
    ):

        expected = historical["summary"][name]

        actual = baseline["summary"][name]

        if not math.isclose(
            expected,
            actual,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise RuntimeError(
                f"Baseline metric mismatch: {name}"
            )


def run_calibration(
    cached_queries: list[CachedQuery],
    historical_report: dict,
) -> dict:

    if not cached_queries:
        raise ValueError(
            "Calibration requires queries"
        )

    if any(
        query.split != "calibration"
        for query in cached_queries
    ):
        raise ValueError(
            "Only calibration queries are allowed"
        )

    baseline = evaluate_policy(
        BASELINE_POLICY,
        cached_queries,
        include_details=True,
    )

    verify_baseline(
        baseline,
        historical_report,
    )

    policies = generate_policies()

    reports = [
        evaluate_policy(
            policy,
            cached_queries,
        )
        for policy in policies
    ]

    reports.sort(
        key=lambda report: (
            selection_key(report),
            policy_distance(report["policy"]),
        )
    )

    best_policy = ExperimentalRankingPolicy(
        **reports[0]["policy"]
    )

    best = evaluate_policy(
        best_policy,
        cached_queries,
        include_details=True,
    )

    best_by_algorithm = {}

    for report in reports:

        algorithm = report["policy"]["algorithm"]

        if algorithm not in best_by_algorithm:

            best_by_algorithm[algorithm] = report

    return {
        "baseline_verified": True,

        "configuration_count": len(policies),

        "evaluation_count": (
            len(policies) * len(cached_queries)
        ),

        "baseline": baseline,

        "best": best,

        "best_by_algorithm": best_by_algorithm,

        "configurations": reports,
    }
