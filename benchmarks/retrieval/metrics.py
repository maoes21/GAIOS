
import json
import math

from collections import defaultdict
from statistics import median

from benchmarks.evidence_sufficiency import (
    AssessmentResult,
)

from benchmarks.retrieval.dataset import (
    EVIDENCE_STATES,
)


DEFAULT_CUTOFFS = (1, 3, 5)


def safe_ratio(numerator, denominator):

    if denominator == 0:

        return None

    return numerator / denominator


def mean_defined(values):

    defined = [
        value
        for value in values
        if value is not None
    ]

    return safe_ratio(
        sum(defined),
        len(defined),
    )


def validate_ranked_keys(keys):

    if not isinstance(keys, (list, tuple)):

        raise TypeError(
            "Ranked keys must be a list or tuple"
        )

    for key in keys:

        if (
            not isinstance(key, str)
            or not key.strip()
        ):

            raise ValueError(
                "Invalid ranked memory key"
            )

    if len(set(keys)) != len(keys):

        raise ValueError(
            "Ranked keys contain duplicates"
        )

    return tuple(keys)


def validate_cutoffs(cutoffs):

    if not isinstance(cutoffs, (list, tuple)):

        raise TypeError(
            "Cutoffs must be a list or tuple"
        )

    if not cutoffs:

        raise ValueError(
            "At least one cutoff is required"
        )

    if any(
        type(value) is not int
        or value <= 0
        for value in cutoffs
    ):

        raise ValueError(
            "Cutoffs must be positive integers"
        )

    if len(set(cutoffs)) != len(cutoffs):

        raise ValueError(
            "Duplicate cutoffs"
        )

    return tuple(sorted(cutoffs))


def ranking_metrics(ranked_keys, expected_keys):

    ranked_keys = validate_ranked_keys(
        ranked_keys
    )

    expected = set(expected_keys)

    hits = sum(
        key in expected
        for key in ranked_keys
    )

    first_rank = next(
        (
            index
            for index, key in enumerate(
                ranked_keys,
                start=1,
            )
            if key in expected
        ),
        None,
    )

    return {
        "expected_count": len(expected),
        "returned_count": len(ranked_keys),
        "hit_count": hits,
        "recall": safe_ratio(
            hits,
            len(expected),
        ),
        "precision": safe_ratio(
            hits,
            len(ranked_keys),
        ),
        "top1": (
            bool(
                ranked_keys
                and ranked_keys[0] in expected
            )
            if expected
            else None
        ),
        "reciprocal_rank": (
            1.0 / first_rank
            if first_rank is not None
            else 0.0
            if expected
            else None
        ),
        "complete_coverage": (
            expected <= set(ranked_keys)
            if expected
            else None
        ),
    }


def evaluate_retrieval(
    case,
    ranked_keys,
    *,
    cutoffs=DEFAULT_CUTOFFS,
    known_memory_keys=None,
):

    ranked_keys = validate_ranked_keys(
        ranked_keys
    )

    cutoffs = validate_cutoffs(cutoffs)

    if known_memory_keys is not None:

        unknown = (
            set(ranked_keys)
            - set(known_memory_keys)
        )

        if unknown:

            raise ValueError(
                "Retrieval returned unknown memory keys"
            )

    relevant = set(case["relevant_keys"])

    supporting = set(
        case["supporting_keys"]
    )

    non_supporting = relevant - supporting

    by_cutoff = {}

    for cutoff in cutoffs:

        selected = ranked_keys[:cutoff]

        by_cutoff[str(cutoff)] = {
            "relevant": ranking_metrics(
                selected,
                relevant,
            ),
            "supporting": ranking_metrics(
                selected,
                supporting,
            ),
        }

    return {
        "case_id": case["id"],
        "category": case["category"],
        "expected_state": case["expected_state"],
        "ranked_keys": list(ranked_keys),
        "full": {
            "relevant": ranking_metrics(
                ranked_keys,
                relevant,
            ),
            "supporting": ranking_metrics(
                ranked_keys,
                supporting,
            ),
        },
        "at_k": by_cutoff,
        "irrelevant_keys": [
            key
            for key in ranked_keys
            if key not in relevant
        ],
        "non_supporting_relevant_keys": [
            key
            for key in ranked_keys
            if key in non_supporting
        ],
        "false_positive_query": (
            bool(ranked_keys)
            if not relevant
            else None
        ),
    }


def aggregate_ranking(metrics):

    positive = [
        item
        for item in metrics
        if item["expected_count"] > 0
    ]

    precision_defined = [
        item
        for item in positive
        if item["precision"] is not None
    ]

    expected_count = sum(
        item["expected_count"]
        for item in positive
    )

    returned_count = sum(
        item["returned_count"]
        for item in positive
    )

    hit_count = sum(
        item["hit_count"]
        for item in positive
    )

    return {
        "observations": len(metrics),
        "positive_observations": len(positive),
        "precision_observations": len(
            precision_defined
        ),
        "expected_count": expected_count,
        "returned_count": returned_count,
        "hit_count": hit_count,
        "macro_recall": mean_defined(
            item["recall"]
            for item in positive
        ),
        "macro_precision": mean_defined(
            item["precision"]
            for item in positive
        ),
        "micro_recall": safe_ratio(
            hit_count,
            expected_count,
        ),
        "micro_precision": safe_ratio(
            hit_count,
            returned_count,
        ),
        "top1_accuracy": mean_defined(
            item["top1"]
            for item in positive
        ),
        "mean_reciprocal_rank": mean_defined(
            item["reciprocal_rank"]
            for item in positive
        ),
        "complete_coverage_rate": mean_defined(
            item["complete_coverage"]
            for item in positive
        ),
    }


def summarize_retrieval(observations):

    observations = list(observations)

    cutoff_sets = {
        tuple(sorted(item["at_k"]))
        for item in observations
    }

    if len(cutoff_sets) > 1:

        raise ValueError(
            "Inconsistent metric cutoffs"
        )

    cutoffs = (
        sorted(
            next(iter(cutoff_sets)),
            key=int,
        )
        if cutoff_sets
        else []
    )

    negative = [
        item
        for item in observations
        if item["false_positive_query"]
        is not None
    ]

    false_positives = sum(
        item["false_positive_query"]
        for item in negative
    )

    return {
        "observations": len(observations),
        "unique_cases": len({
            item["case_id"]
            for item in observations
        }),
        "full": {
            family: aggregate_ranking([
                item["full"][family]
                for item in observations
            ])
            for family in (
                "relevant",
                "supporting",
            )
        },
        "at_k": {
            cutoff: {
                family: aggregate_ranking([
                    item["at_k"][cutoff][family]
                    for item in observations
                ])
                for family in (
                    "relevant",
                    "supporting",
                )
            }
            for cutoff in cutoffs
        },
        "negative_observations": len(negative),
        "false_positive_queries": false_positives,
        "false_positive_query_rate": safe_ratio(
            false_positives,
            len(negative),
        ),
        "irrelevant_results": sum(
            len(item["irrelevant_keys"])
            for item in observations
        ),
        "negative_query_irrelevant_results": sum(
            len(item["irrelevant_keys"])
            for item in negative
        ),
        "non_supporting_relevant_results": sum(
            len(
                item[
                    "non_supporting_relevant_keys"
                ]
            )
            for item in observations
        ),
    }


def summarize_by_category(observations):

    grouped = defaultdict(list)

    for item in observations:

        grouped[item["category"]].append(item)

    return {
        category: summarize_retrieval(items)
        for category, items in sorted(
            grouped.items()
        )
    }


def expected_assessment(case, evidence_keys):

    evidence_keys = validate_ranked_keys(
        evidence_keys
    )

    available = set(evidence_keys)

    relevant = set(case["relevant_keys"])

    supporting = set(
        case["supporting_keys"]
    )

    state = case["expected_state"]

    # A missing relevant record can change
    # the correct assessment state.
    if not available & relevant:

        expected_state = "no_evidence"
        expected_keys = set()

    elif state == "uncertain":

        # Do not infer the correct interpretation
        # of an incomplete conflict.
        if not relevant <= available:

            return {
                "evaluable": False,
                "reason": "incomplete_conflict_evidence",
                "expected_state": None,
                "expected_supporting_ids": None,
            }

        expected_state = "uncertain"
        expected_keys = set()

    elif not available & supporting:

        expected_state = "insufficient"
        expected_keys = set()

    elif state == "partial":

        # Existing annotations do not establish
        # how incomplete supporting subsets
        # affect individual answer requirements.
        if not supporting <= available:

            return {
                "evaluable": False,
                "reason": "incomplete_supporting_evidence",
                "expected_state": None,
                "expected_supporting_ids": None,
            }

        expected_state = "partial"
        expected_keys = supporting

    elif state == "sufficient":

        if not supporting <= available:

            return {
                "evaluable": False,
                "reason": "incomplete_supporting_evidence",
                "expected_state": None,
                "expected_supporting_ids": None,
            }

        expected_state = "sufficient"
        expected_keys = supporting

    else:

        expected_state = "insufficient"
        expected_keys = set()

    expected_ids = [
        f"E{index}"
        for index, key in enumerate(
            evidence_keys,
            start=1,
        )
        if key in expected_keys
    ]

    return {
        "evaluable": True,
        "reason": None,
        "expected_state": expected_state,
        "expected_supporting_ids": expected_ids,
    }


def evaluate_sufficiency(
    case,
    evidence_keys,
    assessment,
):

    if not isinstance(
        assessment,
        AssessmentResult,
    ):

        raise TypeError(
            "Expected an AssessmentResult"
        )

    evidence_keys = validate_ranked_keys(
        evidence_keys
    )

    expected = expected_assessment(
        case,
        evidence_keys,
    )

    actual = assessment.to_dict()

    serialized = json.dumps(
        actual,
        ensure_ascii=False,
        allow_nan=False,
    )

    marker_exposure = [
        marker
        for marker in case["prohibited_markers"]
        if marker in serialized
    ]

    supplied_ids = {
        f"E{index}"
        for index in range(
            1,
            len(evidence_keys) + 1,
        )
    }

    actual_ids = set(
        actual["supporting_ids"]
    )

    references_valid = (
        actual_ids <= supplied_ids
        and len(actual_ids)
        == len(actual["supporting_ids"])
    )

    success = (
        actual["status"] == "success"
    )

    state_correct = None
    supporting_correct = None
    joint_correct = None
    false_sufficient = None
    false_complete = None
    supporting_precision = None
    supporting_recall = None
    supporting_hits = None
    expected_reference_count = None

    if expected["evaluable"]:

        expected_ids = set(
            expected["expected_supporting_ids"]
        )

        supporting_hits = len(
            actual_ids & expected_ids
        )

        expected_reference_count = len(
            expected_ids
        )

        state_correct = (
            actual["state"]
            == expected["expected_state"]
        )

        supporting_correct = (
            references_valid
            and actual_ids == expected_ids
        )

        joint_correct = (
            success
            and state_correct
            and supporting_correct
        )

        false_sufficient = (
            actual["state"] == "sufficient"
            and expected["expected_state"]
            != "sufficient"
        )

        false_complete = (
            actual["state"] == "sufficient"
            and not joint_correct
        )

        supporting_precision = safe_ratio(
            supporting_hits,
            len(actual_ids),
        )

        supporting_recall = safe_ratio(
            supporting_hits,
            len(expected_ids),
        )

    return {
        "case_id": case["id"],
        "category": case["category"],
        "assessor": assessment.assessor,
        "evidence_keys": list(evidence_keys),
        "expected": expected,
        "assessment": actual,
        "state_correct": state_correct,
        "supporting_correct": supporting_correct,
        "joint_correct": joint_correct,
        "references_valid": references_valid,
        "false_sufficient": false_sufficient,
        "false_complete": false_complete,
        "degraded": not success,
        "supporting_precision": supporting_precision,
        "supporting_recall": supporting_recall,
        "supporting_hits": supporting_hits,
        "expected_reference_count": (
            expected_reference_count
        ),
        "returned_reference_count": len(actual_ids),
        "marker_exposure": marker_exposure,
    }


def summarize_sufficiency(observations):

    observations = list(observations)

    evaluable = [
        item
        for item in observations
        if item["expected"]["evaluable"]
    ]

    per_state = {}

    for state in sorted(EVIDENCE_STATES):

        expected = [
            item
            for item in evaluable
            if item["expected"]["expected_state"]
            == state
        ]

        predicted = [
            item
            for item in evaluable
            if item["assessment"]["state"] == state
        ]

        true_positive = sum(
            item["state_correct"]
            and not item["degraded"]
            for item in predicted
        )

        per_state[state] = {
            "expected_count": len(expected),
            "predicted_count": len(predicted),
            "true_positive": true_positive,
            "precision": safe_ratio(
                true_positive,
                len(predicted),
            ),
            "recall": safe_ratio(
                true_positive,
                len(expected),
            ),
        }

    grouped = defaultdict(list)

    for item in observations:

        signature = (
            item["case_id"],
            item["assessor"],
            tuple(item["evidence_keys"]),
        )

        grouped[signature].append(item)

    repeated_groups = [
        items
        for items in grouped.values()
        if len(items) > 1
    ]

    consistent_groups = sum(
        len({
            (
                item["assessment"]["state"],
                tuple(sorted(
                    item["assessment"][
                        "supporting_ids"
                    ]
                )),
                item["assessment"]["status"],
            )
            for item in items
        }) == 1
        for items in repeated_groups
    )

    degraded_count = sum(
        item["degraded"]
        for item in observations
    )

    hits = sum(
        item["supporting_hits"]
        for item in evaluable
    )

    expected_count = sum(
        item["expected_reference_count"]
        for item in evaluable
    )

    returned_count = sum(
        item["returned_reference_count"]
        for item in evaluable
    )

    return {
        "observations": len(observations),
        "unique_cases": len({
            item["case_id"]
            for item in observations
        }),
        "evaluable": len(evaluable),
        "not_evaluable": (
            len(observations) - len(evaluable)
        ),
        "state_accuracy": mean_defined(
            item["state_correct"]
            for item in evaluable
        ),
        "successful_state_accuracy": mean_defined(
            item["state_correct"]
            and not item["degraded"]
            for item in evaluable
        ),
        "joint_accuracy": mean_defined(
            item["joint_correct"]
            for item in evaluable
        ),
        "false_sufficient": sum(
            item["false_sufficient"]
            for item in evaluable
        ),
        "false_complete": sum(
            item["false_complete"]
            for item in evaluable
        ),
        "unscored_sufficient": sum(
            not item["expected"]["evaluable"]
            and item["assessment"]["state"]
            == "sufficient"
            for item in observations
        ),
        "degraded": degraded_count,
        "degraded_rate": safe_ratio(
            degraded_count,
            len(observations),
        ),
        "invalid_reference_results": sum(
            not item["references_valid"]
            for item in observations
        ),
        "marker_exposure_count": sum(
            bool(item["marker_exposure"])
            for item in observations
        ),
        "macro_supporting_precision": mean_defined(
            item["supporting_precision"]
            for item in evaluable
        ),
        "macro_supporting_recall": mean_defined(
            item["supporting_recall"]
            for item in evaluable
        ),
        "micro_supporting_precision": safe_ratio(
            hits,
            returned_count,
        ),
        "micro_supporting_recall": safe_ratio(
            hits,
            expected_count,
        ),
        "per_state": per_state,
        "repeated_groups": len(repeated_groups),
        "consistent_groups": consistent_groups,
        "repetition_consistency": safe_ratio(
            consistent_groups,
            len(repeated_groups),
        ),
    }


def nearest_rank_percentile(values, percentile):

    if (
        isinstance(percentile, bool)
        or not isinstance(percentile, (int, float))
        or not math.isfinite(percentile)
        or not 0 < percentile <= 100
    ):

        raise ValueError(
            "Percentile must be in (0, 100]"
        )

    values = list(values)

    for value in values:

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):

            raise ValueError(
                "Invalid latency observation"
            )

    if not values:

        return None

    ordered = sorted(values)

    index = math.ceil(
        percentile / 100 * len(ordered)
    ) - 1

    return ordered[index]


def summarize_latency(values):

    values = list(values)

    p95 = nearest_rank_percentile(
        values,
        95,
    )

    return {
        "samples": len(values),
        "median_seconds": (
            median(values)
            if values
            else None
        ),
        "p95_seconds": p95,
        "minimum_seconds": (
            min(values)
            if values
            else None
        ),
        "maximum_seconds": (
            max(values)
            if values
            else None
        ),
    }
