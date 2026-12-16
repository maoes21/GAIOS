
"""Reporting for controlled generation reliability experiments."""

import math

from collections import Counter
from statistics import median

from benchmarks.intelligence.reliability_dataset import CASES

from benchmarks.intelligence.reliability_evaluator import (
    evaluate_response,
)

from benchmarks.intelligence.reliability_metrics import (
    ReliabilityObservation,
    summarize_observations,
)

from benchmarks.intelligence.reliability_schedule import (
    CANDIDATE_IDS,
)


REPORTING_VERSION = "1.0.0"

METRIC_FIELDS = (
    "wall_seconds",
    "prompt_tokens",
    "generated_tokens",
    "load_seconds",
    "prompt_eval_seconds",
    "generation_seconds",
    "generation_tokens_per_second",
)

PERFORMANCE_GATES = {
    "median_wall_seconds": 0.15,
    "p95_wall_seconds": 0.25,
    "median_prompt_tokens": 0.10,
}


def valid_number(value):

    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and value >= 0
    )


def describe_values(values) -> dict:

    values = sorted(values)

    if not all(valid_number(value) for value in values):

        raise ValueError("Invalid metric value")

    if not values:

        return {
            "count": 0,
            "minimum": None,
            "median": None,
            "p95": None,
            "maximum": None,
        }

    index = math.ceil(0.95 * len(values)) - 1

    return {
        "count": len(values),
        "minimum": values[0],
        "median": median(values),
        "p95": values[index],
        "maximum": values[-1],
    }


def relative_change(baseline, candidate):

    if baseline is None or candidate is None:

        return None

    if baseline <= 0:

        return None

    return (candidate - baseline) / baseline


def reconstruct_observation(record):

    request = record["request"]

    cases = {
        case.identifier: case
        for case in CASES
    }

    case = cases[request["case_id"]]

    evaluation = evaluate_response(
        case,
        record["response"],
    )

    observation = ReliabilityObservation(
        observation_id=request["observation_id"],
        candidate=request["candidate"],
        category=case.category,
        repetition=request["repetition"],
        evaluation=evaluation,
        assessment=None,
    )

    if observation.to_dict() != record["observation"]:

        raise ValueError(
            "Stored observation does not match response"
        )

    return observation


def summarize_performance(records):

    successful = [
        record
        for record in records
        if record["status"] == "success"
    ]

    metrics = {}

    for field in METRIC_FIELDS:

        values = []

        for record in successful:

            value = (
                record["inference_metrics"] or {}
            ).get(field)

            if value is not None:

                if not valid_number(value):

                    raise ValueError(
                        f"Invalid metric: {field}"
                    )

                values.append(value)

        metrics[field] = describe_values(values)

    return {
        "successful_observations": len(successful),
        "metrics": metrics,
    }


def summarize_candidate(records):

    records = tuple(records)

    observations = [
        reconstruct_observation(record)
        for record in records
    ]

    return {
        "execution_statuses": dict(
            Counter(
                record["status"]
                for record in records
            )
        ),
        "behavior": summarize_observations(
            observations
        ),
        "performance": summarize_performance(
            records
        ),
    }


def paired_performance(
    blocks,
    candidate,
    baseline="G0",
):

    if candidate not in CANDIDATE_IDS:

        raise ValueError("Unknown candidate")

    if baseline not in CANDIDATE_IDS:

        raise ValueError("Unknown baseline")

    if candidate == baseline:

        raise ValueError(
            "Candidate and baseline must differ"
        )

    comparable = [
        block
        for block in blocks
        if block["validation"]["comparable"]
    ]

    pairs = []

    for block in comparable:

        records = {
            record["request"]["candidate"]: record
            for record in block["records"]
        }

        pairs.append((
            records[baseline],
            records[candidate],
        ))

    output = {}

    for field in (
        "wall_seconds",
        "prompt_tokens",
        "generated_tokens",
    ):

        baseline_values = []
        candidate_values = []
        changes = []

        for baseline_record, candidate_record in pairs:

            first = (
                baseline_record["inference_metrics"]
                or {}
            ).get(field)

            second = (
                candidate_record["inference_metrics"]
                or {}
            ).get(field)

            if not (
                valid_number(first)
                and valid_number(second)
            ):

                continue

            baseline_values.append(first)
            candidate_values.append(second)

            change = relative_change(first, second)

            if change is not None:

                changes.append(change)

        baseline_stats = describe_values(
            baseline_values
        )

        candidate_stats = describe_values(
            candidate_values
        )

        output[field] = {
            "paired_count": len(baseline_values),
            "baseline": baseline_stats,
            "candidate": candidate_stats,
            "median_relative_change": relative_change(
                baseline_stats["median"],
                candidate_stats["median"],
            ),
            "p95_relative_change": relative_change(
                baseline_stats["p95"],
                candidate_stats["p95"],
            ),
            "median_pairwise_relative_change": (
                median(changes)
                if changes
                else None
            ),
        }

    return {
        "baseline": baseline,
        "candidate": candidate,
        "comparable_blocks": len(comparable),
        "metrics": output,
    }


def evaluate_performance_gates(
    comparison,
    expected_blocks,
    eligible,
):

    metrics = comparison["metrics"]

    latency = metrics["wall_seconds"]
    tokens = metrics["prompt_tokens"]

    changes = {
        "median_wall_seconds": (
            latency["median_relative_change"]
        ),
        "p95_wall_seconds": (
            latency["p95_relative_change"]
        ),
        "median_prompt_tokens": (
            tokens["median_relative_change"]
        ),
    }

    complete = (
        eligible
        and latency["paired_count"] == expected_blocks
        and tokens["paired_count"] == expected_blocks
    )

    gates = {}

    for name, maximum in PERFORMANCE_GATES.items():

        change = changes[name]

        if not complete or change is None:

            status = "pending"

        elif change <= maximum:

            status = "pass"

        else:

            status = "fail"

        gates[name] = {
            "maximum_relative_increase": maximum,
            "observed_relative_change": change,
            "status": status,
        }

    statuses = {
        gate["status"]
        for gate in gates.values()
    }

    if "fail" in statuses:

        overall = "fail"

    elif statuses == {"pass"}:

        overall = "pass"

    else:

        overall = "pending"

    return {
        "status": overall,
        "gates": gates,
    }


def build_report(
    manifest,
    blocks,
    identity_checks,
):

    blocks = tuple(blocks)

    records = [
        record
        for block in blocks
        for record in block["records"]
    ]

    expected = manifest["schedule_summary"]

    complete = (
        len(blocks) == expected["blocks"]
        and len(records) == expected["observations"]
    )

    comparable_count = sum(
        block["validation"]["comparable"]
        for block in blocks
    )

    all_comparable = (
        complete
        and comparable_count == expected["blocks"]
    )

    identities_valid = (
        bool(identity_checks)
        and all(identity_checks.values())
    )

    eligible = (
        manifest["mode"] == "formal"
        and complete
        and all_comparable
        and identities_valid
    )

    summaries = {}

    for candidate in CANDIDATE_IDS:

        selected = [
            record
            for record in records
            if record["request"]["candidate"]
            == candidate
        ]

        if selected:

            summaries[candidate] = (
                summarize_candidate(selected)
            )

    comparisons = {}

    for baseline, candidate in (
        ("G0", "G1"),
        ("G0", "G4"),
        ("G1", "G4"),
    ):

        key = f"{baseline}_vs_{candidate}"

        comparison = paired_performance(
            blocks,
            candidate,
            baseline,
        )

        comparison["performance_gates"] = (
            evaluate_performance_gates(
                comparison,
                expected["blocks"],
                eligible and baseline == "G0",
            )
        )

        comparisons[key] = comparison

    return {
        "reporting_version": REPORTING_VERSION,
        "manifest": manifest,
        "scheduled_observations": (
            expected["observations"]
        ),
        "completed_observations": len(records),
        "scheduled_blocks": expected["blocks"],
        "completed_blocks": len(blocks),
        "comparable_blocks": comparable_count,
        "schedule_completed": complete,
        "identity_checks": identity_checks,
        "infrastructure_comparison_eligible": (
            eligible
        ),
        "behavioral_assessment_complete": False,
        "critical_failure_gate": "pending",
        "production_adoption_authorized": False,
        "candidate_summaries": summaries,
        "paired_comparisons": comparisons,
        "blocks": list(blocks),
    }
