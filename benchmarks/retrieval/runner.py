
"""Controlled retrieval benchmark orchestration."""

from contextlib import ExitStack
from copy import deepcopy
from time import perf_counter

from benchmarks.retrieval.dataset import (
    validate_dataset,
    dataset_fingerprint,
)

from benchmarks.retrieval.execution import (
    ProductionExecution,
    open_production_workspace,
    open_experimental_execution,
    create_assessor,
    execute_assessment,
    validate_local_settings,
)

from benchmarks.retrieval.metrics import (
    evaluate_retrieval,
    summarize_retrieval,
    summarize_sufficiency,
    summarize_by_category,
    summarize_latency,
    safe_ratio,
)

from benchmarks.retrieval.schedule import (
    build_schedule,
)


RUNNER_VERSION = "1.1.0"

FROZEN_DATASET_FINGERPRINT = (
    "6a06ffaede3b523c71549b2efa2b248a6796493af880c214336137627bb45df0"
)


def validate_frozen_dataset(dataset):

    validate_dataset(dataset)

    fingerprint = dataset_fingerprint(dataset)

    if fingerprint != FROZEN_DATASET_FINGERPRINT:

        raise ValueError(
            "Frozen development dataset fingerprint mismatch"
        )

    return fingerprint


def reference_evidence_keys(dataset, case):

    relevant = set(case["relevant_keys"])

    return [
        memory["key"]
        for memory in dataset["memories"]
        if memory["key"] in relevant
    ]


def successful_result(result):

    return (
        result["status"] == "success"
        and not result.get("fallback_used", False)
    )


def require_successful_warmup(result):

    if not successful_result(result):

        raise RuntimeError(
            "Benchmark warmup did not complete successfully"
        )


def execute_observation(
    entry,
    case,
    dataset,
    production,
    experiments,
    assessors,
    pools,
):

    configuration = entry.configuration

    if configuration.production:

        return production.execute(case)

    if entry.stage == "B4":

        evidence_keys = reference_evidence_keys(
            dataset,
            case,
        )

        return execute_assessment(
            assessors[configuration.assessor],
            dataset,
            case,
            evidence_keys,
        )

    execution = experiments[
        configuration.representation
    ]

    if entry.stage in {"B2", "B3", "B5"}:

        pool_key = configuration.representation

        if pool_key not in pools:

            pools[pool_key] = execution.discover(
                case["query"]
            )

        result = execution.evaluate_pool(
            case,
            deepcopy(pools[pool_key]),
            configuration.acceptance,
        )

    else:

        result = execution.execute(
            case,
            configuration.acceptance,
        )

    if configuration.assessor is not None:

        if not successful_result(result):

            return result

        try:

            assessment = execute_assessment(
                assessors[configuration.assessor],
                dataset,
                case,
                result["final_keys"],
            )

        except Exception as exc:

            result["assessment_error_type"] = (
                type(exc).__name__
            )

        else:

            result["sufficiency"] = assessment

    return result


def component_statuses(stage, result):

    if stage == "B4":

        return (
            "not_applicable",
            (
                "failed"
                if result is None
                else (
                    "success"
                    if successful_result(result)
                    else "degraded"
                )
            ),
        )

    if result is None:

        return (
            "failed",
            (
                "not_executed"
                if stage == "B5"
                else "not_applicable"
            ),
        )

    retrieval_status = (
        "success"
        if successful_result(result)
        else "degraded"
    )

    if stage != "B5":

        return retrieval_status, "not_applicable"

    if retrieval_status != "success":

        return retrieval_status, "not_executed"

    if result.get("assessment_error_type"):

        return retrieval_status, "failed"

    assessment = result.get("sufficiency")

    if assessment is None:

        return retrieval_status, "failed"

    return (
        retrieval_status,
        (
            "success"
            if successful_result(assessment)
            else "degraded"
        ),
    )


def overall_component_status(
    retrieval_status,
    assessment_status,
):

    statuses = {
        retrieval_status,
        assessment_status,
    }

    if "failed" in statuses:

        return "failed"

    if "degraded" in statuses:

        return "degraded"

    return "success"


def comparison_observation_passed(observation):

    retrieval_status = observation["retrieval_status"]
    assessment_status = observation["assessment_status"]

    return (
        retrieval_status in {
            "success",
            "not_applicable",
        }
        and assessment_status in {
            "success",
            "degraded",
            "not_applicable",
        }
        and observation["status"] != "failed"
    )


def summarize_configuration(
    observations,
    cases_by_id,
    stage,
):

    successful = [
        item
        for item in observations
        if item["status"] == "success"
    ]

    failed = [
        item
        for item in observations
        if item["status"] == "failed"
    ]

    degraded = [
        item
        for item in observations
        if item["status"] == "degraded"
    ]

    final_metrics = []
    successful_final_metrics = []
    discovery_metrics = []
    acceptance_metrics = []
    sufficiency_metrics = []

    timings = {}

    for observation in observations:

        result = observation["result"]

        retrieval_status, assessment_status = (
            component_statuses(stage, result)
        )

        case = cases_by_id[
            observation["schedule"]["case_id"]
        ]

        if stage != "B4":

            if result is None:

                # Failed retrieval receives no credit.
                # This is a conservative scoring convention,
                # not an observed empty retrieval response.

                final_metrics.append(
                    evaluate_retrieval(case, [])
                )

            else:

                evaluation = result[
                    "final_evaluation"
                ]

                final_metrics.append(evaluation)

                if retrieval_status == "success":

                    successful_final_metrics.append(
                        evaluation
                    )

                discovery = result.get("discovery")

                if discovery is not None:

                    discovery_metrics.append(
                        discovery["evaluation"]
                    )

                acceptance = result.get("acceptance")

                if acceptance is not None:

                    acceptance_metrics.append(
                        acceptance["evaluation"]
                    )

        if result is None:

            continue

        assessment = (
            result
            if stage == "B4"
            else result.get("sufficiency")
        )

        if assessment is not None:

            sufficiency_metrics.append(
                assessment["evaluation"]
            )

        timing_success = (
            assessment_status == "success"
            if stage == "B4"
            else retrieval_status == "success"
        )

        if timing_success:

            for name, value in result.get(
                "timing", {}
            ).items():

                if name == "shared_discovery":

                    continue

                if (
                    type(value) in (int, float)
                    and value >= 0
                ):

                    timings.setdefault(
                        name, []
                    ).append(value)

        if (
            stage != "B4"
            and assessment is not None
            and assessment_status == "success"
        ):

            elapsed = assessment["timing"][
                "assessment_seconds"
            ]

            timings.setdefault(
                "assessment_seconds", []
            ).append(elapsed)

    sufficiency_summary = (
        summarize_sufficiency(
            sufficiency_metrics
        )
        if stage in {"B4", "B5"}
        else None
    )

    if sufficiency_summary is not None:

        joint_correct = sum(
            item["joint_correct"] is True
            for item in sufficiency_metrics
        )

        sufficiency_summary[
            "joint_success_per_scheduled_observation"
        ] = safe_ratio(
            joint_correct,
            len(observations),
        )

        sufficiency_summary[
            "missing_assessment_observations"
        ] = (
            len(observations)
            - len(sufficiency_metrics)
        )

    component_outcomes = [
        component_statuses(
            stage,
            observation["result"],
        )
        for observation in observations
    ]

    retrieval_counts = {
        status: sum(
            retrieval == status
            for retrieval, assessment
            in component_outcomes
        )
        for status in (
            "success",
            "degraded",
            "failed",
            "not_applicable",
        )
    }

    assessment_counts = {
        status: sum(
            assessment == status
            for retrieval, assessment
            in component_outcomes
        )
        for status in (
            "success",
            "degraded",
            "failed",
            "not_executed",
            "not_applicable",
        )
    }

    return {
        "retrieval_outcomes": retrieval_counts,
        "assessment_outcomes": assessment_counts,
        "scheduled": len(observations),
        "successful": len(successful),
        "failed": len(failed),
        "degraded": len(degraded),
        "success_rate": safe_ratio(
            len(successful),
            len(observations),
        ),
        "final_retrieval": (
            summarize_retrieval(final_metrics)
            if stage != "B4"
            else None
        ),
        "successful_final_retrieval": (
            summarize_retrieval(
                successful_final_metrics
            )
            if stage != "B4"
            else None
        ),
        "retrieval_by_category": (
            summarize_by_category(final_metrics)
            if stage != "B4"
            else None
        ),
        "discovery": (
            summarize_retrieval(discovery_metrics)
            if discovery_metrics
            else None
        ),
        "acceptance": (
            summarize_retrieval(acceptance_metrics)
            if acceptance_metrics
            else None
        ),
        "sufficiency": sufficiency_summary,
        "latency": {
            name: summarize_latency(values)
            for name, values in sorted(
                timings.items()
            )
        },
        "failed_retrievals_scored_as_empty": (
            retrieval_counts["failed"]
            if stage != "B4"
            else 0
        ),
    }


def summarize_run(
    observations,
    cases,
    stage,
):

    cases_by_id = {
        case["id"]: case
        for case in cases
    }

    grouped = {}

    for observation in observations:

        identifier = observation[
            "schedule"
        ]["configuration"]["identifier"]

        grouped.setdefault(
            identifier, []
        ).append(observation)

    return {
        "observations": len(observations),
        "successful": sum(
            item["status"] == "success"
            for item in observations
        ),
        "failed": sum(
            item["status"] == "failed"
            for item in observations
        ),
        "degraded": sum(
            item["status"] == "degraded"
            for item in observations
        ),
        "configurations": {
            identifier: summarize_configuration(
                items,
                cases_by_id,
                stage,
            )
            for identifier, items in sorted(
                grouped.items()
            )
        },
    }


def run_benchmark(
    settings,
    dataset,
    cases,
    stage,
    *,
    repetitions=3,
    configurations=None,
    production_factory=open_production_workspace,
    experimental_factory=open_experimental_execution,
    assessor_factory=create_assessor,
    checkpoint=None,
    progress=None,
):

    validate_local_settings(settings)

    fingerprint = validate_frozen_dataset(
        dataset
    )

    dataset_before = deepcopy(dataset)

    cases = list(cases)

    authoritative_cases = {
        case["id"]: case
        for case in dataset["cases"]
    }

    for case in cases:

        if authoritative_cases.get(
            case["id"]
        ) != case:

            raise ValueError(
                "Selected case differs from frozen dataset"
            )

    schedule = build_schedule(
        cases,
        stage,
        repetitions=repetitions,
        configurations=configurations,
    )

    cases_by_id = {
        case["id"]: case
        for case in cases
    }

    selected_configurations = {
        entry.configuration.identifier:
            entry.configuration
        for entry in schedule
    }

    representations = sorted({
        configuration.representation
        for configuration in
        selected_configurations.values()
        if configuration.representation is not None
    })

    assessor_ids = sorted({
        configuration.assessor
        for configuration in
        selected_configurations.values()
        if configuration.assessor is not None
    })

    observations = []
    initialization = []
    workspace_roots = []

    started = perf_counter()

    with ExitStack() as stack:

        production = None
        experiments = {}
        assessors = {}

        if stage == "B0":

            setup_started = perf_counter()

            isolated, service = stack.enter_context(
                production_factory(
                    settings,
                    dataset,
                )
            )

            workspace_roots.append(
                isolated.memory_database_path.parent
            )

            production = ProductionExecution(
                service,
                dataset,
            )

            warmup = production.execute(
                cases[0]
            )

            require_successful_warmup(warmup)

            initialization.append({
                "configuration": "production",
                "warmup": warmup,
                "elapsed_seconds": (
                    perf_counter() - setup_started
                ),
            })

        for identifier in representations:

            setup_started = perf_counter()

            execution = stack.enter_context(
                experimental_factory(
                    settings,
                    dataset,
                    identifier,
                )
            )

            workspace_roots.append(
                execution.workspace.settings
                .memory_database_path.parent
            )

            experiments[identifier] = execution

            synchronization = execution.synchronize()

            warmup = execution.execute(
                cases[0],
                "A0",
            )

            require_successful_warmup(warmup)

            initialization.append({
                "configuration": identifier,
                "synchronization": synchronization,
                "warmup": warmup,
                "elapsed_seconds": (
                    perf_counter() - setup_started
                ),
            })

        for identifier in assessor_ids:

            setup_started = perf_counter()

            assessor = assessor_factory(
                identifier,
                settings,
            )

            assessors[identifier] = assessor

            # Choose nonempty evidence so that S1
            # actually performs a model inference.

            warmup_case = next(
                case
                for case in dataset["cases"]
                if case["relevant_keys"]
            )

            warmup = execute_assessment(
                assessor,
                dataset,
                warmup_case,
                reference_evidence_keys(
                    dataset,
                    warmup_case,
                ),
            )

            if warmup["status"] not in {
                "success",
                "degraded",
            }:

                raise RuntimeError(
                    "Unexpected assessor warmup status"
                )

            initialization.append({
                "configuration": identifier,
                "warmup": warmup,
                "elapsed_seconds": (
                    perf_counter() - setup_started
                ),
            })

        measured_started = perf_counter()

        current_block = None
        pools = {}

        for entry in schedule:

            block = (
                entry.repetition,
                entry.case_id,
            )

            if block != current_block:

                pools.clear()

                current_block = block

            case = cases_by_id[entry.case_id]

            observation_started = perf_counter()

            result = None
            error_type = None

            try:

                result = execute_observation(
                    entry,
                    case,
                    dataset,
                    production,
                    experiments,
                    assessors,
                    pools,
                )

                retrieval_status, assessment_status = (
                    component_statuses(stage, result)
                )

                status = overall_component_status(
                    retrieval_status,
                    assessment_status,
                )

                error_type = result.get(
                    "assessment_error_type"
                )

            except Exception as exc:

                status = "failed"

                error_type = type(exc).__name__

                retrieval_status, assessment_status = (
                    component_statuses(stage, None)
                )

            observation = {
                "schedule": entry.to_dict(),
                "status": status,
                "retrieval_status": retrieval_status,
                "assessment_status": assessment_status,
                "assessment_error_type": (
                    error_type
                    if assessment_status == "failed"
                    else None
                ),
                "error_type": error_type,
                "result": result,
                "runner_elapsed_seconds": (
                    perf_counter()
                    - observation_started
                ),
            }

            observations.append(observation)

            if checkpoint is not None:

                checkpoint(observation)

            if progress is not None:

                progress(
                    len(observations),
                    len(schedule),
                    observation,
                )

        measured_seconds = (
            perf_counter() - measured_started
        )

    cleanup_passed = all(
        not root.exists()
        for root in workspace_roots
    )

    checks = {
        "dataset_unchanged": (
            dataset == dataset_before
            and dataset_fingerprint(dataset)
            == fingerprint
        ),
        "workspace_cleanup": cleanup_passed,
        "schedule_completed": (
            len(observations) == len(schedule)
        ),
        "sequence_preserved": (
            [
                item["schedule"]["sequence"]
                for item in observations
            ]
            == list(range(1, len(schedule) + 1))
        ),
        # Reaching this point means the workspace
        # context managers completed their integrity
        # checks without raising an exception.
        "workspace_integrity_checks_completed": True,
    }

    summary = summarize_run(
        observations,
        cases,
        stage,
    )

    execution_passed = (
        all(checks.values())
        and summary["failed"] == 0
        and summary["degraded"] == 0
    )

    comparison_execution_passed = (
        all(checks.values())
        and all(
            comparison_observation_passed(observation)
            for observation in observations
        )
    )

    return {
        "comparison_execution_passed": (
            comparison_execution_passed
        ),
        "runner_version": RUNNER_VERSION,
        "stage": stage,
        "dataset_fingerprint": fingerprint,
        "repetitions": repetitions,
        "case_count": len(cases),
        "schedule_count": len(schedule),
        "execution_passed": execution_passed,
        "checks": checks,
        "initialization": initialization,
        "summary": summary,
        "observations": observations,
        "measured_seconds": measured_seconds,
        "elapsed_seconds": (
            perf_counter() - started
        ),
    }
