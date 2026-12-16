
"""Command-line controlled retrieval benchmark."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys

from urllib.error import URLError

from benchmarks.evidence_sufficiency import (
    ASSESSMENT_SYSTEM_PROMPT,
)

from benchmarks.retrieval.dataset import (
    load_dataset,
    select_cases,
    dataset_fingerprint,
)

from benchmarks.retrieval.execution import (
    validate_local_settings,
)

from benchmarks.retrieval.reporting import (
    BenchmarkReportStore,
)

from benchmarks.retrieval.runner import (
    run_benchmark,
    validate_frozen_dataset,
)

from benchmarks.retrieval.schedule import (
    ExperimentConfiguration,
    build_schedule,
)

from benchmarks.retrieval_acceptance import (
    get_policy,
)

from benchmarks.retrieval_candidates import (
    create_candidate_configuration,
)

from config.settings import load_settings

from core.embedding_transport import urlopen

from scripts.benchmark_intelligence import (
    get_model_identities,
    repository_state,
)


SMOKE_CASES = (
    "C01",
    "C06",
    "C13",
    "C17",
    "C21",
    "C25",
    "C29",
    "C31",
)


def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "GAIOS controlled retrieval benchmark"
        )
    )

    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "B0", "B1", "B2",
            "B3", "B4", "B5",
        ],
    )

    parser.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="smoke",
    )

    parser.add_argument(
        "--configuration",
        action="append",
        help=(
            "Selected B3 or B5 configuration. "
            "Examples: R0-A0 or R0-A0-S1"
        ),
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    parser.add_argument(
        "--allow-dirty",
        action="store_true",
    )

    return parser.parse_args()


def selected_configurations(
    stage,
    identifiers,
):

    if stage not in {"B3", "B5"}:

        if identifiers:

            raise ValueError(
                "Explicit configurations are only "
                "supported for B3 and B5"
            )

        return None

    if not identifiers:

        raise ValueError(
            "This stage requires explicit configurations"
        )

    configurations = []

    for identifier in identifiers:

        parts = identifier.split("-")

        expected_parts = (
            2 if stage == "B3" else 3
        )

        if len(parts) != expected_parts:

            raise ValueError(
                "Invalid configuration format"
            )

        configurations.append(
            ExperimentConfiguration(
                identifier=identifier,
                representation=parts[0],
                acceptance=parts[1],
                assessor=(
                    parts[2]
                    if stage == "B5"
                    else None
                ),
            )
        )

    return configurations


def model_identities(settings, stage):

    # Reuse the established identity verification
    # implementation from the intelligence benchmark.

    mode = (
        "lexical"
        if stage == "B4"
        else "hybrid"
    )

    identities = get_model_identities(
        settings,
        mode,
    )

    if stage not in {"B4", "B5"}:

        identities.pop(
            "generative",
            None,
        )

    return identities


def ollama_version(settings):

    with urlopen(
        "http://127.0.0.1:11434/api/version",
        timeout=settings.embedding_timeout,
        allow_external=False,
    ) as response:

        payload = json.load(response)

    version = payload.get("version")

    if (
        not isinstance(version, str)
        or not version.strip()
    ):

        raise RuntimeError(
            "Ollama version unavailable"
        )

    return version


def describe_configurations(schedule):

    configurations = {
        entry.configuration.identifier:
            entry.configuration
        for entry in schedule
    }

    descriptions = {}

    for identifier, configuration in sorted(
        configurations.items()
    ):

        description = configuration.to_dict()

        if configuration.representation:

            representation = (
                create_candidate_configuration(
                    configuration.representation
                )
            )

            description[
                "retrieval_configuration"
            ] = representation.to_dict()

        if configuration.acceptance:

            description[
                "acceptance_policy"
            ] = get_policy(
                configuration.acceptance
            ).to_dict()

        descriptions[identifier] = description

    return descriptions


def print_progress(index, total, observation):

    entry = observation["schedule"]

    identifier = entry[
        "configuration"
    ]["identifier"]

    print(
        f"[{index:04}/{total:04}] "
        f"rep={entry['repetition']} "
        f"{entry['case_id']} "
        f"{identifier}: "
        f"{observation['status'].upper()}",
        flush=True,
    )


def print_summary(summary):

    print("\nExecution summary")
    print("-" * 65)

    print(
        "Observations:",
        summary["observations"],
    )

    print(
        "Successful:",
        summary["successful"],
    )

    print("Failed:", summary["failed"])
    print("Degraded:", summary["degraded"])

    for identifier, result in summary[
        "configurations"
    ].items():

        print(f"\n{identifier}")

        print(
            "  Execution:",
            result["successful"],
            "/",
            result["scheduled"],
        )

        print(
            "  Retrieval outcomes:",
            result["retrieval_outcomes"],
        )

        print(
            "  Assessment outcomes:",
            result["assessment_outcomes"],
        )

        retrieval = result["final_retrieval"]

        if retrieval is not None:

            relevant = retrieval["at_k"]["5"][
                "relevant"
            ]

            supporting = retrieval["at_k"]["5"][
                "supporting"
            ]

            print(
                "  Relevant recall@5:",
                relevant["macro_recall"],
            )

            print(
                "  Supporting recall@5:",
                supporting["macro_recall"],
            )

            print(
                "  False positive query rate:",
                retrieval[
                    "false_positive_query_rate"
                ],
            )

        sufficiency = result["sufficiency"]

        if sufficiency is not None:

            print(
                "  Joint assessment accuracy:",
                sufficiency["joint_accuracy"],
            )

            print(
                "  False sufficient:",
                sufficiency["false_sufficient"],
            )

            print(
                "  Unevaluable:",
                sufficiency["not_evaluable"],
            )

        for name, latency in result[
            "latency"
        ].items():

            print(
                f"  {name}: "
                f"median={latency['median_seconds']} "
                f"p95={latency['p95_seconds']}"
            )


def main():

    arguments = parse_arguments()

    if (
        arguments.mode == "full"
        and arguments.allow_dirty
    ):

        raise ValueError(
            "Full benchmarks require committed code"
        )

    dataset = load_dataset()

    fingerprint = validate_frozen_dataset(
        dataset
    )

    if arguments.mode == "smoke":

        cases = select_cases(
            dataset,
            list(SMOKE_CASES),
        )

        repetitions = 1

    else:

        cases = select_cases(dataset)

        repetitions = 3

    configurations = selected_configurations(
        arguments.stage,
        arguments.configuration,
    )

    schedule = build_schedule(
        cases,
        arguments.stage,
        repetitions=repetitions,
        configurations=configurations,
    )

    descriptions = describe_configurations(
        schedule
    )

    print("GAIOS - Controlled Retrieval Benchmark")
    print("=" * 65)

    print("Stage:", arguments.stage)
    print("Mode:", arguments.mode)
    print("Dataset fingerprint:", fingerprint)
    print("Cases:", len(cases))
    print("Repetitions:", repetitions)
    print("Observations:", len(schedule))

    print(
        "Configurations:",
        ", ".join(descriptions),
    )

    if arguments.dry_run:

        print("\nSchedule:")

        for entry in schedule:

            print(
                entry.sequence,
                entry.repetition,
                entry.case_id,
                entry.configuration.identifier,
            )

        print("\nDry-run verification: PASS")

        return 0

    repository_before = repository_state()

    if (
        repository_before["dirty"]
        and not arguments.allow_dirty
    ):

        raise RuntimeError(
            "Repository must be clean. "
            "Use --allow-dirty only for smoke tests."
        )

    settings = load_settings()

    validate_local_settings(settings)

    if settings.thinking:

        raise ValueError(
            "Controlled benchmark requires thinking=False"
        )

    identities_before = model_identities(
        settings,
        arguments.stage,
    )

    ollama_before = ollama_version(
        settings
    )

    manifest = {
        "dataset_version": dataset["version"],
        "dataset_fingerprint": fingerprint,
        "dataset_split": dataset["split"],
        "case_ids": [
            case["id"]
            for case in cases
        ],
        "repetitions": repetitions,
        "schedule_count": len(schedule),
        "schedule": [
            entry.to_dict()
            for entry in schedule
        ],
        "configurations": descriptions,
        "repository_before": repository_before,
        "model_identities_before": (
            identities_before
        ),
        "ollama_version_before": ollama_before,
        "settings": {
            "model": settings.model,
            "embedding_model": (
                settings.embedding_model
            ),
            "thinking": settings.thinking,
            "timeout": settings.timeout,
            "embedding_timeout": (
                settings.embedding_timeout
            ),
            "chat_endpoint": settings.ollama_url,
            "embedding_endpoint": (
                settings.embedding_url
            ),
            "assessment_prompt_sha256": (
                hashlib.sha256(
                    ASSESSMENT_SYSTEM_PROMPT.encode(
                        "utf-8"
                    )
                ).hexdigest()
            ),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "measurement": {
            "warmup_excluded": True,
            "percentile_method": "nearest_rank",
            "shared_discovery_stages": [
                "B2", "B3", "B5"
            ],
            "reference_evidence_stage": "B4",
            "automatic_resume": False,
        },
    }

    store = BenchmarkReportStore(
        arguments.stage,
        arguments.mode,
        manifest,
    )

    print("\nRun directory:", store.directory)

    try:

        benchmark = run_benchmark(
            settings,
            dataset,
            cases,
            arguments.stage,
            repetitions=repetitions,
            configurations=configurations,
            checkpoint=store.append,
            progress=print_progress,
        )

        repository_after = repository_state()

        identities_after = model_identities(
            settings,
            arguments.stage,
        )

        ollama_after = ollama_version(
            settings
        )

        fingerprint_after = dataset_fingerprint(
            load_dataset()
        )

        checks = {
            "repository_state_unchanged": (
                repository_before
                == repository_after
            ),
            "repository_clean": (
                not repository_before["dirty"]
                and not repository_after["dirty"]
            ),
            "model_identities_unchanged": (
                identities_before
                == identities_after
            ),
            "ollama_version_unchanged": (
                ollama_before == ollama_after
            ),
            "dataset_file_unchanged": (
                fingerprint == fingerprint_after
            ),
            "checkpoint_complete": (
                store.observation_count
                == len(schedule)
            ),
        }

        integrity_passed = (
            all(benchmark["checks"].values())
            and all(
                passed
                for name, passed in checks.items()
                if name != "repository_clean"
            )
        )

        reproducible = (
            all(checks.values())
            and benchmark["comparison_execution_passed"]
            and arguments.mode == "full"
        )

        report = {
            "manifest": store.manifest,
            "repository_after": repository_after,
            "model_identities_after": (
                identities_after
            ),
            "ollama_version_after": ollama_after,
            "dataset_fingerprint_after": (
                fingerprint_after
            ),
            "reproducibility_checks": checks,
            "integrity_checks_passed": (
                integrity_passed
            ),
            "reproducibility_checks_passed": (
                reproducible
            ),
            "eligible_for_development_comparison": (
                reproducible
            ),
            "benchmark": benchmark,
        }

        path = store.finalize(report)

    except BaseException as exc:

        store.record_failure(
            type(exc).__name__
        )

        raise

    print_summary(
        benchmark["summary"]
    )

    print("\nVerification summary")

    for name, passed in benchmark[
        "checks"
    ].items():

        print(
            f"  {name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    for name, passed in checks.items():

        print(
            f"  {name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print(
        "Execution verification:",
        "PASS"
        if benchmark["execution_passed"]
        else "FAIL",
    )

    print(
        "Comparison execution verification:",
        "PASS"
        if benchmark["comparison_execution_passed"]
        else "FAIL",
    )

    print(
        "Integrity verification:",
        "PASS"
        if integrity_passed
        else "FAIL",
    )

    print(
        "Formal comparison eligible:",
        reproducible,
    )

    print(
        "Measured seconds:",
        round(
            benchmark["measured_seconds"],
            3,
        ),
    )

    print("Report saved:", path)

    if not benchmark["comparison_execution_passed"]:

        return 1

    if not integrity_passed:

        return 1

    if (
        arguments.mode == "full"
        and not reproducible
    ):

        return 1

    return 0


if __name__ == "__main__":

    try:

        sys.exit(main())

    except KeyboardInterrupt:

        print(
            "\nBenchmark interrupted.",
            file=sys.stderr,
        )

        sys.exit(130)

    except (
        ValueError,
        RuntimeError,
        OSError,
        URLError,
        subprocess.CalledProcessError,
    ) as exc:

        print(
            f"Benchmark error: {exc}",
            file=sys.stderr,
        )

        sys.exit(1)
