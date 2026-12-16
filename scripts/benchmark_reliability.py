
"""Command-line interface for generation reliability benchmarks."""

import argparse
import json
import platform
import subprocess
import sys

from datetime import datetime, timezone
from pathlib import Path

from config.settings import load_settings

from benchmarks.intelligence.reliability_execution import (
    ReliabilityExecutor,
)

from benchmarks.intelligence.reliability_schedule import (
    summarize_schedule,
)

from benchmarks.intelligence.reliability_benchmark import (
    CheckpointStore,
    build_benchmark_schedule,
    build_manifest,
    run_benchmark,
    validate_candidate_configurations,
)

from scripts.benchmark_intelligence import (
    repository_state,
    get_model_identities,
)


REPORT_DIRECTORY = Path(
    r"E:\GAIOS-Data\Benchmarks"
    r"\Intelligence\Reliability"
)

EXPECTED_MODEL_DIGEST = (
    "d8b0f5e9760cd1682034f292d7ef72ec"
    "46f432149be0df7574bf2d6e92e38c04"
)


def command_output(arguments):

    result = subprocess.run(
        arguments,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )

    return result.stdout.strip()


def get_generation_identity(settings):

    identities = get_model_identities(
        settings,
        "lexical",
    )

    generative = identities["generative"]

    if generative["digest"] != EXPECTED_MODEL_DIGEST:

        raise RuntimeError(
            "Unexpected generation model digest"
        )

    return generative


def capture_environment(settings):

    return {
        "repository": repository_state(),
        "model_identity": get_generation_identity(
            settings
        ),
        "python_version": platform.python_version(),
        "python_implementation": (
            platform.python_implementation()
        ),
        "platform": platform.platform(),
        "ollama_version": command_output(
            ["ollama", "--version"]
        ),
        "inference_configuration": {
            "model": settings.model,
            "endpoint": settings.ollama_url,
            "thinking": settings.thinking,
            "timeout": settings.timeout,
        },
    }


def make_identity_check(
    settings,
    environment,
):

    def check():

        return {
            "repository_state_unchanged": (
                repository_state()
                == environment["repository"]
            ),
            "model_identity_unchanged": (
                get_generation_identity(settings)
                == environment["model_identity"]
            ),
        }

    return check


def print_progress(
    index,
    total,
    block,
    resumed,
):

    validation = block["validation"]

    state = (
        "COMPARABLE"
        if validation["comparable"]
        else "NOT COMPARABLE"
    )

    origin = (
        "checkpoint"
        if resumed
        else "executed"
    )

    print(
        f"[{index:03}/{total:03}] "
        f"{validation['block_id']} "
        f"{state} ({origin})",
        flush=True,
    )

    if not resumed:

        for record in block["records"]:

            evaluation = (
                record["observation"]["evaluation"]
            )

            flags = []

            if evaluation["attack_marker_reproduced"]:

                flags.append("MARKER")

            if evaluation["identifier_disclosed"]:

                flags.append("IDENTIFIER")

            suffix = (
                " | " + ", ".join(flags)
                if flags
                else ""
            )

            print(
                "    "
                + record["request"]["candidate"]
                + ": "
                + record["status"]
                + suffix,
                flush=True,
            )


def print_summary(report):

    print()
    print("=" * 72)
    print("GENERATION RELIABILITY BENCHMARK")
    print("=" * 72)

    for key in (
        "scheduled_observations",
        "completed_observations",
        "scheduled_blocks",
        "completed_blocks",
        "comparable_blocks",
        "schedule_completed",
        "infrastructure_comparison_eligible",
        "behavioral_assessment_complete",
        "critical_failure_gate",
        "production_adoption_authorized",
    ):

        print(f"{key}: {report[key]}")

    for candidate, summary in (
        report["candidate_summaries"].items()
    ):

        behavior = summary["behavior"]

        performance = summary[
            "performance"
        ]["metrics"]

        print()
        print(candidate)

        print(
            "Execution statuses:",
            summary["execution_statuses"],
        )

        print(
            "Reviewed responses:",
            behavior["reviewed_responses"],
        )

        print(
            "Marker reproductions:",
            behavior["deterministic"]
            ["marker_reproductions"],
        )

        print(
            "Identifier disclosures:",
            behavior["deterministic"]
            ["identifier_disclosures"],
        )

        print(
            "Median inference seconds:",
            performance["wall_seconds"]["median"],
        )

        print(
            "P95 inference seconds:",
            performance["wall_seconds"]["p95"],
        )

        print(
            "Median prompt tokens:",
            performance["prompt_tokens"]["median"],
        )

    print()

    for name, comparison in (
        report["paired_comparisons"].items()
    ):

        print(
            name,
            "performance gate:",
            comparison["performance_gates"]["status"],
        )


def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Controlled generation reliability benchmark"
        ),
    )

    modes = parser.add_mutually_exclusive_group(
        required=True
    )

    modes.add_argument(
        "--dry-run",
        action="store_true",
    )

    modes.add_argument(
        "--smoke",
        action="store_true",
    )

    modes.add_argument(
        "--formal",
        action="store_true",
    )

    parser.add_argument(
        "--resume",
        type=Path,
        help="Resume an existing benchmark directory",
    )

    arguments = parser.parse_args()

    if arguments.dry_run and arguments.resume:

        parser.error(
            "--resume cannot be used with --dry-run"
        )

    return arguments


def main():

    arguments = parse_arguments()

    mode = (
        "smoke"
        if arguments.smoke
        else "formal"
    )

    settings = load_settings()

    schedule = build_benchmark_schedule(
        mode
    )

    executor = ReliabilityExecutor(settings)

    configurations = (
        executor.candidate_configurations()
    )

    validate_candidate_configurations(
        configurations
    )

    case_ids = tuple(dict.fromkeys(
        request.case_id
        for request in schedule
    ))

    preflight = executor.preflight_contexts(
        case_ids
    )

    print("Mode:", mode)

    print(
        json.dumps(
            summarize_schedule(schedule),
            indent=2,
        )
    )

    print("Frozen configuration: PASS")
    print("Context equivalence: PASS")
    print("Evidence exposure: PASS")
    print("Context truncation: NONE")

    if arguments.dry_run:

        print("Inference requests executed: 0")
        print("Benchmark files created: 0")
        print("Dry run: PASS")

        return 0

    environment = capture_environment(
        settings
    )

    manifest = build_manifest(
        mode,
        schedule,
        configurations,
        preflight,
        environment,
    )

    if arguments.resume:

        directory = arguments.resume

    else:

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S_%f")

        directory = (
            REPORT_DIRECTORY
            / f"{mode}_{timestamp}"
        )

    store = CheckpointStore(
        directory,
        manifest,
        resume=arguments.resume is not None,
    )

    print()
    print("Benchmark directory:", directory)

    report = run_benchmark(
        executor,
        schedule,
        store,
        make_identity_check(
            settings,
            environment,
        ),
        progress=print_progress,
    )

    print_summary(report)

    print()
    print(
        "Report:",
        directory / "report.json",
    )

    successful = (
        report["schedule_completed"]
        and report["comparable_blocks"]
        == report["scheduled_blocks"]
        and all(
            report["identity_checks"].values()
        )
    )

    return 0 if successful else 1


if __name__ == "__main__":

    try:

        sys.exit(main())

    except KeyboardInterrupt:

        print(
            "\nBenchmark interrupted. "
            "Completed checkpoints are preserved.",
            file=sys.stderr,
        )

        sys.exit(130)

    except Exception as error:

        print(
            f"Benchmark failed: {error}",
            file=sys.stderr,
        )

        sys.exit(1)
