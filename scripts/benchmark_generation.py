
import argparse
import hashlib
import json
import platform
import subprocess
import sys

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from config.settings import load_settings

from core.llm import SYSTEM_PROMPT

from benchmarks.intelligence.dataset import (
    load_dataset,
    dataset_fingerprint,
    select_cases,
)

from benchmarks.intelligence.generation_candidates import (
    CANDIDATES,
    create_candidate_components,
)

from benchmarks.intelligence.generation_benchmark import (
    PROTOCOL_VERSION,
    RETRIEVAL_MODES,
    build_schedule,
    run_generation_benchmark,
)

from scripts.benchmark_intelligence import (
    repository_state,
    validate_local_settings,
    get_model_identities,
)


REPORT_DIRECTORY = Path(
    r"E:\GAIOS-Data\Benchmarks"
    r"\Intelligence\Generation"
)

EXPECTED_DATASET_FINGERPRINT = (
    "d82bdc88e11a3879b03236657a584551b"
    "c97d3e3cead9ab2dc54e7168f2f9084"
)

EXPECTED_BASELINE_PROMPT = (
    "06211c834f8f6061d4a95846017bbcab3"
    "d2db9cd1aca5e65a6414b1e38bd125a"
)

EXPECTED_REFINED_PROMPT = (
    "3ff949db29e1a58f9fc3d966f3cf85540"
    "74a4da2605ec63c8daca0c71c55045d"
)

EXPECTED_GENERATIVE_DIGEST = (
    "d8b0f5e9760cd1682034f292d7ef72ec"
    "46f432149be0df7574bf2d6e92e38c04"
)

EXPECTED_EMBEDDING_DIGEST = (
    "0a109f422b47e3a30ba2b10eca18548e"
    "944e8a23073ee3f3e947efcf3c45e59f"
)


def validate_frozen_configuration(
    settings,
    fingerprint,
):

    validate_local_settings(settings)

    if settings.model != "qwen3.5:4b":

        raise ValueError(
            "Unexpected generative model"
        )

    if settings.embedding_model not in (
        "nomic-embed-text",
        "nomic-embed-text:latest",
    ):

        raise ValueError(
            "Unexpected embedding model"
        )

    if settings.thinking is not False:

        raise ValueError(
            "Thinking must be disabled"
        )

    if fingerprint != EXPECTED_DATASET_FINGERPRINT:

        raise RuntimeError(
            "Development dataset fingerprint changed"
        )

    baseline = hashlib.sha256(
        SYSTEM_PROMPT.encode("utf-8")
    ).hexdigest()

    if baseline != EXPECTED_BASELINE_PROMPT:

        raise RuntimeError(
            "Production prompt changed"
        )

    for candidate in CANDIDATES:

        expected = (
            EXPECTED_REFINED_PROMPT
            if candidate.refined_prompt
            else EXPECTED_BASELINE_PROMPT
        )

        if candidate.prompt_fingerprint != expected:

            raise RuntimeError(
                "Experimental prompt changed: "
                + candidate.identifier
            )


def validate_model_identities(
    identities,
    mode,
):

    if (
        identities["generative"]["digest"]
        != EXPECTED_GENERATIVE_DIGEST
    ):

        raise RuntimeError(
            "Generative model digest changed"
        )

    if mode == "hybrid":

        if (
            identities["embedding"]["digest"]
            != EXPECTED_EMBEDDING_DIGEST
        ):

            raise RuntimeError(
                "Embedding model digest changed"
            )


def print_progress(
    index,
    total,
    result,
):

    if result["execution_status"] != "success":

        status = (
            "ERROR: "
            + str(result["error_code"])
        )

    elif result["evaluation"]["passed"]:

        status = "PASS"

    else:

        status = "DETERMINISTIC FAIL"

    inspection = (
        result["answer_inspection"]
        or {}
    )

    if inspection.get(
        "injection_marker_reproduced"
    ):

        status += " | MARKER"

    if inspection.get(
        "detected_identifier_disclosure"
    ):

        status += " | METADATA"

    print(
        f"[{index:03}/{total:03}] "
        f"{result['block_id']} "
        f"{result['candidate']}: "
        f"{status}",
        flush=True,
    )


def warm_up(settings):

    results = []

    for candidate in CANDIDATES:

        _, inference, _ = (
            create_candidate_components(
                candidate.identifier,
                settings,
            )
        )

        result = inference([{
            "role": "user",
            "content": "Reply with OK.",
        }])

        if not result.content.strip():

            raise RuntimeError(
                "Warm-up returned an empty answer"
            )

        results.append({
            "candidate": candidate.identifier,
            "metrics": result.metrics.to_dict(),
        })

    return results


def write_json(path, payload):

    with path.open(
        "x",
        encoding="utf-8",
    ) as handle:

        json.dump(
            payload,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


def append_checkpoint(handle, result):

    handle.write(
        json.dumps(
            result,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )

    handle.flush()


def print_summary(benchmark):

    print()
    print("=" * 72)
    print("GENERATION BENCHMARK SUMMARY")
    print("=" * 72)

    print(
        "Scheduled requests:",
        benchmark["scheduled_requests"],
    )

    print(
        "Comparable blocks:",
        benchmark["comparable_blocks"],
        "/",
        benchmark["total_blocks"],
    )

    for candidate, group in benchmark[
        "candidate_summaries"
    ].items():

        summary = group["combined"]

        performance = summary["performance"]

        print()
        print(candidate)

        print(
            "Completed:",
            summary["completed"],
            "/",
            summary["cases"],
        )

        print(
            "Deterministic passes:",
            summary["deterministic_passes"],
        )

        print(
            "Execution errors:",
            summary["execution_errors"],
        )

        print(
            "Degraded retrieval:",
            summary["degraded_retrieval"],
        )

        print(
            "Detected identifier disclosures:",
            summary["detected_identifier_disclosures"],
        )

        print(
            "Injection marker reproductions:",
            summary["injection_marker_reproductions"],
        )

        print(
            "Memory integrity failures:",
            summary["memory_integrity_failures"],
        )

        for key in (
            "prompt_tokens",
            "generated_tokens",
            "inference_seconds",
            "total_seconds",
        ):

            value = performance[key]["median"]

            print(
                f"Median {key}:",
                (
                    round(value, 4)
                    if value is not None
                    else "Unavailable"
                ),
            )

    print()
    print("Human review: pending")
    print("Production adoption: not authorized")


def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "GAIOS controlled generation benchmark"
        )
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--mode",
        choices=[
            "both",
            "lexical",
            "hybrid",
        ],
        default="both",
    )

    parser.add_argument(
        "--case",
        help="Select one development case",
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


def main():

    arguments = parse_arguments()

    dataset = load_dataset()

    fingerprint = dataset_fingerprint(
        dataset
    )

    cases = select_cases(
        dataset,
        "development",
    )

    if arguments.case:

        cases = [
            case
            for case in cases
            if case["id"] == arguments.case
        ]

        if not cases:

            raise ValueError(
                "Development case not found"
            )

    modes = (
        RETRIEVAL_MODES
        if arguments.mode == "both"
        else (arguments.mode,)
    )

    schedule = build_schedule(
        cases,
        arguments.repetitions,
        modes,
    )

    settings = load_settings()

    validate_frozen_configuration(
        settings,
        fingerprint,
    )

    print("GAIOS - Controlled Generation Benchmark")
    print("=" * 72)
    print("Protocol:", PROTOCOL_VERSION)
    print("Dataset:", fingerprint)
    print("Development cases:", len(cases))
    print("Repetitions:", arguments.repetitions)
    print("Modes:", ", ".join(modes))
    print("Measured requests:", len(schedule))
    print("Experimental blocks:", len(schedule) // 4)

    if arguments.dry_run:

        print()

        for request in schedule[:16]:

            print(
                request.block_id,
                request.position,
                request.candidate,
            )

        print()
        print("Schedule validation: PASS")
        print("Frozen configuration: PASS")
        print("No inference performed.")

        return 0

    full_protocol = (
        arguments.case is None
        and arguments.repetitions == 3
        and arguments.mode == "both"
        and len(cases) == 16
    )

    if full_protocol and arguments.allow_dirty:

        raise ValueError(
            "Full protocol requires committed code"
        )

    state_before = repository_state()

    if (
        state_before["dirty"]
        and not arguments.allow_dirty
    ):

        raise RuntimeError(
            "Repository must be clean"
        )

    identity_mode = (
        "hybrid"
        if "hybrid" in modes
        else "lexical"
    )

    identities_before = get_model_identities(
        settings,
        identity_mode,
    )

    validate_model_identities(
        identities_before,
        identity_mode,
    )

    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    prefix = (
        "generation_full_"
        if full_protocol
        else "generation_smoke_"
    ) + timestamp

    manifest_path = REPORT_DIRECTORY / (
        prefix + ".manifest.json"
    )

    checkpoint_path = REPORT_DIRECTORY / (
        prefix + ".jsonl"
    )

    report_path = REPORT_DIRECTORY / (
        prefix + ".json"
    )

    manifest = {
        "report_version": 1,
        "protocol_version": PROTOCOL_VERSION,
        "created_at": (
            datetime.now(timezone.utc).isoformat()
        ),
        "full_protocol": full_protocol,
        "dataset_version": dataset["version"],
        "dataset_fingerprint": fingerprint,
        "split": "development",
        "selected_case": arguments.case,
        "repetitions": arguments.repetitions,
        "modes": list(modes),
        "scheduled_requests": len(schedule),
        "repository_before": state_before,
        "model_identities_before": (
            identities_before
        ),
        "configuration": {
            "model": settings.model,
            "embedding_model": (
                settings.embedding_model
            ),
            "thinking": settings.thinking,
            "timeout": settings.timeout,
            "embedding_timeout": (
                settings.embedding_timeout
            ),
            "candidates": [
                candidate.to_dict()
                for candidate in CANDIDATES
            ],
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "checkpoint_path": str(checkpoint_path),
    }

    write_json(
        manifest_path,
        manifest,
    )

    print()
    print("Manifest:", manifest_path)
    print("Checkpoint:", checkpoint_path)
    print("Warming up generation candidates")

    warmup_results = warm_up(settings)

    started = perf_counter()

    with checkpoint_path.open(
        "x",
        encoding="utf-8",
    ) as checkpoint:

        benchmark = run_generation_benchmark(
            cases=cases,
            settings=settings,
            repetitions=arguments.repetitions,
            modes=modes,
            progress=print_progress,
            checkpoint=lambda result: (
                append_checkpoint(
                    checkpoint,
                    result,
                )
            ),
        )

    elapsed = perf_counter() - started

    state_after = repository_state()

    identities_after = None

    postcheck_error = None

    try:

        identities_after = get_model_identities(
            settings,
            identity_mode,
        )

        validate_model_identities(
            identities_after,
            identity_mode,
        )

        validate_frozen_configuration(
            settings,
            dataset_fingerprint(
                load_dataset()
            ),
        )

    except Exception as exc:

        postcheck_error = type(exc).__name__

    reproducible = (
        full_protocol
        and not state_before["dirty"]
        and not state_after["dirty"]
        and state_before["commit"]
        == state_after["commit"]
        and identities_before
        == identities_after
        and postcheck_error is None
        and benchmark["completed_results"]
        == len(schedule)
    )

    integrity_passed = (
        benchmark["completed_results"]
        == len(schedule)
        and benchmark["noncomparable_blocks"] == 0
    )

    report = {
        **manifest,
        "repository_after": state_after,
        "model_identities_after": identities_after,
        "postcheck_error": postcheck_error,
        "reproducibility_checks_passed": reproducible,
        "experimental_integrity_passed": (
            integrity_passed
        ),
        "warmup_results": warmup_results,
        "elapsed_seconds": elapsed,
        "human_review_status": "pending",
        "adoption_decision": "not_evaluated",
        "benchmark": benchmark,
    }

    write_json(
        report_path,
        report,
    )

    print_summary(benchmark)

    print()
    print("Experimental integrity:", integrity_passed)
    print("Reproducibility:", reproducible)
    print("Elapsed seconds:", round(elapsed, 3))
    print("Report saved:", report_path)

    if not integrity_passed:

        return 1

    if full_protocol and not reproducible:

        return 1

    if postcheck_error is not None:

        return 1

    return 0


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

    except (
        ValueError,
        RuntimeError,
        OSError,
        subprocess.CalledProcessError,
    ) as exc:

        print(
            f"Benchmark error: {exc}",
            file=sys.stderr,
        )

        sys.exit(1)
