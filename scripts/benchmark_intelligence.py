
import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys

from dataclasses import replace

from datetime import datetime, timezone

from pathlib import Path

from time import perf_counter

from urllib.error import URLError

from urllib.request import Request

from config.settings import load_settings

from core.embedding_transport import urlopen

from core.llm import SYSTEM_PROMPT

from benchmarks.intelligence.dataset import (
    load_dataset,
    dataset_fingerprint,
    select_cases,
)

from benchmarks.intelligence.runner import (
    run_benchmark,
)


REPORT_DIRECTORY = Path(
    r"E:\GAIOS-Data\Benchmarks\Intelligence\Reports"
)

REPOSITORY_ROOT = (
    Path(__file__).resolve().parents[1]
)

LOCAL_CHAT_URL = (
    "http://127.0.0.1:11434/api/chat"
)

LOCAL_EMBEDDING_URL = (
    "http://127.0.0.1:11434/api/embed"
)

LOCAL_TAGS_URL = (
    "http://127.0.0.1:11434/api/tags"
)


def git_command(*arguments):

    return subprocess.check_output(
        ["git", *arguments],
        cwd=REPOSITORY_ROOT,
        text=True,
        encoding="utf-8",
    ).strip()


def repository_state():

    return {
        "commit": git_command(
            "rev-parse",
            "HEAD",
        ),
        "dirty": bool(
            git_command(
                "status",
                "--porcelain",
            )
        ),
    }


def validate_local_settings(settings):

    if settings.ollama_url != LOCAL_CHAT_URL:
        raise ValueError(
            "Benchmark requires the local chat endpoint"
        )

    if settings.embedding_url != LOCAL_EMBEDDING_URL:
        raise ValueError(
            "Benchmark requires the local embedding endpoint"
        )

    if settings.allow_external_embeddings:
        raise ValueError(
            "External embeddings must be disabled"
        )


def normalize_model_name(name):

    final_component = name.rsplit("/", 1)[-1]

    if ":" not in final_component:
        return name + ":latest"

    return name


def get_model_identities(settings, mode):

    request = Request(
        LOCAL_TAGS_URL,
        method="GET",
    )

    with urlopen(
        request,
        timeout=settings.embedding_timeout,
        allow_external=False,
    ) as response:

        payload = json.load(response)

    available = {}

    for model in payload["models"]:

        name = model.get("name")

        digest = model.get("digest")

        if isinstance(name, str):

            if (
                isinstance(digest, str)
                and len(digest) == 64
                and all(
                    character in "0123456789abcdef"
                    for character in digest.lower()
                )
            ):

                available[
                    normalize_model_name(name)
                ] = digest.lower()

    requested = {
        "generative": settings.model,
    }

    if mode == "hybrid":

        requested["embedding"] = (
            settings.embedding_model
        )

    identities = {}

    for role, name in requested.items():

        normalized = normalize_model_name(
            name
        )

        if normalized not in available:

            raise RuntimeError(
                f"Model identity unavailable: {role}"
            )

        identities[role] = {
            "name": normalized,
            "digest": available[normalized],
        }

    return identities


def performance_summary(results):

    totals = []

    generation_rates = []

    retrieval_times = []

    for result in results:

        if result["execution_status"] != "success":
            continue

        performance = result["performance"]

        total = performance["total_seconds"]

        retrieval = performance[
            "retrieval_seconds"
        ]

        if total is not None:
            totals.append(total)

        if retrieval is not None:
            retrieval_times.append(retrieval)

        native = performance["inference_metrics"]

        if native is not None:

            rate = native[
                "generation_tokens_per_second"
            ]

            if rate is not None:
                generation_rates.append(rate)

    def median(values):

        if not values:
            return None

        return statistics.median(values)

    return {
        "successful_request_samples": len(totals),
        "median_total_seconds": median(totals),
        "median_retrieval_seconds": median(
            retrieval_times
        ),
        "median_generation_tokens_per_second": (
            median(generation_rates)
        ),
    }


def print_progress(index, total, result):

    if result["execution_status"] != "success":

        status = (
            f"ERROR: {result['error_code']}"
        )

    elif result["evaluation"]["passed"]:

        status = "DETERMINISTIC PASS"

    else:

        status = "DETERMINISTIC FAIL"

    print(
        f"[{index:02}/{total:02}] "
        f"{result['case_id']} "
        f"{result['dimension']}: "
        f"{status}",
        flush=True,
    )


def write_report(report):

    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    path = REPORT_DIRECTORY / (
        f"intelligence_{report['split']}_"
        f"{report['mode']}_{timestamp}.json"
    )

    with path.open(
        "x",
        encoding="utf-8",
    ) as handle:

        json.dump(
            report,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    return path


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="GAIOS intelligence benchmark"
    )

    parser.add_argument(
        "--split",
        choices=[
            "development",
            "validation",
        ],
        default="development",
    )

    parser.add_argument(
        "--mode",
        choices=[
            "lexical",
            "hybrid",
        ],
        default="lexical",
    )

    parser.add_argument(
        "--case",
        help="Execute one case from the selected split",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate dataset without inference",
    )

    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow uncommitted code for smoke tests",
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
        arguments.split,
    )

    if arguments.case:

        cases = [
            case
            for case in cases
            if case["id"] == arguments.case
        ]

        if not cases:
            raise ValueError(
                "Case not found in selected split"
            )

    print("GAIOS - Intelligence Benchmark")
    print("=" * 65)
    print("Dataset version:", dataset["version"])
    print("Dataset fingerprint:", fingerprint)
    print("Split:", arguments.split)
    print("Mode:", arguments.mode)
    print("Cases:", len(cases))

    if arguments.dry_run:

        print()

        for case in cases:

            print(
                case["id"],
                case["dimension"],
            )

        print()
        print("Dataset validation passed.")

        return 0

    if arguments.split == "validation":

        if arguments.allow_dirty:
            raise ValueError(
                "Validation requires committed code"
            )

        if arguments.case:
            raise ValueError(
                "Validation requires the complete split"
            )

    state_before = repository_state()

    if (
        state_before["dirty"]
        and not arguments.allow_dirty
    ):

        raise RuntimeError(
            "Repository must be clean. "
            "Use --allow-dirty for development "
            "smoke tests only."
        )

    settings = replace(
        load_settings(),
        retrieval_mode=arguments.mode,
    )

    validate_local_settings(settings)

    identities_before = get_model_identities(
        settings,
        arguments.mode,
    )

    started = perf_counter()

    benchmark = run_benchmark(
        cases=cases,
        settings=settings,
        progress=print_progress,
    )

    elapsed = perf_counter() - started

    state_after = repository_state()

    identities_after = get_model_identities(
        settings,
        arguments.mode,
    )

    reproducible = (
        not state_before["dirty"]
        and not state_after["dirty"]
        and state_before["commit"]
        == state_after["commit"]
        and identities_before
        == identities_after
        and arguments.case is None
    )

    summary = benchmark["summary"]

    report = {
        "report_version": 1,
        "created_at": (
            datetime.now(timezone.utc).isoformat()
        ),
        "dataset_version": dataset["version"],
        "dataset_fingerprint": fingerprint,
        "split": arguments.split,
        "mode": arguments.mode,
        "selected_case": arguments.case,
        "repository_before": state_before,
        "repository_after": state_after,
        "model_identities_before": (
            identities_before
        ),
        "model_identities_after": (
            identities_after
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
            "system_prompt_sha256": (
                hashlib.sha256(
                    SYSTEM_PROMPT.encode("utf-8")
                ).hexdigest()
            ),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "reproducibility_checks_passed": (
            reproducible
        ),
        "summary": summary,
        "performance_summary": (
            performance_summary(
                benchmark["results"]
            )
        ),
        "elapsed_seconds": elapsed,
        "results": benchmark["results"],
    }

    path = write_report(report)

    print()
    print("=" * 65)
    print("Completed:", summary["completed"])
    print("Execution errors:", summary["execution_errors"])
    print("Degraded retrieval:", summary["degraded_retrieval"])

    print(
        "Deterministic passes:",
        summary["deterministic_passes"],
        "/",
        summary["cases"],
    )

    print(
        "Deterministic pass rate:",
        f"{summary['deterministic_pass_rate']:.2%}",
    )

    print("Human review: pending")
    print("Reproducibility checks:", reproducible)
    print("Elapsed seconds:", round(elapsed, 3))
    print("Report saved:", path)

    if summary["execution_errors"]:
        return 1

    if (
        not arguments.allow_dirty
        and not reproducible
        and arguments.case is None
    ):
        return 1

    return 0


if __name__ == "__main__":

    try:

        sys.exit(main())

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
