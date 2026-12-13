
import argparse
import json
import platform
import subprocess
import tempfile
import time

from datetime import datetime, timezone
from pathlib import Path

from benchmarks.dataset import (
    DEFAULT_DATASET,
    dataset_fingerprint,
    load_dataset,
)

from benchmarks.retrieval_benchmark import (
    run_benchmark,
)

from benchmarks.validation import (
    BASELINE_POLICY,
    CANDIDATE_POLICY,
    LEXICAL_POLICY,
    SEMANTIC_POLICY,
    EXPECTED_MODEL_IDENTITY,
    compare_reports,
    enrich_report,
    frozen_configuration,
    verify_dataset,
    verify_model_identity,
    verify_vector_dimensions,
)

from config.settings import load_settings

from core.embeddings import EmbeddingClient

from core.hybrid_retrieval import HybridRetriever

from core.memory import MemoryManager

from core.model_identity import (
    get_embedding_model_identity,
)

from core.retrieval import MemoryRetriever

from core.semantic_retrieval import SemanticRetriever

from core.vector_sync import VectorSynchronizer

from memory.persistent import MemoryRepository

from memory.vectors import VectorRepository


DEFAULT_REPORT_DIRECTORY = Path(
    r"E:\GAIOS-Data\Benchmarks\Retrieval\Reports"
)


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="GAIOS held-out retrieval validation"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )

    parser.add_argument(
        "--report-directory",
        type=Path,
        default=DEFAULT_REPORT_DIRECTORY,
    )

    parser.add_argument(
        "--show-protocol",
        action="store_true",
        help=(
            "Display frozen policies without "
            "executing validation queries"
        ),
    )

    return parser.parse_args()


def get_clean_git_revision():

    root = Path(__file__).resolve().parents[1]

    def git(*arguments):

        return subprocess.run(
            ["git", *arguments],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()

    revision = git(
        "rev-parse",
        "HEAD",
    )

    status = git(
        "status",
        "--porcelain",
        "--untracked-files=all",
    )

    if status:
        raise RuntimeError(
            "Validation requires a clean Git "
            "working tree. Commit the validation "
            "infrastructure before executing."
        )

    return revision


def verify_query_coverage(
    report,
    queries,
):

    records = report["queries"]

    if len(records) != len(queries):
        raise RuntimeError(
            "Incomplete validation results"
        )

    for record, query in zip(
        records,
        queries,
    ):

        expected = {
            "query_id": query["id"],

            "query": query["query"],

            "group": query["group"],

            "split": query["split"],

            "expected": query["expected"],
        }

        for field, value in expected.items():

            if record[field] != value:
                raise RuntimeError(
                    f"Validation coverage mismatch: "
                    f"{field}"
                )


def print_comparison(comparison):

    print()
    print("GAIOS — Validation Comparison")
    print("-" * 76)

    print(
        f"{'Metric':<28}"
        f"{'Baseline':>13}"
        f"{'Candidate':>13}"
        f"{'Status':>12}"
    )

    for metric, check in (
        comparison["checks"].items()
    ):

        before = check["baseline"]

        after = check["candidate"]

        if metric in (
            "mrr_at_5",
            "mean_irrelevant_results",
        ):

            before_text = f"{before:.4f}"

            after_text = f"{after:.4f}"

        else:

            before_text = f"{before * 100:.2f}%"

            after_text = f"{after * 100:.2f}%"

        if not check["passed"]:
            status = "FAIL"

        elif check["improved"]:
            status = "IMPROVED"

        else:
            status = "PASS"

        print(
            f"{metric:<28}"
            f"{before_text:>13}"
            f"{after_text:>13}"
            f"{status:>12}"
        )

    print()

    print(
        "Changed query rankings:",
        comparison["changed_query_count"],
    )

    print(
        "Decision:",
        comparison["decision"].upper(),
    )

    print(
        "Reason:",
        comparison["reason"],
    )


def main():

    arguments = parse_arguments()

    if arguments.show_protocol:

        print(json.dumps(
            frozen_configuration(),
            indent=2,
        ))

        return

    git_revision = get_clean_git_revision()

    started_at = datetime.now(
        timezone.utc
    )

    started = time.perf_counter()

    settings = load_settings()

    dataset = load_dataset(
        arguments.dataset
    )

    queries = verify_dataset(
        dataset
    )

    def identity_provider():

        return get_embedding_model_identity(
            settings
        )

    model_identity = identity_provider()

    verify_model_identity(
        model_identity
    )

    print("GAIOS — Held-out Retrieval Validation")

    print(
        "Git revision:",
        git_revision,
    )

    print(
        "Dataset version:",
        dataset["version"],
    )

    print("Dataset split: validation")

    print(
        "Dataset fingerprint:",
        dataset_fingerprint(dataset),
    )

    print(
        "Memory records:",
        len(dataset["memories"]),
    )

    print(
        "Validation queries:",
        len(queries),
    )

    print(
        "Model identity:",
        model_identity,
    )

    print(
        "Frozen candidate lexical weight:",
        CANDIDATE_POLICY.lexical_weight,
    )

    with tempfile.TemporaryDirectory() as directory:

        root = Path(directory)

        manager = MemoryManager(
            MemoryRepository(
                root / "memories.db"
            )
        )

        repository = VectorRepository(
            root / "vectors.db"
        )

        for memory in dataset["memories"]:

            manager.remember(
                memory["key"],
                memory["content"],
                memory["category"],
            )

        synchronizer = VectorSynchronizer(
            manager,
            repository,
            EmbeddingClient(settings),
            identity_provider,
        )

        print()
        print("Preparing validation vector index...")

        index_started = time.perf_counter()

        sync_result = synchronizer.synchronize()

        index_elapsed = (
            time.perf_counter()
            - index_started
        )

        vectors = repository.list_vectors()

        if len(vectors) != len(dataset["memories"]):
            raise RuntimeError(
                "Incomplete validation vector index"
            )

        if sync_result.total != len(vectors):
            raise RuntimeError(
                "Vector synchronization count mismatch"
            )

        for vector in vectors:

            verify_model_identity(
                vector.model_identity
            )

            verify_vector_dimensions(
                vector.dimensions
            )

        verify_vector_dimensions(
            sync_result.dimensions
        )

        print(
            "Indexed memories:",
            len(vectors),
        )

        print(
            "Vector dimensions:",
            sync_result.dimensions,
        )

        print(
            "Index preparation:",
            f"{index_elapsed:.3f}s",
        )

        lexical = MemoryRetriever(
            manager,
            LEXICAL_POLICY,
        )

        semantic = SemanticRetriever(
            synchronizer,
            SEMANTIC_POLICY,
        )

        baseline = HybridRetriever(
            lexical,
            semantic,
            BASELINE_POLICY,
        )

        candidate = HybridRetriever(
            lexical,
            semantic,
            CANDIDATE_POLICY,
        )

        print("Warming up retrieval...")

        semantic.retrieve(
            "Benchmark initialization"
        )

        print()

        reports = run_benchmark(
            {
                "baseline": baseline,
                "candidate": candidate,
            },
            queries,
        )

        verify_model_identity(
            identity_provider()
        )

    for method, report in reports.items():

        verify_query_coverage(
            report,
            queries,
        )

        reports[method] = enrich_report(
            report
        )

    comparison = compare_reports(
        reports["baseline"],
        reports["candidate"],
    )

    if get_clean_git_revision() != git_revision:
        raise RuntimeError(
            "Git revision changed during validation"
        )

    report = {
        "report_schema_version": 1,

        "experiment": "held_out_validation",

        "started_at": started_at.isoformat(),

        "git_revision": git_revision,

        "working_tree_dirty": False,

        "dataset_version": dataset["version"],

        "dataset_fingerprint": (
            dataset_fingerprint(dataset)
        ),

        "dataset_split": "validation",

        "memory_count": len(
            dataset["memories"]
        ),

        "query_count": len(queries),

        "embedding_model": (
            settings.embedding_model
        ),

        "embedding_model_identity": (
            model_identity
        ),

        "expected_model_identity": (
            EXPECTED_MODEL_IDENTITY
        ),

        "vector_dimensions": (
            sync_result.dimensions
        ),

        "python_version": (
            platform.python_version()
        ),

        "platform": platform.platform(),

        "configuration": (
            frozen_configuration()
        ),

        "method_order": [
            "baseline",
            "candidate",
        ],

        "prebuilt_index": True,

        "warmup": True,

        "index_preparation_seconds": (
            index_elapsed
        ),

        "total_elapsed_seconds": (
            time.perf_counter() - started
        ),

        "methods": reports,

        "comparison": comparison,
    }

    arguments.report_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = started_at.strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    destination = (
        arguments.report_directory
        / f"validation_experiment_{timestamp}.json"
    )

    with destination.open(
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        file.write("\n")

    print_comparison(
        comparison
    )

    print()

    for method, result in reports.items():

        summary = result["summary"]

        print(
            f"{method.capitalize()} "
            f"median latency:",
            f"{summary['median_latency_seconds']:.4f}s",
        )

        print(
            f"{method.capitalize()} "
            f"P95 latency:",
            f"{summary['p95_latency_seconds']:.4f}s",
        )

    print()

    print(
        "Report saved:",
        destination,
    )

    print(
        "Total elapsed:",
        f"{report['total_elapsed_seconds']:.3f}s",
    )

    print("Production retrieval unchanged.")

    print(
        "No automatic policy deployment performed."
    )


if __name__ == "__main__":
    main()
