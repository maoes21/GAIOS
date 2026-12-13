
import argparse
import json
import platform
import subprocess
import tempfile
import time

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.calibration import (
    run_calibration,
)

from benchmarks.candidate_cache import (
    CandidateCacheBuilder,
)

from benchmarks.dataset import (
    DEFAULT_DATASET,
    dataset_fingerprint,
    load_dataset,
    select_queries,
)

from config.settings import load_settings

from core.embeddings import EmbeddingClient

from core.memory import MemoryManager

from core.model_identity import (
    get_embedding_model_identity,
)

from core.vector_sync import VectorSynchronizer

from memory.persistent import MemoryRepository
from memory.vectors import VectorRepository


DEFAULT_REPORT_DIRECTORY = Path(
    r"E:\GAIOS-Data\Benchmarks\Retrieval\Reports"
)


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="GAIOS retrieval calibration"
    )

    parser.add_argument(
        "--baseline-report",
        type=Path,
        required=True,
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

    return parser.parse_args()


def get_git_revision():

    try:

        root = Path(__file__).resolve().parents[1]

        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()

        return {
            "commit": revision,
            "working_tree_dirty": bool(status),
        }

    except (
        OSError,
        subprocess.SubprocessError,
    ):

        return {
            "commit": None,
            "working_tree_dirty": None,
        }


def verify_report_metadata(
    historical,
    dataset,
    model_identity,
):

    expected = {
        "report_schema_version": 1,

        "dataset_version": dataset["version"],

        "dataset_fingerprint": (
            dataset_fingerprint(dataset)
        ),

        "dataset_split": "calibration",

        "memory_count": len(
            dataset["memories"]
        ),

        "query_count": len(
            select_queries(
                dataset,
                "calibration",
            )
        ),

        "embedding_model_identity": (
            model_identity
        ),
    }

    for field, value in expected.items():

        if historical.get(field) != value:
            raise RuntimeError(
                f"Historical report mismatch: {field}"
            )

    configuration = historical[
        "configuration"
    ]

    required = {
        "lexical": {
            "max_memories": 10,
            "min_score": 1,
        },

        "semantic": {
            "max_memories": 10,
            "min_similarity": 0.63,
        },

        "hybrid": {
            "max_memories": 5,
            "rank_constant": 10,
            "lexical_weight": 1.0,
            "semantic_weight": 1.0,
            "algorithm": "standard_rrf",
        },

        "evaluation_cutoff": 5,
    }

    for field, value in required.items():

        if configuration.get(field) != value:
            raise RuntimeError(
                f"Baseline configuration mismatch: "
                f"{field}"
            )


def print_policy_report(label, report):

    policy = report["policy"]
    summary = report["summary"]

    print()
    print(label)
    print("-" * 50)

    print(
        "Algorithm:",
        policy["algorithm"],
    )

    print(
        "Semantic threshold:",
        policy["semantic_threshold"],
    )

    print(
        "Lexical weight:",
        policy["lexical_weight"],
    )

    print(
        "Semantic weight:",
        policy["semantic_weight"],
    )

    print(
        "Rank constant:",
        policy["rank_constant"],
    )

    for name in (
        "top1_accuracy",
        "hit_at_3",
        "recall_at_5",
        "precision_at_5",
        "returned_precision",
        "false_positive_rate",
    ):

        value = summary[name]

        formatted = (
            f"{value * 100:.2f}%"
            if value is not None
            else "N/A"
        )

        print(
            f"{name}:",
            formatted,
        )

    print(
        "MRR@5:",
        f"{summary['mrr_at_5']:.4f}",
    )

    print(
        "Mean irrelevant results:",
        f"{summary['mean_irrelevant_results']:.4f}",
    )

    print(
        "Mean returned results:",
        f"{summary['mean_returned_results']:.4f}",
    )


def main():

    arguments = parse_arguments()

    started_at = datetime.now(
        timezone.utc
    )

    started = time.perf_counter()

    settings = load_settings()

    dataset = load_dataset(
        arguments.dataset
    )

    queries = select_queries(
        dataset,
        "calibration",
    )

    historical = json.loads(
        arguments.baseline_report.read_text(
            encoding="utf-8-sig"
        )
    )

    def identity_provider():
        return get_embedding_model_identity(
            settings
        )

    model_identity = identity_provider()

    verify_report_metadata(
        historical,
        dataset,
        model_identity,
    )

    print("GAIOS — Retrieval Calibration")

    print(
        "Dataset version:",
        dataset["version"],
    )

    print("Dataset split: calibration")

    print(
        "Memory records:",
        len(dataset["memories"]),
    )

    print(
        "Calibration queries:",
        len(queries),
    )

    print(
        "Model identity:",
        model_identity,
    )

    print(
        "Historical report:",
        arguments.baseline_report,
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
        print("Preparing vector index...")

        index_started = time.perf_counter()

        sync_result = (
            synchronizer.synchronize()
        )

        index_elapsed = (
            time.perf_counter()
            - index_started
        )

        if (
            sync_result.total
            != len(dataset["memories"])
        ):
            raise RuntimeError(
                "Incomplete vector index"
            )

        if (
            sync_result.dimensions
            != historical["vector_dimensions"]
        ):
            raise RuntimeError(
                "Vector dimensions changed"
            )

        print(
            "Indexed memories:",
            sync_result.total,
        )

        print(
            "Vector dimensions:",
            sync_result.dimensions,
        )

        print(
            "Index preparation:",
            f"{index_elapsed:.3f}s",
        )

        print()
        print("Building candidate-score cache...")

        cache_started = time.perf_counter()

        cached_queries = CandidateCacheBuilder(
            synchronizer
        ).build(queries)

        cache_elapsed = (
            time.perf_counter()
            - cache_started
        )

        print(
            "Cached queries:",
            len(cached_queries),
        )

        print(
            "Cache preparation:",
            f"{cache_elapsed:.3f}s",
        )

        if identity_provider() != model_identity:
            raise RuntimeError(
                "Embedding model changed"
            )

    print()
    print(
        "Verifying baseline and "
        "evaluating ranking policies..."
    )

    calibration_started = time.perf_counter()

    calibration = run_calibration(
        cached_queries,
        historical,
    )

    calibration_elapsed = (
        time.perf_counter()
        - calibration_started
    )

    print("Historical baseline reproduced: PASS")

    print(
        "Configurations evaluated:",
        calibration["configuration_count"],
    )

    print(
        "Query-policy evaluations:",
        calibration["evaluation_count"],
    )

    print(
        "Calibration computation:",
        f"{calibration_elapsed:.3f}s",
    )

    report = {
        "report_schema_version": 1,

        "experiment": "retrieval_calibration",

        "started_at": started_at.isoformat(),

        "dataset_version": dataset["version"],

        "dataset_fingerprint": (
            dataset_fingerprint(dataset)
        ),

        "dataset_split": "calibration",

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

        "vector_dimensions": (
            sync_result.dimensions
        ),

        "python_version": (
            platform.python_version()
        ),

        "platform": platform.platform(),

        "git": get_git_revision(),

        "historical_report": str(
            arguments.baseline_report
        ),

        "index_preparation_seconds": (
            index_elapsed
        ),

        "cache_preparation_seconds": (
            cache_elapsed
        ),

        "calibration_seconds": (
            calibration_elapsed
        ),

        "total_elapsed_seconds": (
            time.perf_counter() - started
        ),

        "latency_scope": (
            "Policy evaluation latency measures "
            "cached CPU ranking only, not "
            "end-to-end retrieval."
        ),

        "candidate_cache": [
            asdict(query)
            for query in cached_queries
        ],

        **calibration,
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
        / f"calibration_experiment_{timestamp}.json"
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

    print_policy_report(
        "REPRODUCED BASELINE",
        calibration["baseline"],
    )

    for algorithm, result in (
        calibration["best_by_algorithm"].items()
    ):

        print_policy_report(
            f"BEST {algorithm.upper()}",
            result,
        )

    print_policy_report(
        "SELECTED CALIBRATION CONFIGURATION",
        calibration["best"],
    )

    print()
    print("Report saved:", destination)

    print(
        "Total elapsed:",
        f"{report['total_elapsed_seconds']:.3f}s",
    )

    print(
        "Validation dataset not evaluated."
    )

    print(
        "Production retrieval unchanged."
    )


if __name__ == "__main__":
    main()
