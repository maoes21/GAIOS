
import argparse
import json
import platform
import tempfile
import time

from datetime import datetime, timezone
from pathlib import Path

from benchmarks.dataset import (
    DEFAULT_DATASET,
    dataset_fingerprint,
    load_dataset,
    select_queries,
)

from benchmarks.retrieval_benchmark import (
    run_benchmark,
)

from config.settings import load_settings

from core.embeddings import EmbeddingClient

from core.hybrid_retrieval import (
    HybridRetriever,
    HybridRetrievalPolicy,
)

from core.memory import MemoryManager

from core.model_identity import (
    get_embedding_model_identity,
)

from core.retrieval import (
    MemoryRetriever,
    RetrievalPolicy,
)

from core.semantic_retrieval import (
    SemanticRetriever,
    SemanticRetrievalPolicy,
)

from core.vector_sync import VectorSynchronizer

from memory.persistent import MemoryRepository
from memory.vectors import VectorRepository


DEFAULT_REPORT_DIRECTORY = Path(
    r"E:\GAIOS-Data\Benchmarks\Retrieval\Reports"
)


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="GAIOS retrieval benchmark"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )

    parser.add_argument(
        "--split",
        choices=[
            "calibration",
            "validation",
        ],
        default="calibration",
    )

    parser.add_argument(
        "--report-directory",
        type=Path,
        default=DEFAULT_REPORT_DIRECTORY,
    )

    return parser.parse_args()


def percentage(value):

    if value is None:
        return "N/A"

    return f"{value * 100:.2f}%"


def print_summary(reports):

    print()
    print("GAIOS — Retrieval Benchmark Summary")
    print()

    for method, report in reports.items():

        summary = report["summary"]

        print(method.upper())
        print("-" * 40)

        print(
            "Queries:",
            summary["query_count"],
        )

        print(
            "Positive queries:",
            summary["positive_count"],
        )

        print(
            "Negative queries:",
            summary["negative_count"],
        )

        print(
            "Top-1 accuracy:",
            percentage(
                summary["top1_accuracy"]
            ),
        )

        print(
            "Hit@3:",
            percentage(
                summary["hit_at_3"]
            ),
        )

        print(
            "Recall@5:",
            percentage(
                summary["recall_at_5"]
            ),
        )

        print(
            "Precision@5:",
            percentage(
                summary["precision_at_5"]
            ),
        )

        print(
            "MRR@5:",
            f"{summary['mrr_at_5']:.4f}"
            if summary["mrr_at_5"] is not None
            else "N/A",
        )

        print(
            "False-positive rate:",
            percentage(
                summary["false_positive_rate"]
            ),
        )

        print(
            "Median latency:",
            f"{summary['median_latency_seconds']:.4f}s",
        )

        print(
            "P95 latency:",
            f"{summary['p95_latency_seconds']:.4f}s",
        )

        print()


def main():

    arguments = parse_arguments()

    settings = load_settings()

    dataset = load_dataset(
        arguments.dataset
    )

    queries = select_queries(
        dataset,
        arguments.split,
    )

    started_at = datetime.now(
        timezone.utc
    )

    benchmark_started = time.perf_counter()

    print("GAIOS — Retrieval Benchmark")

    print(
        "Dataset version:",
        dataset["version"],
    )

    print(
        "Dataset split:",
        arguments.split,
    )

    print(
        "Memory records:",
        len(dataset["memories"]),
    )

    print(
        "Evaluation queries:",
        len(queries),
    )

    print(
        "Embedding model:",
        settings.embedding_model,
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

        client = EmbeddingClient(
            settings
        )

        def identity_provider():
            return get_embedding_model_identity(
                settings
            )

        model_identity = identity_provider()

        print(
            "Model identity:",
            model_identity,
        )

        synchronizer = VectorSynchronizer(
            manager,
            repository,
            client,
            identity_provider,
        )

        lexical_policy = RetrievalPolicy(
            max_memories=10,
            min_score=1,
        )

        semantic_policy = SemanticRetrievalPolicy(
            max_memories=10,
            min_similarity=0.63,
        )

        hybrid_policy = HybridRetrievalPolicy(
            max_memories=5,
            rank_constant=10,
            lexical_weight=1.0,
            semantic_weight=1.0,
        )

        lexical = MemoryRetriever(
            manager,
            lexical_policy,
        )

        semantic = SemanticRetriever(
            synchronizer,
            semantic_policy,
        )

        hybrid = HybridRetriever(
            lexical,
            semantic,
            hybrid_policy,
        )

        print()
        print("Preparing vector index...")

        index_started = time.perf_counter()

        synchronizer.synchronize()

        index_elapsed = (
            time.perf_counter()
            - index_started
        )

        vectors = repository.list_vectors()

        if len(vectors) != len(dataset["memories"]):
            raise RuntimeError(
                "Incomplete benchmark vector index"
            )

        if any(
            record.model_identity != model_identity
            for record in vectors
        ):
            raise RuntimeError(
                "Incompatible benchmark vectors"
            )

        dimensions = {
            record.dimensions
            for record in vectors
        }

        if len(dimensions) != 1:
            raise RuntimeError(
                "Inconsistent benchmark dimensions"
            )

        vector_dimensions = dimensions.pop()

        print(
            "Indexed memories:",
            len(vectors),
        )

        print(
            "Vector dimensions:",
            vector_dimensions,
        )

        print(
            "Index preparation:",
            f"{index_elapsed:.3f}s",
        )

        print("Warming up retrieval...")

        semantic.retrieve(
            "Benchmark initialization"
        )

        print()

        reports = run_benchmark(
            {
                "lexical": lexical,
                "semantic": semantic,
                "hybrid": hybrid,
            },
            queries,
        )

        if identity_provider() != model_identity:
            raise RuntimeError(
                "Embedding model changed "
                "during benchmark"
            )

    report = {
        "report_schema_version": 1,

        "started_at": started_at.isoformat(),

        "dataset_version": dataset["version"],

        "dataset_fingerprint": dataset_fingerprint(
            dataset
        ),

        "dataset_split": arguments.split,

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

        "vector_dimensions": vector_dimensions,

        "python_version": (
            platform.python_version()
        ),

        "platform": platform.platform(),

        "index_preparation_seconds": (
            index_elapsed
        ),

        "total_elapsed_seconds": (
            time.perf_counter()
            - benchmark_started
        ),

        "configuration": {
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

            "prebuilt_index": True,

            "warmup": True,

            "method_order": [
                "lexical",
                "semantic",
                "hybrid",
            ],
        },

        "methods": reports,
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
        / (
            f"retrieval_{arguments.split}"
            f"_{timestamp}.json"
        )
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

    print_summary(reports)

    print(
        "Report saved:",
        destination,
    )

    print(
        "Total benchmark time:",
        f"{report['total_elapsed_seconds']:.3f}s",
    )


if __name__ == "__main__":
    main()
