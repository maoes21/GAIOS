import argparse
import hashlib
import json
import struct
import subprocess

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from config.settings import load_settings

from core.embeddings import EmbeddingClient
from core.model_identity import get_embedding_model_identity
from core.retrieval import MemoryRetriever
from core.retrieval_factory import PRODUCTION_SEMANTIC_POLICY
from core.similarity import cosine_similarity
from core.vector_sync import memory_document


REPORT_VERSION = 1

EXPECTED_MODEL_IDENTITY = (
    "nomic-embed-text:latest@"
    "0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f"
)

THRESHOLDS = (
    0.50,
    0.55,
    0.58,
    0.60,
    0.62,
    0.63,
    0.64,
    0.65,
    0.67,
    0.70,
    0.75,
)

MEMORIES = (
    {
        "key": "hardware.gpu",
        "category": "hardware",
        "content": "NVIDIA GeForce RTX 2070",
    },
    {
        "key": "hardware.cpu",
        "category": "hardware",
        "content": "Intel Core i7-9700K",
    },
    {
        "key": "hardware.ram",
        "category": "hardware",
        "content": "16 GB DDR4 RAM",
    },
    {
        "key": "development.os",
        "category": "general",
        "content": "Windows 10",
    },
    {
        "key": "development.editor",
        "category": "preference",
        "content": "Visual Studio Code",
    },
    {
        "key": "project.codename",
        "category": "project",
        "content": "Silver Orbit Seven",
    },
    {
        "key": "cooking.bread",
        "category": "general",
        "content": "Homemade sourdough bread",
    },
    {
        "key": "network.vpn",
        "category": "general",
        "content": "Private remote access using a VPN",
    },
)

ALIASES = {
    "hardware.gpu": (
        "GPU graphics card graphics accelerator"
    ),
    "hardware.cpu": (
        "CPU processor central processing unit"
    ),
    "hardware.ram": (
        "RAM system memory random access memory"
    ),
    "development.os": (
        "operating system OS"
    ),
    "development.editor": (
        "code editor development environment"
    ),
    "project.codename": (
        "project name codename"
    ),
    "cooking.bread": (
        "bread baking sourdough"
    ),
    "network.vpn": (
        "VPN virtual private network secure tunnel"
    ),
}

QUERIES = (
    {
        "id": "G01",
        "query": "GPU",
        "expected": "hardware.gpu",
    },
    {
        "id": "G02",
        "query": "graphics accelerator",
        "expected": "hardware.gpu",
    },
    {
        "id": "G03",
        "query": "What GPU do I have?",
        "expected": "hardware.gpu",
    },
    {
        "id": "G04",
        "query": "Which graphics accelerator is installed in my computer?",
        "expected": "hardware.gpu",
    },
    {
        "id": "G05",
        "query": "Which graphics card is installed in my computer?",
        "expected": "hardware.gpu",
    },
    {
        "id": "G06",
        "query": "What device renders graphics on my machine?",
        "expected": "hardware.gpu",
    },
    {
        "id": "C01",
        "query": "CPU",
        "expected": "hardware.cpu",
    },
    {
        "id": "C02",
        "query": "processor",
        "expected": "hardware.cpu",
    },
    {
        "id": "C03",
        "query": "Which processor powers my machine?",
        "expected": "hardware.cpu",
    },
    {
        "id": "C04",
        "query": "What central processing unit do I use?",
        "expected": "hardware.cpu",
    },
    {
        "id": "P01",
        "query": "How much system memory do I have?",
        "expected": "hardware.ram",
    },
    {
        "id": "P02",
        "query": "Which operating system am I using?",
        "expected": "development.os",
    },
    {
        "id": "P03",
        "query": "What is my preferred code editor?",
        "expected": "development.editor",
    },
    {
        "id": "P04",
        "query": "What is my project codename?",
        "expected": "project.codename",
    },
    {
        "id": "P05",
        "query": "What kind of bread do I make?",
        "expected": "cooking.bread",
    },
    {
        "id": "P06",
        "query": "How do I securely connect to my devices remotely?",
        "expected": "network.vpn",
    },
    {
        "id": "N01",
        "query": "What is the capital of Japan?",
        "expected": None,
    },
    {
        "id": "N02",
        "query": "What is 17 multiplied by 6?",
        "expected": None,
    },
    {
        "id": "N03",
        "query": "How far away is the Moon?",
        "expected": None,
    },
    {
        "id": "N04",
        "query": "Who wrote Hamlet?",
        "expected": None,
    },
    {
        "id": "N05",
        "query": "What is my laptop serial number?",
        "expected": None,
    },
    {
        "id": "N06",
        "query": "What graphics driver version is installed?",
        "expected": None,
    },
    {
        "id": "N07",
        "query": "What is the temperature of my processor?",
        "expected": None,
    },
)

DOCUMENT_FORMATS = (
    "production",
    "content_only",
    "natural_language",
    "alias_enriched",
)

QUERY_FORMATS = (
    "original",
    "keyword_only",
)


def git_state() -> dict:

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()

    status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        text=True,
    ).strip()

    return {
        "commit": commit,
        "dirty": bool(status),
    }


def fixture_fingerprint() -> str:

    payload = json.dumps(
        {
            "memories": MEMORIES,
            "queries": QUERIES,
            "aliases": ALIASES,
            "document_formats": DOCUMENT_FORMATS,
            "query_formats": QUERY_FORMATS,
            "thresholds": THRESHOLDS,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def format_document(
    memory: dict,
    document_format: str,
) -> str:

    if document_format == "production":
        return memory_document(memory)

    if document_format == "content_only":
        return memory["content"]

    readable_key = memory["key"].replace(
        ".", " "
    ).replace("_", " ")

    if document_format == "natural_language":
        return (
            f"{readable_key}: "
            f"{memory['content']}"
        )

    if document_format == "alias_enriched":
        return (
            f"{readable_key}. "
            f"{ALIASES[memory['key']]}. "
            f"{memory['content']}"
        )

    raise ValueError(
        f"Unknown document format: {document_format}"
    )


def format_query(
    query: str,
    query_format: str,
) -> str:

    if query_format == "original":
        return query

    if query_format == "keyword_only":

        tokens = MemoryRetriever.tokenize(query)

        return " ".join(sorted(tokens))

    raise ValueError(
        f"Unknown query format: {query_format}"
    )


def float32_vector(
    vector: list[float],
) -> list[float]:

    packed = struct.pack(
        f"<{len(vector)}f",
        *vector,
    )

    return list(
        struct.unpack(
            f"<{len(vector)}f",
            packed,
        )
    )


def rank_candidates(
    query_vector: list[float],
    documents: dict,
) -> list[dict]:

    ranked = [
        {
            "key": key,
            "similarity": cosine_similarity(
                query_vector,
                vector,
            ),
        }
        for key, vector in documents.items()
    ]

    ranked.sort(
        key=lambda item: (
            -item["similarity"],
            item["key"],
        )
    )

    return ranked


def select_candidates(
    ranked: list[dict],
    threshold: float,
    limit: int,
) -> list[dict]:

    return [
        item
        for item in ranked
        if item["similarity"] >= threshold
    ][:limit]


def evaluate_threshold(
    results: list[dict],
    threshold: float,
    limit: int,
) -> dict:

    positive_cases = 0
    negative_cases = 0

    hits = 0
    top1_hits = 0
    false_positive_cases = 0
    irrelevant_candidates = 0
    returned_candidates = 0

    for result in results:

        expected = result["expected"]

        selected = select_candidates(
            result["ranked"],
            threshold,
            limit,
        )

        keys = [
            item["key"]
            for item in selected
        ]

        returned_candidates += len(keys)

        if expected is None:

            negative_cases += 1

            if keys:
                false_positive_cases += 1

            irrelevant_candidates += len(keys)

        else:

            positive_cases += 1

            if expected in keys:
                hits += 1

            if keys and keys[0] == expected:
                top1_hits += 1

            irrelevant_candidates += sum(
                key != expected
                for key in keys
            )

    return {
        "threshold": threshold,
        "positive_cases": positive_cases,
        "negative_cases": negative_cases,
        "hits": hits,
        "top1_hits": top1_hits,
        "recall": (
            hits / positive_cases
            if positive_cases else None
        ),
        "top1_accuracy": (
            top1_hits / positive_cases
            if positive_cases else None
        ),
        "false_positive_cases": false_positive_cases,
        "false_positive_rate": (
            false_positive_cases / negative_cases
            if negative_cases else None
        ),
        "returned_candidates": returned_candidates,
        "irrelevant_candidates": irrelevant_candidates,
    }


def describe_expected_candidate(
    ranked: list[dict],
    expected: str | None,
) -> dict:

    if expected is None:
        return {
            "expected_rank": None,
            "expected_similarity": None,
        }

    for rank, item in enumerate(
        ranked,
        start=1,
    ):

        if item["key"] == expected:

            return {
                "expected_rank": rank,
                "expected_similarity": (
                    item["similarity"]
                ),
            }

    raise ValueError(
        f"Expected candidate missing: {expected}"
    )


def print_baseline(
    results: list[dict],
    threshold: float,
) -> None:

    print()
    print("PRODUCTION REPRESENTATION")
    print(f"Threshold: {threshold:.2f}")
    print("-" * 72)

    for result in results:

        expected = result["expected"]

        selected = select_candidates(
            result["ranked"],
            threshold,
            PRODUCTION_SEMANTIC_POLICY.max_memories,
        )

        keys = [
            item["key"]
            for item in selected
        ]

        passed = (
            not keys
            if expected is None
            else expected in keys
        )

        print()
        print(
            f"{result['id']} | "
            f"{'PASS' if passed else 'FAIL'}"
        )

        print(result["query"])

        print(f"Expected: {expected}")

        similarity = result["expected_similarity"]

        if similarity is not None:

            print(
                "Expected similarity: "
                f"{similarity:.6f}"
            )

            print(
                "Expected raw rank: "
                f"{result['expected_rank']}"
            )

        print(f"Selected: {keys}")

        print("Top raw candidates:")

        for item in result["ranked"][:3]:

            print(
                f"  {item['key']:<24} "
                f"{item['similarity']:.6f}"
            )


def run_investigation() -> dict:

    started = perf_counter()

    repository_before = git_state()

    settings = replace(
        load_settings(),
        allow_external_embeddings=False,
    )

    identity_before = get_embedding_model_identity(
        settings
    )

    if identity_before != EXPECTED_MODEL_IDENTITY:

        raise RuntimeError(
            "Embedding model identity differs "
            "from the intelligence baseline"
        )

    client = EmbeddingClient(settings)

    threshold = (
        PRODUCTION_SEMANTIC_POLICY.min_similarity
    )

    limit = (
        PRODUCTION_SEMANTIC_POLICY.max_memories
    )

    print("GAIOS retrieval investigation")
    print(f"Model: {identity_before}")
    print(f"Memories: {len(MEMORIES)}")
    print(f"Queries: {len(QUERIES)}")
    print(f"Production threshold: {threshold}")
    print()

    document_sets = {}
    document_texts = {}

    for document_format in DOCUMENT_FORMATS:

        print(
            f"Embedding documents: "
            f"{document_format}"
        )

        texts = [
            format_document(
                memory,
                document_format,
            )
            for memory in MEMORIES
        ]

        vectors = client.embed_documents(texts)

        document_sets[document_format] = {
            memory["key"]: float32_vector(vector)
            for memory, vector in zip(
                MEMORIES,
                vectors,
            )
        }

        document_texts[document_format] = {
            memory["key"]: text
            for memory, text in zip(
                MEMORIES,
                texts,
            )
        }

    query_vectors = {}

    for query_format in QUERY_FORMATS:

        print(
            f"Embedding queries: {query_format}"
        )

        for case in QUERIES:

            prepared = format_query(
                case["query"],
                query_format,
            )

            if not prepared:

                raise ValueError(
                    "Query transformation "
                    "produced an empty query"
                )

            query_vectors[
                (query_format, case["id"])
            ] = client.embed_query(prepared)

    experiments = []

    for document_format in DOCUMENT_FORMATS:

        for query_format in QUERY_FORMATS:

            results = []

            for case in QUERIES:

                vector = query_vectors[
                    (query_format, case["id"])
                ]

                ranked = rank_candidates(
                    vector,
                    document_sets[document_format],
                )

                expected_details = (
                    describe_expected_candidate(
                        ranked,
                        case["expected"],
                    )
                )

                results.append({
                    **case,
                    "prepared_query": format_query(
                        case["query"],
                        query_format,
                    ),
                    **expected_details,
                    "ranked": ranked,
                })

            sensitivity = [
                evaluate_threshold(
                    results,
                    candidate_threshold,
                    limit,
                )
                for candidate_threshold in THRESHOLDS
            ]

            experiment = {
                "document_format": document_format,
                "query_format": query_format,
                "production_threshold_metrics": (
                    evaluate_threshold(
                        results,
                        threshold,
                        limit,
                    )
                ),
                "threshold_sensitivity": sensitivity,
                "results": results,
            }

            experiments.append(experiment)

    baseline = experiments[0]

    print_baseline(
        baseline["results"],
        threshold,
    )

    print()
    print("PRODUCTION THRESHOLD COMPARISON")
    print("-" * 72)

    for experiment in experiments:

        metrics = experiment[
            "production_threshold_metrics"
        ]

        print(
            f"{experiment['document_format']:<18} "
            f"{experiment['query_format']:<14} "
            f"Recall: {metrics['recall']:.2%} "
            f"FPR: {metrics['false_positive_rate']:.2%}"
        )

    print()
    print("BASELINE THRESHOLD SENSITIVITY")
    print("-" * 72)

    for metrics in baseline[
        "threshold_sensitivity"
    ]:

        print(
            f"Threshold {metrics['threshold']:.2f} | "
            f"Recall {metrics['recall']:.2%} | "
            f"Top1 {metrics['top1_accuracy']:.2%} | "
            f"FPR {metrics['false_positive_rate']:.2%} | "
            f"Irrelevant {metrics['irrelevant_candidates']}"
        )

    identity_after = get_embedding_model_identity(
        settings
    )

    repository_after = git_state()

    if identity_before != identity_after:

        raise RuntimeError(
            "Embedding model changed "
            "during investigation"
        )

    if repository_before != repository_after:

        raise RuntimeError(
            "Repository state changed "
            "during investigation"
        )

    return {
        "report_version": REPORT_VERSION,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "fixture_fingerprint": fixture_fingerprint(),
        "repository_before": repository_before,
        "repository_after": repository_after,
        "embedding_identity_before": identity_before,
        "embedding_identity_after": identity_after,
        "production_threshold": threshold,
        "semantic_candidate_limit": limit,
        "document_vectors_float32": True,
        "memory_count": len(MEMORIES),
        "query_count": len(QUERIES),
        "memories": MEMORIES,
        "document_texts": document_texts,
        "experiments": experiments,
        "elapsed_seconds": (
            perf_counter() - started
        ),
    }


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Investigate semantic retrieval "
            "without modifying production databases."
        )
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            r"E:\GAIOS-Data\Benchmarks\Retrieval\Investigations"
        ),
    )

    args = parser.parse_args()

    report = run_investigation()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = args.output_dir / (
        f"retrieval_investigation_{timestamp}.json"
    )

    with output_path.open(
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

    print()
    print("Investigation completed.")
    print(
        f"Elapsed: "
        f"{report['elapsed_seconds']:.3f}s"
    )
    print(f"Report: {output_path}")


if __name__ == "__main__":
    main()