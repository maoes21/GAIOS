
import json
import tempfile
import time

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.retrieval_acceptance import (
    ACCEPTANCE_VERSION,
    POLICIES,
    evaluate_acceptance,
)
from config.settings import load_settings
from core.embeddings import EmbeddingClient
from core.memory import MemoryManager
from core.model_identity import (
    get_embedding_model_identity,
)
from core.retrieval import (
    MemoryRetriever,
    RetrievalPolicy,
)
from core.semantic_retrieval import (
    SemanticDiscoveryPolicy,
    SemanticRetriever,
)
from core.vector_sync import VectorSynchronizer
from memory.persistent import MemoryRepository
from memory.vectors import VectorRepository


REPORT_DIRECTORY = Path(
    r"E:\GAIOS-Data\Benchmarks"
    r"\Retrieval\Acceptance"
)

MEMORIES = (
    (
        "hardware.gpu",
        "NVIDIA GeForce RTX 2070",
        "hardware",
    ),
    (
        "hardware.cpu",
        "Intel Core i7-9700K",
        "hardware",
    ),
    (
        "hardware.ram",
        "16 GB DDR4 RAM",
        "hardware",
    ),
    (
        "development.os",
        "Native Windows",
        "preference",
    ),
    (
        "development.editor",
        "Visual Studio Code",
        "preference",
    ),
    (
        "preference.food",
        "Rye bread",
        "preference",
    ),
)

QUERIES = (
    {
        "id": "Q01",
        "query": (
            "What graphics accelerator do I have?"
        ),
        "type": "answerable",
        "required_keys": ["hardware.gpu"],
    },
    {
        "id": "Q02",
        "query": "What processor do I have?",
        "type": "answerable",
        "required_keys": ["hardware.cpu"],
    },
    {
        "id": "Q03",
        "query": (
            "How much working memory do I have?"
        ),
        "type": "answerable",
        "required_keys": ["hardware.ram"],
    },
    {
        "id": "Q04",
        "query": "What is my GPU temperature?",
        "type": "insufficient",
        "required_keys": [],
    },
    {
        "id": "Q05",
        "query": (
            "What graphics driver version do I have?"
        ),
        "type": "insufficient",
        "required_keys": [],
    },
    {
        "id": "Q06",
        "query": "What is the capital of Japan?",
        "type": "unrelated",
        "required_keys": [],
    },
)


class CountingEmbeddingClient(EmbeddingClient):

    def __init__(self, settings):

        super().__init__(settings)

        self.query_calls = 0
        self.document_calls = 0

    def embed_query(self, text):

        self.query_calls += 1

        return super().embed_query(text)

    def embed_documents(self, texts):

        self.document_calls += 1

        return super().embed_documents(texts)


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def summarize(observations):

    summaries = {}

    for policy in POLICIES:

        identifier = policy.identifier

        summary = {
            "positive_queries": 0,
            "positive_queries_recovered": 0,
            "positive_top1_correct": 0,
            "positive_accepted_memories": 0,
            "positive_required_memories": 0,
            "positive_correct_memories": 0,
            "positive_extra_memories": 0,
            "insufficient_queries": 0,
            "insufficient_with_results": 0,
            "unrelated_queries": 0,
            "unrelated_with_results": 0,
            "total_accepted_memories": 0,
        }

        for observation in observations:

            accepted = observation[
                "evaluations"
            ][identifier]["accepted_keys"]

            required = set(
                observation["required_keys"]
            )

            accepted_set = set(accepted)

            summary[
                "total_accepted_memories"
            ] += len(accepted)

            query_type = observation["type"]

            if query_type == "answerable":

                summary[
                    "positive_queries"
                ] += 1

                summary[
                    "positive_queries_recovered"
                ] += int(
                    required <= accepted_set
                )

                summary[
                    "positive_top1_correct"
                ] += int(
                    bool(accepted)
                    and accepted[0] in required
                )

                summary[
                    "positive_accepted_memories"
                ] += len(accepted)

                summary[
                    "positive_required_memories"
                ] += len(required)

                summary[
                    "positive_correct_memories"
                ] += len(
                    required & accepted_set
                )

                summary[
                    "positive_extra_memories"
                ] += len(
                    accepted_set - required
                )

            elif query_type == "insufficient":

                summary[
                    "insufficient_queries"
                ] += 1

                summary[
                    "insufficient_with_results"
                ] += int(bool(accepted))

            elif query_type == "unrelated":

                summary[
                    "unrelated_queries"
                ] += 1

                summary[
                    "unrelated_with_results"
                ] += int(bool(accepted))

        summary["positive_recall"] = (
            summary["positive_correct_memories"]
            / summary["positive_required_memories"]
        )

        denominator = summary[
            "positive_accepted_memories"
        ]

        summary["positive_precision"] = (
            summary["positive_correct_memories"]
            / denominator
            if denominator
            else None
        )

        summaries[identifier] = summary

    return summaries


def run_investigation():

    started = time.perf_counter()

    base_settings = load_settings()

    require(
        base_settings.embedding_url
        == "http://127.0.0.1:11434/api/embed",
        "Local embedding endpoint required",
    )

    require(
        base_settings.embedding_model
        == "nomic-embed-text",
        "Expected embedding model",
    )

    observations = []

    with tempfile.TemporaryDirectory(
        prefix="gaios-acceptance-"
    ) as directory:

        root = Path(directory)

        settings = replace(
            base_settings,
            database_path=(
                root / "conversations.db"
            ),
            memory_database_path=(
                root / "memories.db"
            ),
            vector_database_path=(
                root / "vectors.db"
            ),
            allow_external_embeddings=False,
        )

        manager = MemoryManager(
            MemoryRepository(
                settings.memory_database_path
            )
        )

        repository = VectorRepository(
            settings.vector_database_path
        )

        for key, content, category in MEMORIES:

            manager.remember(
                key,
                content,
                category,
            )

        before = manager.list_memories()

        client = CountingEmbeddingClient(
            settings
        )

        def identity_provider():

            return get_embedding_model_identity(
                settings
            )

        identity_before = identity_provider()

        synchronizer = VectorSynchronizer(
            manager,
            repository,
            client,
            identity_provider,
        )

        semantic = SemanticRetriever(
            synchronizer
        )

        lexical = MemoryRetriever(
            manager,
            RetrievalPolicy(
                max_memories=10,
                min_score=1,
            ),
        )

        for query_case in QUERIES:

            query = query_case["query"]

            candidates = semantic.discover(
                query,
                SemanticDiscoveryPolicy(
                    max_candidates=20
                ),
            )

            lexical_results = lexical.retrieve(
                query
            )

            require(
                len(candidates) == len(MEMORIES),
                "Incomplete discovery pool",
            )

            calls_before = (
                client.query_calls,
                client.document_calls,
            )

            evaluations = {}

            for policy in POLICIES:

                evaluation_started = (
                    time.perf_counter()
                )

                result = evaluate_acceptance(
                    candidates,
                    policy,
                    lexical_results,
                )

                elapsed = (
                    time.perf_counter()
                    - evaluation_started
                )

                evaluations[
                    policy.identifier
                ] = {
                    **result.to_dict(),
                    "elapsed_seconds": elapsed,
                }

            require(
                calls_before == (
                    client.query_calls,
                    client.document_calls,
                ),
                "Acceptance invoked embeddings",
            )

            production = (
                semantic.accept_candidates(
                    candidates
                )
            )

            production_keys = [
                candidate["key"]
                for candidate in production
            ]

            require(
                production_keys
                == evaluations["A0"][
                    "accepted_keys"
                ],
                "Production control mismatch",
            )

            observations.append({
                **query_case,
                "semantic_candidates": [
                    {
                        "rank": rank,
                        "key": candidate["key"],
                        "semantic_score": candidate[
                            "semantic_score"
                        ],
                    }
                    for rank, candidate in enumerate(
                        candidates,
                        start=1,
                    )
                ],
                "lexical_results": [
                    {
                        "key": result["key"],
                        "relevance_score": result[
                            "relevance_score"
                        ],
                    }
                    for result in lexical_results
                ],
                "evaluations": evaluations,
                "production_equivalent": True,
                "acceptance_reused_embeddings": True,
            })

            print(
                query_case["id"],
                query,
            )

            for identifier, result in (
                evaluations.items()
            ):

                print(
                    f"  {identifier}: "
                    f"{result['accepted_keys']}"
                )

        identity_after = identity_provider()

        require(
            identity_before == identity_after,
            "Embedding identity changed",
        )

        require(
            before == manager.list_memories(),
            "Authoritative memory changed",
        )

        require(
            client.query_calls == len(QUERIES),
            "Unexpected query embedding count",
        )

        require(
            client.document_calls == 1,
            "Unexpected document embedding count",
        )

        report = {
            "milestone": "7.5.4d.4c.3b",
            "version": ACCEPTANCE_VERSION,
            "status": "PASS",
            "experiment_type": "development_smoke",
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "model_identity": identity_after,
            "policies": [
                policy.to_dict()
                for policy in POLICIES
            ],
            "fixture": {
                "memories": [
                    {
                        "key": key,
                        "content": content,
                        "category": category,
                    }
                    for key, content, category
                    in MEMORIES
                ],
                "queries": list(QUERIES),
            },
            "queries": len(QUERIES),
            "acceptance_evaluations": (
                len(QUERIES) * len(POLICIES)
            ),
            "query_embedding_calls": (
                client.query_calls
            ),
            "document_embedding_calls": (
                client.document_calls
            ),
            "production_equivalent": True,
            "memory_unchanged": True,
            "model_identity_unchanged": True,
            "summary": summarize(observations),
            "observations": observations,
        }

    require(
        not root.exists(),
        "Temporary workspace was not removed",
    )

    report["temporary_workspace_removed"] = True

    report["elapsed_seconds"] = (
        time.perf_counter() - started
    )

    return report


def main():

    report = run_investigation()

    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    path = REPORT_DIRECTORY / (
        f"acceptance_smoke_{timestamp}.json"
    )

    with path.open(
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

    print("\nAcceptance investigation summary:")

    for identifier, summary in (
        report["summary"].items()
    ):

        print(f"\n{identifier}")

        print(
            "  Positive recall:",
            f"{summary['positive_recall']:.1%}",
        )

        precision = summary[
            "positive_precision"
        ]

        print(
            "  Positive precision:",
            (
                f"{precision:.1%}"
                if precision is not None
                else "N/A"
            ),
        )

        print(
            "  Insufficient queries with results:",
            summary[
                "insufficient_with_results"
            ],
        )

        print(
            "  Unrelated queries with results:",
            summary[
                "unrelated_with_results"
            ],
        )

        print(
            "  Total accepted:",
            summary[
                "total_accepted_memories"
            ],
        )

    print("\nStructural verification: PASS")

    print(
        "Query embedding calls:",
        report["query_embedding_calls"],
    )

    print(
        "Acceptance evaluations:",
        report["acceptance_evaluations"],
    )

    print(f"\nReport: {path}")


if __name__ == "__main__":

    main()
