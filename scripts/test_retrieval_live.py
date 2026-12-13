
import tempfile
import time

from dataclasses import replace
from pathlib import Path

from config.settings import load_settings
from core.embeddings import EmbeddingClient
from core.hybrid_retrieval import HybridRetriever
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


def build_retriever(
    manager,
    repository,
    settings,
):
    client = EmbeddingClient(settings)

    synchronizer = VectorSynchronizer(
        manager,
        repository,
        client,
        identity_provider=lambda: (
            get_embedding_model_identity(settings)
        ),
    )

    lexical = MemoryRetriever(
        manager,
        RetrievalPolicy(
            max_memories=10
        ),
    )

    semantic = SemanticRetriever(
        synchronizer,
        SemanticRetrievalPolicy(
            max_memories=10,
            min_similarity=0.63,
        ),
    )

    return HybridRetriever(
        lexical,
        semantic,
    )


def show_results(
    retriever,
    query,
    expected=None,
):
    started = time.perf_counter()

    results = retriever.retrieve(query)

    elapsed = time.perf_counter() - started

    print()
    print(f"Query: {query}")
    print(f"Elapsed: {elapsed:.3f}s")

    if retriever.last_semantic_error:
        print(
            "Semantic fallback:",
            retriever.last_semantic_error,
        )

    if not results:
        print("No matching memories.")

    for rank, memory in enumerate(
        results,
        start=1,
    ):
        print(
            f"{rank}. {memory['key']}"
            f" | {memory['content']}"
        )

        print(
            f"   Lexical: "
            f"{memory['lexical_score']}"
        )

        semantic_score = memory[
            "semantic_score"
        ]

        if semantic_score is None:
            print("   Semantic: None")
        else:
            print(
                f"   Semantic: "
                f"{semantic_score:.4f}"
            )

        print(
            f"   Hybrid: "
            f"{memory['hybrid_score']:.6f}"
        )

        print(
            "   Methods:",
            ", ".join(
                memory["retrieval_methods"]
            ),
        )

    if expected is not None:
        actual = (
            results[0]["key"]
            if results
            else None
        )

        passed = actual == expected

        print(
            "Expected first result:",
            expected,
        )

        print(
            "Evaluation:",
            "PASS" if passed else "FAIL",
        )

    return results


def main():
    settings = load_settings()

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

        memories = [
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
                "16 GB DDR4",
                "hardware",
            ),
            (
                "development.os",
                "Native Windows",
                "preference",
            ),
            (
                "project.gaios",
                "Build a modular local-first "
                "artificial intelligence system",
                "goal",
            ),
            (
                "cooking.bread",
                "Bread is made from flour, "
                "water and yeast",
                "general",
            ),
        ]

        for key, content, category in memories:
            manager.remember(
                key,
                content,
                category,
            )

        retriever = build_retriever(
            manager,
            repository,
            settings,
        )

        print("GAIOS — Hybrid Retrieval Diagnostic")
        print("Temporary databases:", root)
        print("Embedding model:", settings.embedding_model)

        queries = [
            (
                "What GPU do I have?",
                "hardware.gpu",
            ),
            (
                "What graphics accelerator do I have?",
                "hardware.gpu",
            ),
            (
                "Which processor is installed?",
                "hardware.cpu",
            ),
            (
                "How much RAM do I have?",
                "hardware.ram",
            ),
            (
                "Which operating system should "
                "I develop on?",
                "development.os",
            ),
            (
                "What is my artificial "
                "intelligence project?",
                "project.gaios",
            ),
            (
                "How do I bake bread?",
                "cooking.bread",
            ),
        ]

        correct = 0

        for query, expected in queries:
            results = show_results(
                retriever,
                query,
                expected,
            )

            if (
                results
                and results[0]["key"] == expected
            ):
                correct += 1

        print()
        print("Top-1 evaluation:")
        print(f"{correct}/{len(queries)}")

        print()
        print("Unrelated query evaluation")

        show_results(
            retriever,
            "What is the capital of Japan?",
        )

        print()
        print("Memory correction evaluation")

        manager.correct(
            "hardware.gpu",
            "Fictional test GPU configuration",
        )

        results = show_results(
            retriever,
            "GPU",
            "hardware.gpu",
        )

        assert any(
            memory["key"] == "hardware.gpu"
            and memory["content"]
            == "Fictional test GPU configuration"
            for memory in results
        ), "Corrected memory not retrieved"

        print()
        print("Memory deletion evaluation")

        manager.forget("hardware.gpu")

        results = show_results(
            retriever,
            "GPU",
        )

        assert all(
            memory["key"] != "hardware.gpu"
            for memory in results
        ), "Deleted memory was retrieved"

        print()
        print("Embedding failure evaluation")

        unavailable_settings = replace(
            settings,
            embedding_url=(
                "http://127.0.0.1:1/api/embed"
            ),
            embedding_timeout=3,
        )

        fallback = build_retriever(
            manager,
            repository,
            unavailable_settings,
        )

        results = show_results(
            fallback,
            "CPU",
            "hardware.cpu",
        )

        assert fallback.last_semantic_error

        assert results

        assert all(
            memory["retrieval_methods"]
            == ["lexical"]
            for memory in results
        )

        print()
        print("Lifecycle and fallback checks passed.")


if __name__ == "__main__":
    main()
