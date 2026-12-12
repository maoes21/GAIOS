
import math
import time

from config.settings import load_settings
from core.embeddings import EmbeddingClient


def cosine_similarity(
    first: list[float],
    second: list[float],
) -> float:

    if not first or len(first) != len(second):
        raise ValueError(
            "Vectors must have matching dimensions"
        )

    first_norm = math.hypot(*first)
    second_norm = math.hypot(*second)

    if first_norm == 0 or second_norm == 0:
        raise ValueError(
            "Cannot compare zero vectors"
        )

    similarity = math.fsum(
        (a / first_norm) * (b / second_norm)
        for a, b in zip(first, second)
    )

    return max(-1.0, min(1.0, similarity))


def main():
    settings = load_settings()

    client = EmbeddingClient(settings)

    documents = [
        (
            "hardware.gpu",
            "Graphics card: NVIDIA GeForce RTX 2070",
        ),
        (
            "hardware.cpu",
            "Processor: Intel Core i7-9700K",
        ),
        (
            "development.os",
            "Prefers native Windows development",
        ),
        (
            "cooking.bread",
            "Bread is made from flour, water and yeast",
        ),
    ]

    queries = [
        "What graphics accelerator do I have?",
        "Which processor is installed in my computer?",
        "Which operating system should I develop on?",
        "How do I bake bread?",
    ]

    print("GAIOS — Embedding Diagnostic")
    print(f"Model: {settings.embedding_model}")
    print(f"Endpoint: {settings.embedding_url}")
    print()

    started = time.perf_counter()

    vectors = client.embed_documents([
        content
        for _, content in documents
    ])

    elapsed = time.perf_counter() - started

    print(f"Documents embedded: {len(vectors)}")
    print(f"Vector dimensions: {len(vectors[0])}")
    print(f"Document embedding time: {elapsed:.3f}s")

    for query in queries:
        started = time.perf_counter()

        query_vector = client.embed_query(query)

        elapsed = time.perf_counter() - started

        ranked = sorted(
            [
                (
                    key,
                    cosine_similarity(
                        query_vector,
                        vector,
                    ),
                )
                for (key, _), vector
                in zip(documents, vectors)
            ],
            key=lambda item: (-item[1], item[0]),
        )

        print()
        print(f"Query: {query}")
        print(f"Query embedding time: {elapsed:.3f}s")
        print("Ranked documents:")

        for key, score in ranked:
            print(f"  {score:.4f} | {key}")


if __name__ == "__main__":
    main()
