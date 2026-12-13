
import time

from benchmarks.metrics import (
    evaluate_query,
    summarize_results,
)


def evaluate_retriever(
    retriever,
    queries: list[dict],
    method: str,
) -> dict:

    records = []

    for query in queries:

        started = time.perf_counter()

        results = retriever.retrieve(
            query["query"]
        )

        elapsed = (
            time.perf_counter() - started
        )

        semantic_error = getattr(
            retriever,
            "last_semantic_error",
            None,
        )

        if semantic_error:
            raise RuntimeError(
                f"Semantic fallback during benchmark "
                f"{method}/{query['id']}: "
                f"{semantic_error}"
            )

        ranked = results[:5]

        keys = [
            memory["key"]
            for memory in ranked
        ]

        details = []

        for rank, memory in enumerate(
            ranked,
            start=1,
        ):
            details.append({
                "rank": rank,

                "key": memory["key"],

                "relevance_score": memory.get(
                    "relevance_score"
                ),

                "lexical_score": memory.get(
                    "lexical_score"
                ),

                "semantic_score": memory.get(
                    "semantic_score"
                ),

                "hybrid_score": memory.get(
                    "hybrid_score"
                ),

                "retrieval_methods": memory.get(
                    "retrieval_methods",
                    [method],
                ),
            })

        records.append({
            "query_id": query["id"],

            "query": query["query"],

            "group": query["group"],

            "split": query["split"],

            "expected": query["expected"],

            "retrieved": keys,

            "results": details,

            "elapsed_seconds": elapsed,

            "metrics": evaluate_query(
                query["expected"],
                keys,
            ),
        })

    groups = sorted({
        record["group"]
        for record in records
    })

    return {
        "method": method,

        "summary": summarize_results(
            records
        ),

        "groups": {
            group: summarize_results([
                record
                for record in records
                if record["group"] == group
            ])
            for group in groups
        },

        "queries": records,
    }


def run_benchmark(
    retrievers: dict,
    queries: list[dict],
) -> dict:

    if not retrievers:
        raise ValueError(
            "At least one retriever is required"
        )

    if not queries:
        raise ValueError(
            "At least one query is required"
        )

    reports = {}

    for method, retriever in retrievers.items():

        print(
            f"Evaluating {method}: "
            f"{len(queries)} queries",
            flush=True,
        )

        reports[method] = evaluate_retriever(
            retriever,
            queries,
            method,
        )

    return reports
