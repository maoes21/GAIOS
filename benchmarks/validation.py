
import math

from dataclasses import asdict

from benchmarks.dataset import (
    dataset_fingerprint,
    select_queries,
)

from benchmarks.metrics import (
    evaluate_query,
    summarize_results,
)

from core.retrieval import RetrievalPolicy

from core.semantic_retrieval import (
    SemanticRetrievalPolicy,
)

from core.hybrid_retrieval import (
    HybridRetrievalPolicy,
)


VALIDATION_PROTOCOL_VERSION = "1.0.0"

EXPECTED_DATASET_VERSION = "1.0.0"

EXPECTED_DATASET_FINGERPRINT = (
    "3c2e63936499a36c9bd52c4ea953335c1"
    "a059ccec1722314e0ffe058c3eda7e2"
)

EXPECTED_MODEL_IDENTITY = (
    "nomic-embed-text:latest@"
    "0a109f422b47e3a30ba2b10eca18548e9"
    "44e8a23073ee3f3e947efcf3c45e59f"
)

EXPECTED_VECTOR_DIMENSIONS = 768

EXPECTED_MEMORY_COUNT = 24

EXPECTED_QUERY_COUNT = 20

EXPECTED_POSITIVE_COUNT = 16

EXPECTED_NEGATIVE_COUNT = 4

TOLERANCE = 1e-12


LEXICAL_POLICY = RetrievalPolicy(
    max_memories=10,
    min_score=1,
)

SEMANTIC_POLICY = SemanticRetrievalPolicy(
    max_memories=10,
    min_similarity=0.63,
)

BASELINE_POLICY = HybridRetrievalPolicy(
    max_memories=5,
    rank_constant=10,
    lexical_weight=1.0,
    semantic_weight=1.0,
)

CANDIDATE_POLICY = HybridRetrievalPolicy(
    max_memories=5,
    rank_constant=10,
    lexical_weight=0.25,
    semantic_weight=1.0,
)


HIGHER_IS_BETTER = (
    "top1_accuracy",
    "hit_at_3",
    "recall_at_5",
    "mrr_at_5",
    "returned_precision",
)

LOWER_IS_BETTER = (
    "false_positive_rate",
    "mean_irrelevant_results",
)

RANKING_METRICS = (
    "top1_accuracy",
    "hit_at_3",
    "mrr_at_5",
)


def frozen_configuration() -> dict:

    return {
        "protocol_version": (
            VALIDATION_PROTOCOL_VERSION
        ),

        "lexical": asdict(
            LEXICAL_POLICY
        ),

        "semantic": asdict(
            SEMANTIC_POLICY
        ),

        "baseline": {
            **asdict(BASELINE_POLICY),
            "algorithm": "standard_rrf",
        },

        "candidate": {
            **asdict(CANDIDATE_POLICY),
            "algorithm": "weighted_rrf",
        },

        "acceptance_criteria": {
            "higher_is_better": list(
                HIGHER_IS_BETTER
            ),

            "lower_is_better": list(
                LOWER_IS_BETTER
            ),

            "ranking_improvement_required": list(
                RANKING_METRICS
            ),

            "tolerance": TOLERANCE,
        },

        "evaluation_cutoff": 5,

        "dataset_split": "validation",
    }


def verify_dataset(dataset: dict) -> list[dict]:

    if dataset["version"] != EXPECTED_DATASET_VERSION:
        raise RuntimeError(
            "Unexpected validation dataset version"
        )

    if (
        dataset_fingerprint(dataset)
        != EXPECTED_DATASET_FINGERPRINT
    ):
        raise RuntimeError(
            "Validation dataset fingerprint mismatch"
        )

    if (
        len(dataset["memories"])
        != EXPECTED_MEMORY_COUNT
    ):
        raise RuntimeError(
            "Unexpected memory count"
        )

    queries = select_queries(
        dataset,
        "validation",
    )

    if len(queries) != EXPECTED_QUERY_COUNT:
        raise RuntimeError(
            "Unexpected validation query count"
        )

    positive_count = sum(
        bool(query["expected"])
        for query in queries
    )

    negative_count = (
        len(queries) - positive_count
    )

    if (
        positive_count != EXPECTED_POSITIVE_COUNT
        or negative_count != EXPECTED_NEGATIVE_COUNT
    ):
        raise RuntimeError(
            "Unexpected validation split composition"
        )

    return queries


def verify_model_identity(identity: str):

    if identity != EXPECTED_MODEL_IDENTITY:
        raise RuntimeError(
            "Embedding model identity differs "
            "from the frozen calibration model"
        )


def verify_vector_dimensions(dimensions: int):

    if dimensions != EXPECTED_VECTOR_DIMENSIONS:
        raise RuntimeError(
            "Unexpected embedding dimensions"
        )


def enrich_report(report: dict) -> dict:

    records = report["queries"]

    if not records:
        raise ValueError(
            "Validation report contains no queries"
        )

    query_ids = set()

    enriched_records = []

    for record in records:

        if record["split"] != "validation":
            raise ValueError(
                "Non-validation query detected"
            )

        query_id = record["query_id"]

        if query_id in query_ids:
            raise ValueError(
                "Duplicate validation query ID"
            )

        query_ids.add(query_id)

        retrieved = record["retrieved"]

        if len(retrieved) > 5:
            raise ValueError(
                "Retrieval limit exceeded"
            )

        if len(set(retrieved)) != len(retrieved):
            raise ValueError(
                "Duplicate retrieved memory keys"
            )

        expected = set(record["expected"])

        relevant = [
            key
            for key in retrieved
            if key in expected
        ]

        irrelevant = [
            key
            for key in retrieved
            if key not in expected
        ]

        missing = sorted(
            expected.difference(retrieved)
        )

        enriched_records.append({
            **record,

            "metrics": evaluate_query(
                record["expected"],
                retrieved,
            ),

            "relevant": relevant,

            "irrelevant": irrelevant,

            "missing": missing,

            "relevant_count": len(relevant),

            "irrelevant_count": len(irrelevant),

            "returned_count": len(retrieved),
        })

    def summarize(records):

        summary = summarize_results(
            records
        )

        relevant = sum(
            record["relevant_count"]
            for record in records
        )

        irrelevant = sum(
            record["irrelevant_count"]
            for record in records
        )

        returned = relevant + irrelevant

        summary.update({
            "total_relevant_results": relevant,

            "total_irrelevant_results": irrelevant,

            "total_returned_results": returned,

            "returned_precision": (
                relevant / returned
                if returned
                else None
            ),

            "mean_irrelevant_results": (
                irrelevant / len(records)
            ),

            "mean_returned_results": (
                returned / len(records)
            ),
        })

        return summary

    return {
        **report,

        "summary": summarize(
            enriched_records
        ),

        "queries": enriched_records,

        "groups": {
            group: summarize([
                record
                for record in enriched_records
                if record["group"] == group
            ])
            for group in sorted({
                record["group"]
                for record in enriched_records
            })
        },
    }


def compare_reports(
    baseline: dict,
    candidate: dict,
) -> dict:

    baseline_records = baseline["queries"]

    candidate_records = candidate["queries"]

    if (
        not baseline_records
        or len(baseline_records)
        != len(candidate_records)
    ):
        raise ValueError(
            "Validation query count mismatch"
        )

    comparisons = []

    for original, proposed in zip(
        baseline_records,
        candidate_records,
    ):

        for field in (
            "query_id",
            "query",
            "group",
            "split",
            "expected",
        ):

            if original[field] != proposed[field]:
                raise ValueError(
                    f"Validation query mismatch: "
                    f"{field}"
                )

        comparisons.append({
            "query_id": original["query_id"],

            "query": original["query"],

            "group": original["group"],

            "expected": original["expected"],

            "baseline_retrieved": (
                original["retrieved"]
            ),

            "candidate_retrieved": (
                proposed["retrieved"]
            ),

            "baseline_missing": (
                original["missing"]
            ),

            "candidate_missing": (
                proposed["missing"]
            ),

            "ranking_changed": (
                original["retrieved"]
                != proposed["retrieved"]
            ),

            "top1_before": (
                original["metrics"]["top1"]
            ),

            "top1_after": (
                proposed["metrics"]["top1"]
            ),

            "reciprocal_rank_before": (
                original["metrics"][
                    "reciprocal_rank"
                ]
            ),

            "reciprocal_rank_after": (
                proposed["metrics"][
                    "reciprocal_rank"
                ]
            ),
        })

    original = baseline["summary"]

    proposed = candidate["summary"]

    checks = {}

    for metric in (
        *HIGHER_IS_BETTER,
        *LOWER_IS_BETTER,
    ):

        before = original[metric]

        after = proposed[metric]

        if (
            before is None
            or after is None
            or not math.isfinite(before)
            or not math.isfinite(after)
        ):
            raise ValueError(
                f"Unavailable validation metric: "
                f"{metric}"
            )

        delta = after - before

        higher = metric in HIGHER_IS_BETTER

        improvement = (
            delta if higher else -delta
        )

        checks[metric] = {
            "baseline": before,

            "candidate": after,

            "delta": delta,

            "passed": (
                improvement >= -TOLERANCE
            ),

            "improved": (
                improvement > TOLERANCE
            ),
        }

    all_passed = all(
        check["passed"]
        for check in checks.values()
    )

    ranking_improved = any(
        checks[metric]["improved"]
        for metric in RANKING_METRICS
    )

    if not all_passed:

        decision = "retain_baseline"

        reason = (
            "Candidate failed one or more "
            "non-regression requirements"
        )

    elif not ranking_improved:

        decision = "retain_baseline"

        reason = (
            "Candidate demonstrated no "
            "strict ranking improvement"
        )

    else:

        decision = "accept_candidate"

        reason = (
            "All non-regression requirements "
            "passed and ranking improved"
        )

    return {
        "decision": decision,

        "reason": reason,

        "all_requirements_passed": all_passed,

        "ranking_improved": ranking_improved,

        "checks": checks,

        "changed_query_count": sum(
            comparison["ranking_changed"]
            for comparison in comparisons
        ),

        "query_comparisons": comparisons,
    }
