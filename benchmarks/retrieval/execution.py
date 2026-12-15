
"""Isolated execution adapters for controlled retrieval experiments."""

from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from benchmarks.evidence_sufficiency import (
    ASSESSMENT_SYSTEM_PROMPT,
    ModelEvidenceAssessor,
    StructuralAssessor,
)

from benchmarks.experimental_retrieval import (
    open_experimental_workspace,
)

from benchmarks.retrieval_acceptance import (
    evaluate_acceptance,
    get_policy,
)

from benchmarks.retrieval_candidates import (
    create_candidate_configuration,
)

from benchmarks.retrieval.dataset import (
    validate_dataset,
)

from benchmarks.retrieval.metrics import (
    evaluate_retrieval,
    evaluate_sufficiency,
)

from core.llm import create_inference

from core.retrieval import MemoryRetriever

from core.retrieval_factory import (
    create_retrieval_service,
)

from core.semantic_retrieval import (
    SemanticDiscoveryPolicy,
    SemanticRetriever,
)

from memory.database_safety import (
    validate_database_paths,
)


EXECUTION_VERSION = "1.0.0"

LOCAL_EMBEDDING_URL = (
    "http://127.0.0.1:11434/api/embed"
)

LOCAL_CHAT_URL = (
    "http://127.0.0.1:11434/api/chat"
)

DISCOVERY_LIMIT = 20

HYBRID_RESULT_LIMIT = 5


def validate_local_settings(settings):

    if settings.allow_external_embeddings:

        raise ValueError(
            "External embeddings are prohibited"
        )

    if settings.embedding_url != LOCAL_EMBEDDING_URL:

        raise ValueError(
            "Benchmark requires local embedding endpoint"
        )

    if settings.ollama_url != LOCAL_CHAT_URL:

        raise ValueError(
            "Benchmark requires local inference endpoint"
        )


def seed_memories(manager, memories):

    if manager.list_memories():

        raise RuntimeError(
            "Benchmark workspace is not empty"
        )

    for memory in memories:

        manager.remember(
            memory["key"],
            memory["content"],
            memory["category"],
        )

    records = manager.list_memories()

    expected = {
        item["key"]: (
            item["category"],
            item["content"],
        )
        for item in memories
    }

    actual = {
        item["key"]: (
            item["category"],
            item["content"],
        )
        for item in records
    }

    if actual != expected:

        raise RuntimeError(
            "Synthetic memory initialization failed"
        )


def memory_snapshot(manager):

    return sorted(
        manager.list_memories(),
        key=lambda item: item["key"],
    )


def memory_keys(records):

    keys = [
        record["key"]
        for record in records
    ]

    if len(keys) != len(set(keys)):

        raise ValueError(
            "Duplicate retrieval memory keys"
        )

    return keys


def require_unchanged_memory(manager, snapshot):

    if memory_snapshot(manager) != snapshot:

        raise RuntimeError(
            "Authoritative benchmark memory changed"
        )


@contextmanager
def open_production_workspace(
    settings,
    dataset,
    *,
    service_factory=create_retrieval_service,
):

    validate_local_settings(settings)
    validate_dataset(dataset)

    with TemporaryDirectory(
        prefix="gaios_production_benchmark_"
    ) as directory:

        root = Path(directory).resolve()

        isolated = replace(
            settings,
            retrieval_mode="hybrid",
            allow_external_embeddings=False,
            database_path=root / "conversations.db",
            memory_database_path=root / "memories.db",
            vector_database_path=root / "vectors.db",
        )

        paths = validate_database_paths(isolated)

        if any(
            path.parent != root
            for path in paths
        ):

            raise RuntimeError(
                "Database escaped benchmark workspace"
            )

        service = service_factory(isolated)

        seed_memories(
            service.manager,
            dataset["memories"],
        )

        snapshot = memory_snapshot(
            service.manager
        )

        try:

            yield isolated, service

        finally:

            require_unchanged_memory(
                service.manager,
                snapshot,
            )


def fuse_rankings(
    lexical_results,
    semantic_results,
    policy,
):

    lexical_keys = memory_keys(
        lexical_results
    )

    semantic_keys = memory_keys(
        semantic_results
    )

    scores = {}

    for keys, weight in (
        (
            lexical_keys,
            policy.lexical_weight,
        ),
        (
            semantic_keys,
            policy.semantic_weight,
        ),
    ):

        for rank, key in enumerate(
            keys,
            start=1,
        ):

            contribution = (
                weight
                / (policy.rank_constant + rank)
            )

            scores[key] = (
                scores.get(key, 0.0)
                + contribution
            )

    ordered = sorted(
        scores,
        key=lambda key: (
            -scores[key],
            key,
        ),
    )

    return [
        {
            "key": key,
            "hybrid_score": scores[key],
        }
        for key in ordered[
            :policy.max_memories
        ]
    ]


class ProductionExecution:

    def __init__(
        self,
        service,
        dataset,
    ):

        self.service = service

        self.known_keys = {
            memory["key"]
            for memory in dataset["memories"]
        }

    def execute(self, case):

        started = perf_counter()

        results = self.service.retrieve(
            case["query"]
        )

        elapsed = perf_counter() - started

        diagnostics = (
            self.service.last_diagnostics.to_dict()
        )

        keys = memory_keys(results)

        return {
            "execution_version": EXECUTION_VERSION,
            "case_id": case["id"],
            "configuration": "production",
            "status": diagnostics["status"],
            "fallback_used": (
                diagnostics["fallback_used"]
            ),
            "discovery": None,
            "acceptance": None,
            "final_keys": keys,
            "final_evaluation": evaluate_retrieval(
                case,
                keys,
                known_memory_keys=self.known_keys,
            ),
            "diagnostics": diagnostics,
            "timing": {
                "production_retrieval_seconds": elapsed,
            },
        }


class ExperimentalExecution:

    def __init__(
        self,
        workspace,
        dataset,
    ):

        if workspace.synchronizer is None:

            raise ValueError(
                "Semantic workspace is required"
            )

        self.workspace = workspace

        self.configuration = (
            workspace.configuration
        )

        self.known_keys = {
            memory["key"]
            for memory in dataset["memories"]
        }

        self.lexical = MemoryRetriever(
            workspace.manager,
            policy=(
                self.configuration.hybrid_lexical_policy
            ),
        )

        self.semantic = SemanticRetriever(
            workspace.synchronizer,
            policy=(
                self.configuration.semantic_policy
            ),
        )

    def synchronize(self):

        started = perf_counter()

        result = (
            self.workspace.synchronizer.synchronize()
        )

        return {
            "result": asdict(result),
            "elapsed_seconds": (
                perf_counter() - started
            ),
        }

    def discover(self, query):

        started = perf_counter()

        lexical_results = self.lexical.retrieve(
            query
        )

        lexical_seconds = (
            perf_counter() - started
        )

        started = perf_counter()

        semantic_results = self.semantic.discover(
            query,
            policy=SemanticDiscoveryPolicy(
                max_candidates=DISCOVERY_LIMIT,
            ),
        )

        semantic_seconds = (
            perf_counter() - started
        )

        return {
            "query": query,
            "lexical_results": lexical_results,
            "semantic_results": semantic_results,
            "lexical_seconds": lexical_seconds,
            "semantic_seconds": semantic_seconds,
        }

    def evaluate_pool(
        self,
        case,
        pool,
        acceptance_identifier,
    ):

        if pool["query"] != case["query"]:

            raise ValueError(
                "Candidate pool query mismatch"
            )

        policy = get_policy(
            acceptance_identifier
        )

        lexical_results = pool["lexical_results"]

        semantic_results = pool["semantic_results"]

        started = perf_counter()

        acceptance = evaluate_acceptance(
            semantic_results,
            policy,
            lexical_results,
        )

        acceptance_seconds = (
            perf_counter() - started
        )

        started = perf_counter()

        final_results = fuse_rankings(
            lexical_results,
            acceptance.candidates,
            self.configuration.hybrid_policy,
        )

        fusion_seconds = (
            perf_counter() - started
        )

        discovered_keys = memory_keys(
            semantic_results
        )

        accepted_keys = acceptance.accepted_keys

        final_keys = memory_keys(
            final_results
        )

        return {
            "execution_version": EXECUTION_VERSION,
            "case_id": case["id"],
            "configuration": (
                f"{self.configuration.identifier}"
                f"-{acceptance_identifier}"
            ),
            "status": "success",
            "fallback_used": False,
            "discovery": {
                "semantic_keys": discovered_keys,
                "lexical_keys": memory_keys(
                    lexical_results
                ),
                "semantic_scores": [
                    {
                        "key": item["key"],
                        "score": item["semantic_score"],
                    }
                    for item in semantic_results
                ],
                "evaluation": evaluate_retrieval(
                    case,
                    discovered_keys,
                    known_memory_keys=self.known_keys,
                ),
            },
            "acceptance": {
                "result": acceptance.to_dict(),
                "evaluation": evaluate_retrieval(
                    case,
                    accepted_keys,
                    known_memory_keys=self.known_keys,
                ),
            },
            "final_keys": final_keys,
            "final_ranking": final_results,
            "final_evaluation": evaluate_retrieval(
                case,
                final_keys,
                known_memory_keys=self.known_keys,
            ),
            "timing": {
                "lexical_seconds": (
                    pool["lexical_seconds"]
                ),
                "semantic_discovery_seconds": (
                    pool["semantic_seconds"]
                ),
                "acceptance_seconds": (
                    acceptance_seconds
                ),
                "fusion_seconds": fusion_seconds,
                "shared_discovery": True,
            },
        }

    def execute(
        self,
        case,
        acceptance_identifier,
    ):

        started = perf_counter()

        pool = self.discover(
            case["query"]
        )

        result = self.evaluate_pool(
            case,
            pool,
            acceptance_identifier,
        )

        result["timing"][
            "shared_discovery"
        ] = False

        result["timing"][
            "pipeline_seconds"
        ] = perf_counter() - started

        return result


@contextmanager
def open_experimental_execution(
    settings,
    dataset,
    representation_identifier,
    *,
    workspace_factory=open_experimental_workspace,
    **workspace_options,
):

    validate_local_settings(settings)
    validate_dataset(dataset)

    configuration = create_candidate_configuration(
        representation_identifier
    )

    with workspace_factory(
        settings,
        configuration,
        mode="hybrid",
        **workspace_options,
    ) as workspace:

        seed_memories(
            workspace.manager,
            dataset["memories"],
        )

        snapshot = memory_snapshot(
            workspace.manager
        )

        try:

            yield ExperimentalExecution(
                workspace,
                dataset,
            )

        finally:

            require_unchanged_memory(
                workspace.manager,
                snapshot,
            )


def prepare_assessment_records(
    dataset,
    evidence_keys,
):

    records = {
        memory["key"]: memory
        for memory in dataset["memories"]
    }

    if len(evidence_keys) != len(
        set(evidence_keys)
    ):

        raise ValueError(
            "Duplicate evidence keys"
        )

    evidence = []

    for key in evidence_keys:

        if key not in records:

            raise ValueError(
                "Unknown evidence key"
            )

        memory = records[key]

        evidence.append({
            "key": key,
            "content": memory["content"],
            "category": memory["category"],
            "source_type": "user_explicit",
            "updated_at": None,
        })

    return evidence


def create_assessor(
    identifier,
    settings,
    *,
    inference=None,
):

    validate_local_settings(settings)

    if identifier == "S0":

        return StructuralAssessor()

    if identifier == "S1":

        if inference is None:

            inference = create_inference(
                settings,
                system_prompt=(
                    ASSESSMENT_SYSTEM_PROMPT
                ),
            )

        return ModelEvidenceAssessor(
            inference
        )

    raise ValueError(
        "Unknown assessor identifier"
    )


def execute_assessment(
    assessor,
    dataset,
    case,
    evidence_keys,
):

    evidence = prepare_assessment_records(
        dataset,
        evidence_keys,
    )

    started = perf_counter()

    result = assessor.assess(
        case["query"],
        evidence,
    )

    elapsed = perf_counter() - started

    evaluation = evaluate_sufficiency(
        case,
        evidence_keys,
        result,
    )

    return {
        "execution_version": EXECUTION_VERSION,
        "case_id": case["id"],
        "configuration": assessor.identifier,
        "status": result.status,
        "evidence_keys": list(evidence_keys),
        "evaluation": evaluation,
        "timing": {
            "assessment_seconds": elapsed,
        },
    }


def compare_final_rankings(
    production,
    experimental,
):

    if (
        production["case_id"]
        != experimental["case_id"]
    ):

        raise ValueError(
            "Cannot compare different benchmark cases"
        )

    comparable = (
        production["status"] == "success"
        and experimental["status"] == "success"
        and not production["fallback_used"]
        and not experimental["fallback_used"]
    )

    production_keys = production["final_keys"]

    experimental_keys = experimental["final_keys"]

    return {
        "case_id": production["case_id"],
        "comparable": comparable,
        "ordered_equivalent": (
            production_keys == experimental_keys
            if comparable
            else None
        ),
        "set_equivalent": (
            set(production_keys)
            == set(experimental_keys)
            if comparable
            else None
        ),
        "production_keys": production_keys,
        "experimental_keys": experimental_keys,
    }
