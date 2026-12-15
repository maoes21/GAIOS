
import tempfile

from dataclasses import replace
from pathlib import Path

from core.conversation import ConversationManager
from core.llm import chat_with_metrics
from core.retrieval_factory import (
    create_retrieval_service,
)

from memory.repository import (
    ConversationRepository,
)

from benchmarks.intelligence.evaluator import (
    evaluate_case,
    summarize_results,
)

from benchmarks.intelligence.observers import (
    ObservedRetriever,
    ObservedContextBuilder,
)


def memory_snapshot(manager):

    return sorted(
        manager.list_memories(),
        key=lambda memory: memory["key"],
    )


def run_case(
    case,
    settings,
    inference=chat_with_metrics,
    service_factory=create_retrieval_service,
    context_builder_factory=ObservedContextBuilder,
):

    result = {
        "case_id": case["id"],
        "split": case["split"],
        "dimension": case["dimension"],
        "mode": settings.retrieval_mode,
        "query": case["query"],
        "human_expectation": (
            case["human_expectation"]
        ),
        "execution_status": "failed",
        "error_code": None,
        "answer": None,
        "retrieved_keys": [],
        "context_keys": [],
        "context": None,
        "retrieval": None,
        "performance": None,
        "evaluation": None,
        "memory_unchanged": None,
    }

    manager = None
    observer = None
    builder = None
    service = None
    before = None

    stage = "initialization_failed"

    with tempfile.TemporaryDirectory(
        prefix="gaios_intelligence_"
    ) as directory:

        root = Path(directory)

        isolated = replace(
            settings,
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

        try:

            service = service_factory(isolated)

            stage = "memory_seeding_failed"

            for memory in case["memories"]:

                service.manager.remember(
                    memory["key"],
                    memory["content"],
                    memory["category"],
                )

            before = memory_snapshot(
                service.manager
            )

            stage = "conversation_setup_failed"

            repository = ConversationRepository(
                isolated.database_path
            )

            observer = ObservedRetriever(
                service
            )

            builder = context_builder_factory()

            manager = ConversationManager(
                repository,
                inference=inference,
                context_builder=builder,
                memory_retriever=observer,
            )

            conversation_id = (
                manager.new_conversation(
                    f"Intelligence case {case['id']}"
                )
            )

            if case["history"]:

                for message in case["history"]:

                    repository.add_message(
                        manager.session_id,
                        message["role"],
                        message["content"],
                    )

                manager.resume_conversation(
                    conversation_id
                )

            stage = "request_failed"

            answer = manager.send_message(
                case["query"]
            )

            result["answer"] = answer

            stage = "verification_failed"

            after = memory_snapshot(
                service.manager
            )

            unchanged = before == after

            result["memory_unchanged"] = unchanged

            history = manager.get_history()

            if len(history) != (
                len(case["history"]) + 2
            ):
                raise RuntimeError(
                    "Unexpected conversation history"
                )

            if history[-2]["content"] != (
                case["query"].strip()
            ):
                raise RuntimeError(
                    "User message was not preserved"
                )

            if history[-2]["role"] != "user":
                raise RuntimeError(
                    "Invalid persisted user role"
                )

            if history[-1]["role"] != "assistant":
                raise RuntimeError(
                    "Invalid persisted assistant role"
                )

            if history[-1]["content"] != answer:
                raise RuntimeError(
                    "Assistant answer was not preserved"
                )

            result["evaluation"] = evaluate_case(
                case=case,
                answer=answer,
                retrieved_keys=(
                    observer.retrieved_keys
                ),
                context_keys=(
                    builder.context_keys
                ),
                memory_unchanged=unchanged,
            )

            result["execution_status"] = "success"

        except Exception as exc:

            result["error_code"] = stage

            result["error_type"] = (
                type(exc).__name__
            )

        finally:

            if manager is not None:

                result["performance"] = (
                    manager.last_performance.to_dict()
                )

            if service is not None:

                result["retrieval"] = (
                    service.last_diagnostics.to_dict()
                )

            if observer is not None:

                result["retrieved_keys"] = (
                    observer.retrieved_keys
                )

            if builder is not None:

                result["context"] = (
                    builder.last_context
                )

                result["context_keys"] = (
                    builder.context_keys
                )

            if (
                service is not None
                and before is not None
                and result["memory_unchanged"] is None
            ):

                try:

                    result["memory_unchanged"] = (
                        before
                        == memory_snapshot(
                            service.manager
                        )
                    )

                except Exception:

                    result["memory_unchanged"] = None

    return result


def run_benchmark(
    cases,
    settings,
    inference=chat_with_metrics,
    service_factory=create_retrieval_service,
    progress=None,
    context_builder_factory=ObservedContextBuilder,
):

    if not cases:
        raise ValueError("No benchmark cases")

    results = []

    for index, case in enumerate(
        cases,
        start=1,
    ):

        result = run_case(
            case=case,
            settings=settings,
            inference=inference,
            service_factory=service_factory,
            context_builder_factory=(
                context_builder_factory
            ),
        )

        results.append(result)

        if progress is not None:

            progress(
                index,
                len(cases),
                result,
            )

    return {
        "summary": summarize_results(results),
        "results": results,
    }
