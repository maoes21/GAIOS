
import json
import statistics
import tempfile

from dataclasses import replace

from datetime import datetime, timezone

from pathlib import Path

from time import perf_counter

from urllib.parse import urlsplit

from config.settings import load_settings

from core.conversation import ConversationManager

from core.embedding_transport import (
    validate_embedding_endpoint,
)

from core.retrieval_factory import (
    create_retrieval_service,
)

from memory.repository import ConversationRepository


REPORT_DIRECTORY = Path(
    r"E:\GAIOS-Data\Benchmarks\Performance\Reports"
)


CASES = (
    (
        "lexical_first",
        "lexical",
        "What GPU do I have?",
    ),

    (
        "lexical_repeat",
        "lexical",
        "What GPU do I have?",
    ),

    (
        "hybrid_first",
        "hybrid",
        "What graphics accelerator do I have?",
    ),

    (
        "hybrid_repeat",
        "hybrid",
        "What graphics accelerator do I have?",
    ),

    (
        "hybrid_cpu",
        "hybrid",
        "What CPU do I have?",
    ),

    (
        "hybrid_project",
        "hybrid",
        "What is my project codename?",
    ),

    (
        "hybrid_unrelated",
        "hybrid",
        "What is the capital of Japan?",
    ),
)


def validate_local_configuration(settings):

    chat_url = validate_embedding_endpoint(
        settings.ollama_url,

        allow_external=False,
    )

    embed_url = validate_embedding_endpoint(
        settings.embedding_url,

        allow_external=False,
    )

    if urlsplit(chat_url).path != "/api/chat":

        raise ValueError(
            "Diagnostic requires an Ollama "
            "/api/chat endpoint"
        )

    if urlsplit(embed_url).path != "/api/embed":

        raise ValueError(
            "Diagnostic requires an Ollama "
            "/api/embed endpoint"
        )


def format_number(value, decimals=3):

    if value is None:
        return "Unavailable"

    return f"{value:.{decimals}f}"


def run_case(
    manager,
    service,
    name,
    mode,
    query,
):

    manager.new_conversation(
        f"Performance diagnostic: {name}"
    )

    print()
    print("=" * 65)

    print("Case:", name)
    print("Mode:", mode)
    print("Query:", query)

    answer = manager.send_message(query)

    metrics = manager.last_performance

    diagnostics = service.last_diagnostics

    print()
    print("Answer:", answer)

    print()
    print("Request performance:")

    for key, value in metrics.to_dict().items():

        if key == "inference_metrics":
            continue

        print(f"  {key}: {value}")

    print()
    print("Inference metrics:")

    native = metrics.inference_metrics

    if native is None:

        print("  Unavailable")

    else:

        for key, value in native.to_dict().items():

            print(f"  {key}: {value}")

    print()
    print("Retrieval diagnostics:")

    print(
        json.dumps(
            diagnostics.to_dict(),

            indent=2,
        )
    )

    assert metrics.status == "success"

    assert native is not None

    assert len(manager.get_history()) == 2

    return {
        "case": name,

        "mode": mode,

        "query": query,

        "answer": answer,

        "performance": metrics.to_dict(),

        "retrieval": diagnostics.to_dict(),
    }


def summarize(results):

    total_times = [
        item["performance"]["total_seconds"]

        for item in results
    ]

    generation_rates = [
        item["performance"]["inference_metrics"][
            "generation_tokens_per_second"
        ]

        for item in results

        if item["performance"]["inference_metrics"][
            "generation_tokens_per_second"
        ] is not None
    ]

    return {
        "requests": len(results),

        "median_total_seconds": (
            statistics.median(total_times)
        ),

        "minimum_total_seconds": min(total_times),

        "maximum_total_seconds": max(total_times),

        "median_generation_tokens_per_second": (
            statistics.median(generation_rates)

            if generation_rates
            else None
        ),
    }


def main():

    started = perf_counter()

    settings = load_settings()

    validate_local_configuration(settings)

    print("GAIOS - Live Performance Diagnostic")
    print("=" * 65)

    print("Model:", settings.model)

    print(
        "Embedding model:",
        settings.embedding_model,
    )

    print(
        "Thinking:",
        settings.thinking,
    )

    print()
    print(
        "Using temporary synthetic databases."
    )

    results = []

    with tempfile.TemporaryDirectory(
        prefix="gaios_performance_"
    ) as directory:

        root = Path(directory)

        base = replace(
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

        lexical_settings = replace(
            base,

            retrieval_mode="lexical",
        )

        hybrid_settings = replace(
            base,

            retrieval_mode="hybrid",
        )

        lexical = create_retrieval_service(
            lexical_settings
        )

        lexical.manager.remember(
            "hardware.gpu",

            "NVIDIA GeForce RTX 2070",

            "hardware",
        )

        lexical.manager.remember(
            "hardware.cpu",

            "Intel Core i7-9700K",

            "hardware",
        )

        lexical.manager.remember(
            "project.codename",

            "Silver Orbit Seven",

            "project",
        )

        repository = ConversationRepository(
            base.database_path
        )

        lexical_manager = ConversationManager(
            repository,

            memory_retriever=lexical,
        )

        hybrid = None

        hybrid_manager = None

        for name, mode, query in CASES:

            if mode == "lexical":

                manager = lexical_manager

                service = lexical

            else:

                if hybrid is None:

                    hybrid = create_retrieval_service(
                        hybrid_settings
                    )

                    hybrid_manager = ConversationManager(
                        repository,

                        memory_retriever=hybrid,
                    )

                manager = hybrid_manager

                service = hybrid

            results.append(
                run_case(
                    manager,

                    service,

                    name,

                    mode,

                    query,
                )
            )

    summary = summarize(results)

    report = {
        "report_version": 1,

        "created_at": (
            datetime.now(timezone.utc).isoformat()
        ),

        "model": settings.model,

        "embedding_model": (
            settings.embedding_model
        ),

        "thinking": settings.thinking,

        "summary": summary,

        "results": results,

        "elapsed_seconds": (
            perf_counter() - started
        ),
    }

    REPORT_DIRECTORY.mkdir(
        parents=True,

        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (
        REPORT_DIRECTORY
        / f"performance_diagnostic_{timestamp}.json"
    )

    report_path.write_text(
        json.dumps(
            report,

            indent=2,

            ensure_ascii=False,

            allow_nan=False,
        ),

        encoding="utf-8",
    )

    print()
    print("=" * 65)
    print("Performance summary")
    print("=" * 65)

    for item in results:

        performance = item["performance"]

        native = performance["inference_metrics"]

        print(
            f"{item['case']:20} "

            f"Total: "
            f"{format_number(performance['total_seconds'])}s | "

            f"Load: "
            f"{format_number(native['load_seconds'])}s | "

            f"Generation: "
            f"{format_number(native['generation_tokens_per_second'], 2)} tok/s"
        )

    print()
    print(
        "Median total latency:",

        format_number(
            summary["median_total_seconds"]
        ),

        "seconds",
    )

    print(
        "Median generation throughput:",

        format_number(
            summary[
                "median_generation_tokens_per_second"
            ],

            2,
        ),

        "tokens/s",
    )

    print()
    print("Report saved:", report_path)

    print()
    print(
        "Live performance diagnostic completed."
    )


if __name__ == "__main__":
    main()
