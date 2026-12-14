
import sqlite3

from config.settings import load_settings

from core.conversation import ConversationManager
from core.retrieval_factory import (
    create_retrieval_service,
)

from interfaces.commands import CommandRouter

from memory.repository import ConversationRepository
from memory.database_safety import validate_database_paths


def main() -> None:

    try:
        settings = load_settings()

        paths = validate_database_paths(settings)

        conversation_path = paths[0]

        retrieval_service = create_retrieval_service(
            settings
        )

        repository = ConversationRepository(
            conversation_path
        )

        manager = ConversationManager(
            repository,
            memory_retriever=retrieval_service,
        )

        router = CommandRouter(
            manager,
            memory_manager=retrieval_service.manager,
            retrieval_service=retrieval_service,
        )

    except (
        OSError,
        ValueError,
        RuntimeError,
        sqlite3.Error,
    ) as exc:

        print(f"GAIOS initialization error: {exc}")
        return

    print("GAIOS — Local AI Interface")
    print(f"Model: {settings.model}")

    print(
        f"Conversation database: "
        f"{settings.database_path}"
    )

    print(
        f"Memory database: "
        f"{settings.memory_database_path}"
    )

    print("Persistent memory retrieval: Enabled")

    print(
        f"Retrieval mode: "
        f"{retrieval_service.mode}"
    )

    if retrieval_service.mode == "hybrid":

        print(
            f"Embedding model: "
            f"{settings.embedding_model}"
        )

        print(
            f"Vector database: "
            f"{settings.vector_database_path}"
        )

        print(
            "External embedding access: "
            + (
                "Allowed"
                if settings.allow_external_embeddings
                else "Disabled"
            )
        )

    print("Type /help for available commands.\n")

    conversations = manager.list_conversations()

    if conversations:
        print(router.execute("/list").output)
        print("\nUse /resume or /new to begin.\n")

    else:
        print("Use /new <title> to begin.\n")

    while True:

        try:
            user_input = input("You: ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue

        try:

            if user_input.startswith("/"):

                result = router.execute(user_input)

                print(f"\n{result.output}\n")

                if result.should_exit:
                    break

                continue

            if manager.conversation_id is None:

                print(
                    "\nCreate or resume a conversation "
                    "before sending messages.\n"
                )

                continue

            answer = manager.send_message(user_input)

            diagnostics = (
                retrieval_service.last_diagnostics
            )

            if diagnostics.fallback_used:

                print(
                    "\n[Retrieval notice: semantic "
                    "retrieval unavailable; "
                    "lexical fallback used.]"
                )

            print(f"\nGAIOS: {answer}\n")

        except (
            RuntimeError,
            ValueError,
            OSError,
            sqlite3.Error,
        ) as exc:

            print(f"\nGAIOS error: {exc}\n")


if __name__ == "__main__":
    main()
