
import sqlite3

from config.settings import load_settings
from core.conversation import ConversationManager
from core.memory import MemoryManager
from core.retrieval import MemoryRetriever
from interfaces.commands import CommandRouter
from memory.repository import ConversationRepository
from memory.persistent import MemoryRepository


def main() -> None:
    try:
        settings = load_settings()

        if (
            settings.database_path.resolve()
            == settings.memory_database_path.resolve()
        ):
            raise ValueError(
                "Conversation and memory databases "
                "must use separate files"
            )

        repository = ConversationRepository(
            settings.database_path
        )

        memory_repository = MemoryRepository(
            settings.memory_database_path
        )

        memory_manager = MemoryManager(
            memory_repository
        )

        memory_retriever = MemoryRetriever(
            memory_manager
        )

        manager = ConversationManager(
            repository,
            memory_retriever=memory_retriever,
        )

        router = CommandRouter(
            manager,
            memory_manager=memory_manager,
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
