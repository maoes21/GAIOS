
from core.llm import chat
from memory.storage import ConversationStore


def main() -> None:
    store = ConversationStore()
    restored_history = store.get_messages()
    current_history: list[dict[str, str]] = []

    print("GAIOS — Local AI Interface")
    print(f"Loaded {len(restored_history)} previous messages.")
    print("Type /exit to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if user_input.lower() == "/exit":
            print("Goodbye.")
            break

        if not user_input:
            continue

        messages = [
            *restored_history,
            {
                "role": "system",
                "content": (
                    "GAIOS session boundary: The messages above "
                    "were restored from earlier application sessions. "
                    "The messages below are from the current session. "
                    "You may use restored messages as historical "
                    "context, but must distinguish them from current "
                    "session messages."
                ),
            },
            *current_history,
            {"role": "user", "content": user_input},
        ]

        try:
            answer = chat(messages)
        except RuntimeError as exc:
            print(f"\nGAIOS error: {exc}\n")
            continue

        store.add_message("user", user_input)
        store.add_message("assistant", answer)

        current_history.extend([
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": answer},
        ])

        print(f"\nGAIOS: {answer}\n")


if __name__ == "__main__":
    main()
