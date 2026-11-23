
from core.llm import chat


def main() -> None:
    print("GAIOS — Local AI Interface")
    print("Type /exit to quit.\n")

    history: list[dict[str, str]] = []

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
            *history,
            {"role": "user", "content": user_input},
        ]

        try:
            answer = chat(messages)
        except RuntimeError as exc:
            print(f"\nGAIOS error: {exc}\n")
            continue

        history.append({
            "role": "user",
            "content": user_input,
        })
        history.append({
            "role": "assistant",
            "content": answer,
        })

        print(f"\nGAIOS: {answer}\n")


if __name__ == "__main__":
    main()
