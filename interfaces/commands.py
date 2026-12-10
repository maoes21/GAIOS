
from core.conversation import ConversationManager
from core.memory import MemoryManager
from interfaces.command_result import CommandResult
from interfaces.memory_commands import (
    MEMORY_HELP_TEXT,
    MemoryCommandRouter,
)


HELP_TEXT = """
Available commands:

/help              Show available commands
/new <title>       Create a conversation
/list              List conversations
/resume <id>       Resume a conversation
/status            Show active conversation
/history           Display conversation history
/evidence <query>  Search original user messages
/exit              Close GAIOS
""".strip()


class CommandRouter:

    def __init__(
        self,
        manager: ConversationManager,
        memory_manager: MemoryManager | None = None,
    ):
        self.manager = manager

        self.memory_router = (
            MemoryCommandRouter(memory_manager)
            if memory_manager is not None
            else None
        )

    def execute(self, text: str) -> CommandResult:
        parts = text.strip().split(maxsplit=1)

        if not parts:
            return CommandResult("")

        command = parts[0].lower()
        argument = parts[1].strip() if len(parts) > 1 else ""

        if command in MemoryCommandRouter.COMMANDS:
            if self.memory_router is None:
                return CommandResult(
                    "Persistent memory is unavailable."
                )

            return self.memory_router.execute(text)

        if command == "/help":
            if self.memory_router is None:
                return CommandResult(HELP_TEXT)

            return CommandResult(
                HELP_TEXT + "\n\n" + MEMORY_HELP_TEXT
            )

        if command == "/exit":
            return CommandResult(
                "Goodbye.",
                should_exit=True,
            )

        if command == "/new":
            if not argument:
                return CommandResult(
                    "Usage: /new <title>"
                )

            conversation_id = (
                self.manager.new_conversation(argument)
            )

            return CommandResult(
                f"Created conversation: {argument}\n"
                f"ID: {conversation_id}"
            )

        if command == "/list":
            conversations = (
                self.manager.list_conversations()
            )

            if not conversations:
                return CommandResult(
                    "No conversations found."
                )

            lines = ["Stored conversations:"]

            for conversation in conversations:
                active = (
                    " [active]"
                    if conversation["id"]
                    == self.manager.conversation_id
                    else ""
                )

                lines.append(
                    f"{conversation['id']} | "
                    f"{conversation['title']}{active}"
                )

            return CommandResult("\n".join(lines))

        if command == "/resume":
            if not argument:
                return CommandResult(
                    "Usage: /resume <id>"
                )

            conversations = (
                self.manager.list_conversations()
            )

            matches = [
                conversation
                for conversation in conversations
                if conversation["id"].startswith(argument)
            ]

            if not matches:
                return CommandResult(
                    "Conversation not found."
                )

            if len(matches) > 1:
                return CommandResult(
                    "Ambiguous ID. Use a longer ID."
                )

            conversation = matches[0]

            self.manager.resume_conversation(
                conversation["id"]
            )

            return CommandResult(
                f"Resumed: {conversation['title']}"
            )

        if command == "/status":
            if self.manager.conversation_id is None:
                return CommandResult(
                    "No active conversation."
                )

            return CommandResult(
                f"Conversation: "
                f"{self.manager.conversation_id}\n"
                f"Session: {self.manager.session_id}"
            )

        if command == "/history":
            if self.manager.conversation_id is None:
                return CommandResult(
                    "No active conversation."
                )

            history = self.manager.get_history()

            if not history:
                return CommandResult(
                    "Conversation is empty."
                )

            lines = []

            for message in history:
                lines.append(
                    f"[Message {message['id']} | "
                    f"{message['created_at']}]\n"
                    f"Session: {message['session_id']}\n"
                    f"{message['role'].upper()}: "
                    f"{message['content']}"
                )

            return CommandResult("\n\n".join(lines))

        if command == "/evidence":
            if not argument:
                return CommandResult(
                    "Usage: /evidence <query>"
                )

            if self.manager.conversation_id is None:
                return CommandResult(
                    "No active conversation."
                )

            evidence = (
                self.manager.find_user_evidence(argument)
            )

            if not evidence:
                return CommandResult(
                    "No matching user messages found."
                )

            lines = ["Original user statements:"]

            for message in evidence:
                lines.append(
                    f"[Message {message['id']} | "
                    f"{message['created_at']}]\n"
                    f"Session: {message['session_id']}\n"
                    f"{message['content']}"
                )

            return CommandResult("\n\n".join(lines))

        return CommandResult(
            "Unknown command. Type /help."
        )
