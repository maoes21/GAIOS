
from core.conversation import ConversationManager
from core.memory import MemoryManager
from core.retrieval_service import RetrievalService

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
/retrieval-status  Show latest retrieval diagnostics
/performance       Show latest request performance
/exit              Close GAIOS
""".strip()


class CommandRouter:

    def __init__(
        self,
        manager: ConversationManager,
        memory_manager: MemoryManager | None = None,
        retrieval_service: RetrievalService | None = None,
    ):

        self.manager = manager

        self.retrieval_service = retrieval_service

        if retrieval_service is not None:

            if (
                manager.memory_retriever
                is not retrieval_service
            ):

                raise ValueError(
                    "Conversation Manager and Command "
                    "Router must share the same "
                    "retrieval service"
                )

            if memory_manager is None:

                memory_manager = (
                    retrieval_service.manager
                )

            elif (
                memory_manager
                is not retrieval_service.manager
            ):

                raise ValueError(
                    "Memory commands and retrieval "
                    "must share the same Memory Manager"
                )

        self.memory_router = (
            MemoryCommandRouter(memory_manager)
            if memory_manager is not None
            else None
        )

    def _retrieval_status(self) -> CommandResult:

        if self.retrieval_service is None:

            return CommandResult(
                "Retrieval diagnostics are unavailable."
            )

        diagnostics = (
            self.retrieval_service.last_diagnostics
        )

        methods = (
            ", ".join(
                diagnostics.retrieval_methods
            )
            or "None"
        )

        fallback = (
            "Yes"
            if diagnostics.fallback_used
            else "No"
        )

        lines = [
            f"Retrieval mode: "
            f"{diagnostics.configured_mode}",

            f"Last status: "
            f"{diagnostics.status}",

            f"Returned memories: "
            f"{diagnostics.result_count}",

            f"Retrieval methods: "
            f"{methods}",

            f"Elapsed time: "
            f"{diagnostics.elapsed_seconds:.3f}s",

            f"Fallback used: "
            f"{fallback}",

            f"Error code: "
            f"{diagnostics.error_code or 'None'}",
        ]

        return CommandResult(
            "\n".join(lines)
        )

    def _performance_status(self) -> CommandResult:

        metrics = self.manager.last_performance

        def seconds(value):

            if value is None:
                return "Unavailable"

            return f"{value:.6f}s"

        def count(value):

            if value is None:
                return "Unavailable"

            return str(value)

        def throughput(value):

            if value is None:
                return "Unavailable"

            return f"{value:.2f} tokens/s"

        lines = [
            "Request performance:",

            f"Status: {metrics.status}",

            f"Total: "
            f"{seconds(metrics.total_seconds)}",

            f"Retrieval: "
            f"{seconds(metrics.retrieval_seconds)}",

            f"History loading: "
            f"{seconds(metrics.history_seconds)}",

            f"Context construction: "
            f"{seconds(metrics.context_seconds)}",

            f"Inference: "
            f"{seconds(metrics.inference_seconds)}",

            f"Persistence: "
            f"{seconds(metrics.persistence_seconds)}",

            f"Application overhead: "
            f"{seconds(metrics.application_overhead_seconds)}",

            f"Error code: "
            f"{metrics.error_code or 'None'}",
        ]

        native = metrics.inference_metrics

        lines.append("")
        lines.append("Inference provider metrics:")

        if native is None:

            lines.append("Unavailable")

        else:

            lines.extend([
                f"Provider wall time: "
                f"{seconds(native.wall_seconds)}",

                f"Provider total: "
                f"{seconds(native.total_seconds)}",

                f"Model loading: "
                f"{seconds(native.load_seconds)}",

                f"Prompt evaluation: "
                f"{seconds(native.prompt_eval_seconds)}",

                f"Generation: "
                f"{seconds(native.generation_seconds)}",

                f"Prompt tokens: "
                f"{count(native.prompt_tokens)}",

                f"Generated tokens: "
                f"{count(native.generated_tokens)}",

                f"Prompt throughput: "
                f"{throughput(native.prompt_tokens_per_second)}",

                f"Generation throughput: "
                f"{throughput(native.generation_tokens_per_second)}",
            ])

        return CommandResult(
            "\n".join(lines)
        )

    def execute(self, text: str) -> CommandResult:

        parts = text.strip().split(maxsplit=1)

        if not parts:
            return CommandResult("")

        command = parts[0].lower()

        argument = (
            parts[1].strip()
            if len(parts) > 1
            else ""
        )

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

        if command == "/retrieval-status":

            if argument:

                return CommandResult(
                    "Usage: /retrieval-status"
                )

            return self._retrieval_status()

        if command == "/performance":

            if argument:

                return CommandResult(
                    "Usage: /performance"
                )

            return self._performance_status()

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

            return CommandResult(
                "\n".join(lines)
            )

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

            return CommandResult(
                "\n\n".join(lines)
            )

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

            return CommandResult(
                "\n\n".join(lines)
            )

        return CommandResult(
            "Unknown command. Type /help."
        )
