
from core.memory import MemoryManager
from interfaces.command_result import CommandResult
from memory.persistent import MEMORY_CATEGORIES


MEMORY_HELP_TEXT = """
Memory commands:

/remember <category> <key> <content>
    Create a persistent memory

/recall <key>
    Retrieve a specific memory

/memories [category]
    List stored memories

/search-memory <query>
    Search persistent memories

/correct <key> <content>
    Correct an existing memory

/forget <key> --confirm
    Delete a persistent memory

Categories:
    fact, preference, hardware, decision,
    goal, project, general
""".strip()


class MemoryCommandRouter:

    COMMANDS = frozenset({
        "/remember",
        "/recall",
        "/memories",
        "/search-memory",
        "/correct",
        "/forget",
    })

    def __init__(self, manager: MemoryManager):
        self.manager = manager

    @staticmethod
    def _format_memory(memory: dict) -> str:
        return (
            f"Key: {memory['key']}\n"
            f"Category: {memory['category']}\n"
            f"Content: {memory['content']}\n"
            f"Source: {memory['source_type']}\n"
            f"Source reference: "
            f"{memory['source_reference'] or 'None'}\n"
            f"Created: {memory['created_at']}\n"
            f"Updated: {memory['updated_at']}"
        )

    @staticmethod
    def _format_list(memories: list[dict]) -> str:
        if not memories:
            return "No matching memories found."

        lines = [
            f"Matching memories: {len(memories)}",
            "",
        ]

        for memory in memories:
            lines.append(
                f"{memory['key']} | "
                f"{memory['category']} | "
                f"{memory['content']}"
            )

        return "\n".join(lines)

    def execute(self, text: str) -> CommandResult:
        parts = text.strip().split(maxsplit=1)

        if not parts:
            return CommandResult("")

        command = parts[0].lower()
        argument = parts[1].strip() if len(parts) > 1 else ""

        try:
            if command == "/remember":
                fields = argument.split(maxsplit=2)

                if len(fields) != 3:
                    return CommandResult(
                        "Usage: /remember "
                        "<category> <key> <content>"
                    )

                category, key, content = fields

                memory_id = self.manager.remember(
                    key=key,
                    content=content,
                    category=category,
                )

                return CommandResult(
                    f"Memory created: "
                    f"{key.strip().casefold()}\n"
                    f"ID: {memory_id}"
                )

            if command == "/recall":
                if not argument:
                    return CommandResult(
                        "Usage: /recall <key>"
                    )

                memory = self.manager.recall(argument)

                if memory is None:
                    return CommandResult(
                        "Memory not found."
                    )

                return CommandResult(
                    self._format_memory(memory)
                )

            if command == "/memories":
                category = (
                    argument.casefold()
                    if argument else None
                )

                if (
                    category is not None
                    and category not in MEMORY_CATEGORIES
                ):
                    return CommandResult(
                        f"Invalid memory category: {category}"
                    )

                memories = self.manager.list_memories(
                    category=category
                )

                return CommandResult(
                    self._format_list(memories)
                )

            if command == "/search-memory":
                if not argument:
                    return CommandResult(
                        "Usage: /search-memory <query>"
                    )

                memories = self.manager.search(argument)

                return CommandResult(
                    self._format_list(memories)
                )

            if command == "/correct":
                fields = argument.split(maxsplit=1)

                if len(fields) != 2:
                    return CommandResult(
                        "Usage: /correct <key> <content>"
                    )

                key, content = fields

                self.manager.correct(
                    key=key,
                    content=content,
                )

                return CommandResult(
                    f"Memory corrected: "
                    f"{key.strip().casefold()}"
                )

            if command == "/forget":
                fields = argument.split()

                if len(fields) != 2 or fields[1] != "--confirm":
                    return CommandResult(
                        "Deletion requires confirmation.\n"
                        "Usage: /forget <key> --confirm"
                    )

                key = fields[0]

                self.manager.forget(key)

                return CommandResult(
                    f"Memory deleted: "
                    f"{key.strip().casefold()}"
                )

        except ValueError as exc:
            return CommandResult(str(exc))

        except KeyError as exc:
            return CommandResult(str(exc.args[0]))

        return CommandResult(
            "Unknown memory command."
        )
