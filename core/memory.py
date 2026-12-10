
import sqlite3

from memory.persistent import MemoryRepository


class MemoryManager:

    def __init__(self, repository: MemoryRepository):
        self.repository = repository

    def remember(
        self,
        key: str,
        content: str,
        category: str = "general",
        source_reference: str | None = None,
    ) -> str:

        try:
            return self.repository.create_memory(
                key=key,
                content=content,
                category=category,
                source_reference=source_reference,
            )

        except sqlite3.IntegrityError as exc:
            if self.repository.get_memory(key) is not None:
                raise ValueError(
                    f"Memory already exists: {key}. "
                    "Use an explicit correction instead."
                ) from exc

            raise

    def recall(self, key: str) -> dict | None:
        return self.repository.get_memory(key)

    def list_memories(
        self,
        category: str | None = None,
    ) -> list[dict]:

        return self.repository.list_memories(
            category=category
        )

    def search(self, query: str) -> list[dict]:
        return self.repository.search_memories(query)

    def correct(
        self,
        key: str,
        content: str,
        source_reference: str | None = None,
    ) -> None:

        updated = self.repository.update_memory(
            key=key,
            content=content,
            source_reference=source_reference,
        )

        if not updated:
            raise KeyError(
                f"Memory not found: {key}"
            )

    def forget(self, key: str) -> None:
        deleted = self.repository.delete_memory(key)

        if not deleted:
            raise KeyError(
                f"Memory not found: {key}"
            )
