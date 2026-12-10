
import re
from dataclasses import dataclass

from core.memory import MemoryManager


STOP_WORDS = frozenset("""
    a an and are as at be by can could did do does
    for from had has have how i in is it me my of
    on or our should that the their this to was
    were what when where which who will with would
    you your
""".split())


@dataclass(frozen=True)
class RetrievalPolicy:
    max_memories: int = 5
    min_score: int = 1

    def __post_init__(self):
        if self.max_memories <= 0:
            raise ValueError(
                "Maximum memories must be positive"
            )

        if self.min_score <= 0:
            raise ValueError(
                "Minimum score must be positive"
            )


class MemoryRetriever:

    def __init__(
        self,
        manager: MemoryManager,
        policy: RetrievalPolicy | None = None,
    ):
        self.manager = manager
        self.policy = policy or RetrievalPolicy()

    @staticmethod
    def tokenize(text: str) -> set[str]:
        tokens = re.findall(
            r"[^\W_]+",
            text.casefold(),
        )

        return {
            token
            for token in tokens
            if token not in STOP_WORDS
        }

    def score(
        self,
        query_tokens: set[str],
        memory: dict,
    ) -> int:

        key_tokens = self.tokenize(memory["key"])
        category_tokens = self.tokenize(
            memory["category"]
        )
        content_tokens = self.tokenize(
            memory["content"]
        )

        return (
            5 * len(query_tokens & key_tokens)
            + 2 * len(query_tokens & category_tokens)
            + 3 * len(query_tokens & content_tokens)
        )

    def retrieve(self, query: str) -> list[dict]:
        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        ranked = []

        for memory in self.manager.list_memories():
            score = self.score(
                query_tokens,
                memory,
            )

            if score >= self.policy.min_score:
                ranked.append({
                    **memory,
                    "relevance_score": score,
                })

        ranked.sort(
            key=lambda memory: (
                -memory["relevance_score"],
                memory["key"],
            )
        )

        return ranked[:self.policy.max_memories]
