
from collections.abc import Callable

from core.context import ContextBuilder
from core.llm import chat
from core.retrieval import MemoryRetriever
from core.retrieval_service import RetrievalService
from memory.repository import ConversationRepository


class ConversationManager:

    def __init__(
        self,
        repository: ConversationRepository,
        inference: Callable = chat,
        context_builder: ContextBuilder | None = None,
        memory_retriever: (
            MemoryRetriever | RetrievalService | None
        ) = None,
    ):
        self.repository = repository
        self.inference = inference

        self.context_builder = (
            context_builder or ContextBuilder()
        )

        self.memory_retriever = memory_retriever

        self.conversation_id: str | None = None
        self.session_id: str | None = None

    def new_conversation(self, title: str) -> str:
        conversation_id = (
            self.repository.create_conversation(title)
        )

        self.resume_conversation(conversation_id)

        return conversation_id

    def resume_conversation(
        self,
        conversation_id: str,
    ) -> None:

        session_id = self.repository.create_session(
            conversation_id
        )

        self.conversation_id = conversation_id
        self.session_id = session_id

    def list_conversations(self) -> list[dict]:
        return self.repository.list_conversations()

    def get_history(self) -> list[dict]:
        if self.conversation_id is None:
            raise RuntimeError(
                "No active conversation"
            )

        return self.repository.get_messages(
            self.conversation_id
        )

    def find_user_evidence(
        self,
        query: str,
    ) -> list[dict]:

        return self.context_builder.find_user_evidence(
            self.get_history(),
            query,
        )

    def send_message(self, content: str) -> str:
        if (
            self.conversation_id is None
            or self.session_id is None
        ):
            raise RuntimeError(
                "No active conversation"
            )

        content = content.strip()

        if not content:
            raise ValueError(
                "Message cannot be empty"
            )

        memories = (
            self.memory_retriever.retrieve(content)
            if self.memory_retriever is not None
            else []
        )

        messages = self.context_builder.build(
            history=self.get_history(),
            current_session_id=self.session_id,
            user_input=content,
            memories=memories,
        )

        answer = self.inference(messages)

        self.repository.add_exchange(
            self.session_id,
            content,
            answer,
        )

        return answer
