
from collections.abc import Callable

from core.llm import chat
from memory.repository import ConversationRepository


class ConversationManager:

    def __init__(
        self,
        repository: ConversationRepository,
        inference: Callable = chat,
    ):
        self.repository = repository
        self.inference = inference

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
            raise RuntimeError("No active conversation")

        return self.repository.get_messages(
            self.conversation_id
        )

    def send_message(self, content: str) -> str:
        if (
            self.conversation_id is None
            or self.session_id is None
        ):
            raise RuntimeError("No active conversation")

        content = content.strip()

        if not content:
            raise ValueError("Message cannot be empty")

        history = self.get_history()

        messages = [
            {
                "role": message["role"],
                "content": message["content"],
            }
            for message in history
        ]

        messages.append({
            "role": "user",
            "content": content,
        })

        answer = self.inference(messages)

        self.repository.add_exchange(
            self.session_id,
            content,
            answer,
        )

        return answer
