
from collections.abc import Callable

from time import perf_counter

from core.context import ContextBuilder

from core.llm import chat_with_metrics

from core.performance import (
    InferenceResult,
    RequestMetrics,
)

from core.retrieval import MemoryRetriever

from core.retrieval_service import RetrievalService

from memory.repository import ConversationRepository


class ConversationManager:

    def __init__(
        self,
        repository: ConversationRepository,

        inference: Callable = chat_with_metrics,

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

        self._last_performance = RequestMetrics()

    @property
    def last_performance(self) -> RequestMetrics:

        return self._last_performance

    def new_conversation(
        self,
        title: str,
    ) -> str:

        conversation_id = (
            self.repository.create_conversation(
                title
            )
        )

        self.resume_conversation(
            conversation_id
        )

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

    def send_message(
        self,
        content: str,
    ) -> str:

        started = perf_counter()

        durations = {
            "retrieval_seconds": None,
            "history_seconds": None,
            "context_seconds": None,
            "inference_seconds": None,
            "persistence_seconds": None,
        }

        inference_metrics = None

        error_code = "validation_failed"

        status = "failed"

        def measure(
            field: str,
            operation: Callable,
        ):

            stage_started = perf_counter()

            try:
                return operation()

            finally:

                durations[field] = (
                    perf_counter() - stage_started
                )

        try:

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

            error_code = "retrieval_failed"

            if self.memory_retriever is not None:

                memories = measure(
                    "retrieval_seconds",

                    lambda: (
                        self.memory_retriever.retrieve(
                            content
                        )
                    ),
                )

            else:

                memories = []

            error_code = "history_failed"

            history = measure(
                "history_seconds",
                self.get_history,
            )

            error_code = "context_failed"

            messages = measure(
                "context_seconds",

                lambda: self.context_builder.build(
                    history=history,

                    current_session_id=(
                        self.session_id
                    ),

                    user_input=content,

                    memories=memories,
                ),
            )

            error_code = "inference_failed"

            result = measure(
                "inference_seconds",

                lambda: self.inference(
                    messages
                ),
            )

            if isinstance(result, InferenceResult):

                answer = result.content

                inference_metrics = result.metrics

            elif isinstance(result, str):

                answer = result

            else:

                raise TypeError(
                    "Unsupported inference result"
                )

            if not isinstance(answer, str):

                raise TypeError(
                    "Inference content must be a string"
                )

            error_code = "persistence_failed"

            measure(
                "persistence_seconds",

                lambda: self.repository.add_exchange(
                    self.session_id,
                    content,
                    answer,
                ),
            )

            status = "success"

            error_code = None

            return answer

        finally:

            self._last_performance = RequestMetrics(
                status=status,

                total_seconds=(
                    perf_counter() - started
                ),

                inference_metrics=inference_metrics,

                error_code=error_code,

                **durations,
            )
