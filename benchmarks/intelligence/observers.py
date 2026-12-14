
import json

from copy import deepcopy

from core.context import ContextBuilder


def extract_context(messages):

    if len(messages) != 1:
        raise ValueError(
            "Unexpected context message count"
        )

    message = messages[0]

    if message["role"] != "user":
        raise ValueError(
            "Unexpected context message role"
        )

    marker = "\nConversation context:\n"

    content = message["content"]

    prefix, separator, remainder = (
        content.partition(marker)
    )

    if not separator:
        raise ValueError(
            "Conversation context marker missing"
        )

    decoder = json.JSONDecoder()

    context, end = decoder.raw_decode(
        remainder
    )

    if not isinstance(context, dict):
        raise ValueError(
            "Context must be an object"
        )

    suffix = remainder[end:]

    if not suffix.startswith(
        "\n\nCurrent user request:\n"
    ):
        raise ValueError(
            "Current request marker missing"
        )

    return context


class ObservedRetriever:

    def __init__(self, service):

        self.service = service

        self.manager = service.manager

        self.last_results = []

    def retrieve(self, query):

        self.last_results = []

        results = self.service.retrieve(query)

        self.last_results = deepcopy(results)

        return results

    @property
    def last_diagnostics(self):

        return self.service.last_diagnostics

    @property
    def retrieved_keys(self):

        return [
            memory["key"]
            for memory in self.last_results
        ]


class ObservedContextBuilder(ContextBuilder):

    def __init__(self, policy=None):

        super().__init__(policy)

        self.last_context = None

    def build(
        self,
        history,
        current_session_id,
        user_input,
        memories=None,
    ):

        self.last_context = None

        messages = super().build(
            history=history,
            current_session_id=current_session_id,
            user_input=user_input,
            memories=memories,
        )

        self.last_context = extract_context(
            messages
        )

        return messages

    @property
    def context_keys(self):

        if self.last_context is None:
            return []

        return [
            memory["key"]
            for memory in self.last_context[
                "persistent_memories"
            ]
        ]
