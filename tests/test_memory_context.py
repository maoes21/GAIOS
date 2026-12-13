
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from core.context import (
    ContextBuilder,
    ContextPolicy,
)
from core.conversation import ConversationManager
from core.memory import MemoryManager
from core.retrieval import MemoryRetriever
from memory.persistent import MemoryRepository
from memory.repository import ConversationRepository


def extract_context(messages):
    content = messages[0]["content"]

    serialized = content.split(
        "\nConversation context:\n",
        1,
    )[1]

    context, _ = json.JSONDecoder().raw_decode(
        serialized
    )

    return context


class TestMemoryContext(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        self.root = Path(directory.name)

        self.repository = ConversationRepository(
            self.root / "conversations.db"
        )

        self.memory_manager = MemoryManager(
            MemoryRepository(
                self.root / "memories.db"
            )
        )

        self.retriever = MemoryRetriever(
            self.memory_manager
        )

        self.inference = Mock(
            return_value="Test response"
        )

        self.manager = ConversationManager(
            self.repository,
            inference=self.inference,
            memory_retriever=self.retriever,
        )

        self.manager.new_conversation(
            "Memory context test"
        )

        self.memory_manager.remember(
            "hardware.gpu",
            "NVIDIA GeForce RTX 2070",
            "hardware",
            source_reference="example:source:1",
        )

        self.memory_manager.remember(
            "development.os",
            "Native Windows",
            "preference",
        )

    def get_inference_context(self):
        messages = self.inference.call_args.args[0]

        return extract_context(messages)

    def test_relevant_memory_is_supplied(self):
        self.manager.send_message(
            "What GPU do I have?"
        )

        context = self.get_inference_context()
        memories = context["persistent_memories"]

        self.assertEqual(len(memories), 1)

        self.assertEqual(
            memories[0]["content"],
            "NVIDIA GeForce RTX 2070",
        )

    def test_irrelevant_memory_is_excluded(self):
        self.manager.send_message(
            "What GPU do I have?"
        )

        context = self.get_inference_context()

        keys = [
            memory["key"]
            for memory in context["persistent_memories"]
        ]

        self.assertNotIn(
            "development.os",
            keys,
        )

    def test_memory_provenance_is_preserved(self):
        self.manager.send_message(
            "What GPU do I have?"
        )

        memory = self.get_inference_context()[
            "persistent_memories"
        ][0]

        self.assertEqual(
            memory["source_type"],
            "user_explicit",
        )

        self.assertEqual(
            memory["source_reference"],
            "example:source:1",
        )

        self.assertIn("memory_id", memory)
        self.assertIn("updated_at", memory)
        self.assertNotIn("relevance_score", memory)

        self.assertEqual(
            memory["retrieval"],
            {
                "methods": ["lexical"],
                "ranking_method": "keyword_overlap",
                "rank": 1,
            },
        )

    def test_cross_conversation_memory(self):
        self.manager.new_conversation(
            "Independent conversation"
        )

        self.manager.send_message(
            "What GPU do I have?"
        )

        context = self.get_inference_context()

        self.assertEqual(context["messages"], [])

        self.assertEqual(
            context["persistent_memories"][0]["key"],
            "hardware.gpu",
        )

    def test_no_relevant_memory(self):
        self.manager.send_message(
            "How do I bake bread?"
        )

        context = self.get_inference_context()

        self.assertEqual(
            context["persistent_memories"],
            [],
        )

    def test_corrected_memory_is_supplied(self):
        self.memory_manager.correct(
            "hardware.gpu",
            "Updated GPU",
        )

        self.manager.send_message(
            "What GPU do I have?"
        )

        memory = self.get_inference_context()[
            "persistent_memories"
        ][0]

        self.assertEqual(
            memory["content"],
            "Updated GPU",
        )

    def test_deleted_memory_is_excluded(self):
        self.memory_manager.forget(
            "hardware.gpu"
        )

        self.manager.send_message(
            "What GPU do I have?"
        )

        context = self.get_inference_context()

        self.assertEqual(
            context["persistent_memories"],
            [],
        )

    def test_memory_budget(self):
        builder = ContextBuilder(
            ContextPolicy(max_memory_chars=400)
        )

        memories = [
            {"content": "A" * 1000},
            {"content": "Small memory"},
        ]

        selected = builder.select_memories(
            memories
        )

        self.assertEqual(
            selected,
            [{"content": "Small memory"}],
        )

        self.assertLessEqual(
            len(json.dumps(
                selected,
                ensure_ascii=False,
            )),
            400,
        )

    def test_memory_truncation_is_reported(self):
        self.manager.context_builder = (
            ContextBuilder(
                ContextPolicy(max_memory_chars=2)
            )
        )

        self.manager.send_message(
            "What GPU do I have?"
        )

        context = self.get_inference_context()

        self.assertTrue(
            context["memories_truncated"]
        )

        self.assertEqual(
            context["persistent_memories"],
            [],
        )

    def test_invalid_memory_budget(self):
        with self.assertRaises(ValueError):
            ContextPolicy(max_memory_chars=1)

    def test_manager_without_retrieval(self):
        manager = ConversationManager(
            self.repository,
            inference=self.inference,
        )

        manager.new_conversation(
            "Memory disabled"
        )

        manager.send_message(
            "What GPU do I have?"
        )

        context = self.get_inference_context()

        self.assertEqual(
            context["persistent_memories"],
            [],
        )

    def test_memory_context_is_not_saved_as_history(self):
        self.manager.send_message(
            "What GPU do I have?"
        )

        history = self.manager.get_history()

        self.assertEqual(len(history), 2)

        self.assertEqual(
            history[0]["content"],
            "What GPU do I have?",
        )

        self.assertEqual(
            history[1]["content"],
            "Test response",
        )

    def test_retrieval_does_not_expose_other_history(self):
        self.manager.send_message(
            "PRIVATE_CONVERSATION_CONTENT"
        )

        self.manager.new_conversation(
            "Separate conversation"
        )

        self.manager.send_message(
            "What GPU do I have?"
        )

        messages = self.inference.call_args.args[0]

        self.assertNotIn(
            "PRIVATE_CONVERSATION_CONTENT",
            messages[0]["content"],
        )

    def test_memory_persists_across_manager_restart(self):
        second_memory_manager = MemoryManager(
            MemoryRepository(
                self.root / "memories.db"
            )
        )

        second_manager = ConversationManager(
            ConversationRepository(
                self.root / "conversations.db"
            ),
            inference=self.inference,
            memory_retriever=MemoryRetriever(
                second_memory_manager
            ),
        )

        second_manager.new_conversation(
            "Restarted application"
        )

        second_manager.send_message(
            "What GPU do I have?"
        )

        context = self.get_inference_context()

        self.assertEqual(
            context["persistent_memories"][0]["key"],
            "hardware.gpu",
        )


if __name__ == "__main__":
    unittest.main()
