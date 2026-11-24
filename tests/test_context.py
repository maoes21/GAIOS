
import json
import unittest

from core.context import ContextBuilder, ContextPolicy


def make_message(
    message_id,
    session_id,
    role,
    content,
):
    return {
        "id": message_id,
        "session_id": session_id,
        "role": role,
        "content": content,
        "created_at": "2026-01-01 12:00:00",
    }


def extract_context(messages):
    content = messages[0]["content"]

    payload = content.split(
        "\nConversation context:\n", 1
    )[1]

    context, _ = json.JSONDecoder().raw_decode(payload)

    return context


class TestContextBuilder(unittest.TestCase):

    def test_session_boundaries(self):
        builder = ContextBuilder()

        history = [
            make_message(
                1, "old-session",
                "user", "Historical message"
            ),
            make_message(
                2, "new-session",
                "user", "Current message"
            ),
        ]

        messages = builder.build(
            history,
            "new-session",
            "Hello",
        )

        context = extract_context(messages)

        self.assertEqual(
            context["messages"][0]["scope"],
            "historical",
        )

        self.assertEqual(
            context["messages"][1]["scope"],
            "current_session",
        )

    def test_message_provenance(self):
        builder = ContextBuilder()

        history = [
            make_message(
                1, "session-1",
                "user", "Silver orbit seven"
            ),
            make_message(
                2, "session-1",
                "assistant", "Blue comet two"
            ),
        ]

        messages = builder.build(
            history,
            "session-2",
            "What did I say?",
        )

        context = extract_context(messages)

        self.assertEqual(
            context["messages"][0]["source"],
            "user",
        )

        self.assertEqual(
            context["messages"][1]["source"],
            "assistant",
        )

        self.assertEqual(
            context["messages"][0]["message_id"],
            1,
        )

    def test_user_evidence_excludes_assistant(self):
        builder = ContextBuilder()

        history = [
            make_message(
                1, "session-1",
                "user",
                "Test phrase: silver orbit seven"
            ),
            make_message(
                2, "session-1",
                "assistant",
                "Test phrase: blue comet two"
            ),
        ]

        evidence = builder.find_user_evidence(
            history,
            "TEST PHRASE",
        )

        self.assertEqual(len(evidence), 1)

        self.assertEqual(
            evidence[0]["content"],
            "Test phrase: silver orbit seven",
        )

    def test_history_limit(self):
        builder = ContextBuilder(
            ContextPolicy(max_history_chars=400)
        )

        history = [
            make_message(
                1, "session-1",
                "user", "A" * 1000
            ),
            make_message(
                2, "session-1",
                "assistant", "Recent message"
            ),
        ]

        messages = builder.build(
            history,
            "session-2",
            "Hello",
        )

        context = extract_context(messages)

        self.assertTrue(
            context["history_truncated"]
        )

        self.assertEqual(
            len(context["messages"]),
            1,
        )

        self.assertEqual(
            context["messages"][0]["message_id"],
            2,
        )

    def test_empty_history(self):
        builder = ContextBuilder()

        messages = builder.build(
            [],
            "session-1",
            "Hello",
        )

        context = extract_context(messages)

        self.assertEqual(context["messages"], [])
        self.assertFalse(context["history_truncated"])

        self.assertTrue(
            messages[0]["content"].endswith("Hello")
        )

    def test_invalid_history_limit(self):
        with self.assertRaises(ValueError):
            ContextPolicy(max_history_chars=0)


if __name__ == "__main__":
    unittest.main()
