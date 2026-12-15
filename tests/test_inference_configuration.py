
import hashlib
import io
import json
import unittest

from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

from config.settings import Settings

from core.llm import (
    SYSTEM_PROMPT,
    chat,
    chat_with_metrics,
    create_inference,
    resolve_system_prompt,
)

from core.performance import InferenceResult


EXPECTED_PRODUCTION_PROMPT_SHA256 = (
    "06211c834f8f6061d4a95846017bbcab3d2db9cd1aca5e65a6414b1e38bd125a"
)


class TestSystemPromptResolution(unittest.TestCase):

    def test_default_prompt(self):

        self.assertEqual(
            resolve_system_prompt(),
            SYSTEM_PROMPT,
        )

    def test_explicit_none_uses_default(self):

        self.assertEqual(
            resolve_system_prompt(None),
            SYSTEM_PROMPT,
        )

    def test_custom_prompt(self):

        self.assertEqual(
            resolve_system_prompt("Experimental prompt"),
            "Experimental prompt",
        )

    def test_prompt_whitespace_preserved(self):

        prompt = "\n  Experimental prompt  \n"

        self.assertEqual(
            resolve_system_prompt(prompt),
            prompt,
        )

    def test_empty_prompt_rejected(self):

        with self.assertRaises(ValueError):

            resolve_system_prompt("")

    def test_whitespace_prompt_rejected(self):

        with self.assertRaises(ValueError):

            resolve_system_prompt(" \n\t ")

    def test_non_string_prompt_rejected(self):

        with self.assertRaises(TypeError):

            resolve_system_prompt(123)

    def test_production_prompt_fingerprint(self):

        fingerprint = hashlib.sha256(
            SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest()

        self.assertEqual(
            fingerprint,
            EXPECTED_PRODUCTION_PROMPT_SHA256,
        )


class TestInferenceConfiguration(unittest.TestCase):

    def setUp(self):

        self.settings = Settings()

        self.messages = [
            {
                "role": "user",
                "content": "Hello GAIOS",
            }
        ]

        self.response = {
            "message": {
                "role": "assistant",
                "content": "Hello.",
            },
            "total_duration": 2000000000,
            "load_duration": 10000000,
            "prompt_eval_duration": 500000000,
            "eval_duration": 1000000000,
            "prompt_eval_count": 100,
            "eval_count": 50,
        }

        self.urlopen_patcher = patch(
            "core.llm.urlopen",
            side_effect=self.mock_response,
        )

        self.urlopen = (
            self.urlopen_patcher.start()
        )

        self.addCleanup(
            self.urlopen_patcher.stop
        )

        self.settings_patcher = patch(
            "core.llm.load_settings",
            return_value=self.settings,
        )

        self.load_settings = (
            self.settings_patcher.start()
        )

        self.addCleanup(
            self.settings_patcher.stop
        )

    def mock_response(self, *args, **kwargs):

        return io.BytesIO(
            json.dumps(
                self.response
            ).encode("utf-8")
        )

    def get_payload(self):

        request = (
            self.urlopen.call_args.args[0]
        )

        return json.loads(
            request.data.decode("utf-8")
        )

    def test_default_settings_loaded(self):

        chat_with_metrics(self.messages)

        self.load_settings.assert_called_once_with()

    def test_explicit_settings_bypass_loader(self):

        chat_with_metrics(
            self.messages,
            settings=self.settings,
        )

        self.load_settings.assert_not_called()

    def test_default_prompt_in_payload(self):

        chat_with_metrics(self.messages)

        payload = self.get_payload()

        self.assertEqual(
            payload["messages"][0],
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
        )

    def test_custom_prompt_in_payload(self):

        chat_with_metrics(
            self.messages,
            system_prompt="Experimental instructions",
        )

        payload = self.get_payload()

        self.assertEqual(
            payload["messages"][0]["content"],
            "Experimental instructions",
        )

    def test_explicit_model(self):

        settings = replace(
            self.settings,
            model="experimental-model",
        )

        chat_with_metrics(
            self.messages,
            settings=settings,
        )

        self.assertEqual(
            self.get_payload()["model"],
            "experimental-model",
        )

    def test_explicit_thinking_mode(self):

        settings = replace(
            self.settings,
            thinking=True,
        )

        chat_with_metrics(
            self.messages,
            settings=settings,
        )

        self.assertIs(
            self.get_payload()["think"],
            True,
        )

    def test_explicit_timeout(self):

        settings = replace(
            self.settings,
            timeout=42,
        )

        chat_with_metrics(
            self.messages,
            settings=settings,
        )

        self.assertEqual(
            self.urlopen.call_args.kwargs["timeout"],
            42,
        )

    def test_explicit_endpoint(self):

        settings = replace(
            self.settings,
            ollama_url=(
                "http://127.0.0.1:12345/api/chat"
            ),
        )

        chat_with_metrics(
            self.messages,
            settings=settings,
        )

        request = (
            self.urlopen.call_args.args[0]
        )

        self.assertEqual(
            request.full_url,
            settings.ollama_url,
        )

    def test_non_streaming_preserved(self):

        chat_with_metrics(self.messages)

        self.assertIs(
            self.get_payload()["stream"],
            False,
        )

    def test_messages_not_modified(self):

        original = deepcopy(
            self.messages
        )

        chat_with_metrics(
            self.messages,
            system_prompt="Experimental prompt",
        )

        self.assertEqual(
            self.messages,
            original,
        )

    def test_message_order_preserved(self):

        messages = [
            {
                "role": "user",
                "content": "First",
            },
            {
                "role": "assistant",
                "content": "Second",
            },
            {
                "role": "user",
                "content": "Third",
            },
        ]

        chat_with_metrics(messages)

        self.assertEqual(
            self.get_payload()["messages"][1:],
            messages,
        )

    def test_invalid_settings_rejected(self):

        with self.assertRaises(TypeError):

            chat_with_metrics(
                self.messages,
                settings={},
            )

        self.urlopen.assert_not_called()

    def test_invalid_prompt_rejected_before_request(self):

        with self.assertRaises(ValueError):

            chat_with_metrics(
                self.messages,
                system_prompt=" ",
            )

        self.urlopen.assert_not_called()

    def test_metrics_preserved(self):

        result = chat_with_metrics(
            self.messages,
            settings=self.settings,
            system_prompt="Experimental prompt",
        )

        self.assertIsInstance(
            result,
            InferenceResult,
        )

        self.assertEqual(
            result.content,
            "Hello.",
        )

        self.assertEqual(
            result.metrics.prompt_tokens,
            100,
        )

        self.assertEqual(
            result.metrics.generated_tokens,
            50,
        )

        self.assertAlmostEqual(
            result.metrics.generation_tokens_per_second,
            50.0,
        )

    def test_custom_prompt_does_not_change_default(self):

        chat_with_metrics(
            self.messages,
            system_prompt="Experimental prompt",
        )

        chat_with_metrics(
            self.messages
        )

        self.assertEqual(
            self.get_payload()["messages"][0]["content"],
            SYSTEM_PROMPT,
        )

    def test_legacy_chat_returns_string(self):

        result = chat(
            self.messages
        )

        self.assertEqual(
            result,
            "Hello.",
        )

        self.assertIsInstance(
            result,
            str,
        )

    def test_factory_returns_callable(self):

        inference = create_inference(
            self.settings
        )

        self.assertTrue(
            callable(inference)
        )

        self.urlopen.assert_not_called()

    def test_factory_binds_settings(self):

        settings = replace(
            self.settings,
            model="bound-model",
            timeout=37,
        )

        inference = create_inference(
            settings
        )

        inference(self.messages)

        self.assertEqual(
            self.get_payload()["model"],
            "bound-model",
        )

        self.assertEqual(
            self.urlopen.call_args.kwargs["timeout"],
            37,
        )

        self.load_settings.assert_not_called()

    def test_factory_binds_prompt(self):

        inference = create_inference(
            self.settings,
            system_prompt="Bound prompt",
        )

        inference(self.messages)

        self.assertEqual(
            self.get_payload()["messages"][0]["content"],
            "Bound prompt",
        )

    def test_factory_uses_production_prompt_by_default(self):

        inference = create_inference(
            self.settings
        )

        inference(self.messages)

        self.assertEqual(
            self.get_payload()["messages"][0]["content"],
            SYSTEM_PROMPT,
        )

    def test_factory_rejects_invalid_settings(self):

        with self.assertRaises(TypeError):

            create_inference({})

        self.urlopen.assert_not_called()

    def test_factory_rejects_invalid_prompt(self):

        with self.assertRaises(ValueError):

            create_inference(
                self.settings,
                system_prompt="",
            )

        self.urlopen.assert_not_called()

    def test_factory_instances_are_isolated(self):

        first = create_inference(
            replace(
                self.settings,
                model="model-a",
            ),
            system_prompt="Prompt A",
        )

        second = create_inference(
            replace(
                self.settings,
                model="model-b",
            ),
            system_prompt="Prompt B",
        )

        first(self.messages)

        first_payload = self.get_payload()

        second(self.messages)

        second_payload = self.get_payload()

        first(self.messages)

        repeated_payload = self.get_payload()

        self.assertEqual(
            first_payload["model"],
            "model-a",
        )

        self.assertEqual(
            second_payload["model"],
            "model-b",
        )

        self.assertEqual(
            first_payload["messages"][0]["content"],
            "Prompt A",
        )

        self.assertEqual(
            second_payload["messages"][0]["content"],
            "Prompt B",
        )

        self.assertEqual(
            first_payload,
            repeated_payload,
        )


if __name__ == "__main__":
    unittest.main()
