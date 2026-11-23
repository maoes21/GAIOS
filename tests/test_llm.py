import json
import unittest
from io import BytesIO
from unittest.mock import patch

from core.llm import chat


class TestLLM(unittest.TestCase):

    @patch("core.llm.urlopen")
    def test_chat_sends_correct_request(self, mock_urlopen):
        fake_response = {
            "message": {
                "role": "assistant",
                "content": "Hello from GAIOS!"
            }
        }

        mock_urlopen.return_value.__enter__.return_value = (
            BytesIO(json.dumps(fake_response).encode("utf-8"))
        )

        result = chat([
            {"role": "user", "content": "Hello"}
        ])

        self.assertEqual(result, "Hello from GAIOS!")

        request = mock_urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))

        self.assertEqual(payload["model"], "qwen3.5:4b")
        self.assertFalse(payload["think"])
        self.assertFalse(payload["stream"])

        self.assertEqual(
            payload["messages"][0]["role"],
            "system"
        )
        self.assertEqual(
            payload["messages"][1]["content"],
            "Hello"
        )


    @patch("core.llm.urlopen")
    @patch.dict("os.environ", {
        "GAIOS_MODEL": "test-model",
        "GAIOS_THINKING": "true",
    })
    def test_chat_uses_configuration(self, mock_urlopen):
        fake_response = {
            "message": {
                "role": "assistant",
                "content": "Configured response"
            }
        }

        mock_urlopen.return_value.__enter__.return_value = (
            BytesIO(json.dumps(fake_response).encode("utf-8"))
        )

        result = chat([
            {"role": "user", "content": "Test"}
        ])

        request = mock_urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))

        self.assertEqual(result, "Configured response")
        self.assertEqual(payload["model"], "test-model")
        self.assertTrue(payload["think"])


if __name__ == "__main__":
    unittest.main()
