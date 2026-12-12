
import io
import json
import unittest

from unittest.mock import patch
from urllib.error import HTTPError, URLError

from config.settings import Settings, load_settings
from core.embeddings import (
    EmbeddingClient,
    EmbeddingError,
)


class TestEmbeddingClient(unittest.TestCase):

    def setUp(self):
        self.client = EmbeddingClient(
            Settings()
        )

    @staticmethod
    def make_response(result):
        return io.BytesIO(
            json.dumps(result).encode("utf-8")
        )

    @patch("core.embeddings.urlopen")
    def test_single_embedding(self, mock_urlopen):
        mock_urlopen.return_value = self.make_response({
            "embeddings": [[0.1, 0.2, 0.3]],
        })

        result = self.client.embed(["GPU"])

        self.assertEqual(
            result,
            [[0.1, 0.2, 0.3]],
        )

    @patch("core.embeddings.urlopen")
    def test_batch_embedding(self, mock_urlopen):
        mock_urlopen.return_value = self.make_response({
            "embeddings": [
                [0.1, 0.2],
                [0.3, 0.4],
            ],
        })

        result = self.client.embed([
            "GPU",
            "CPU",
        ])

        self.assertEqual(len(result), 2)
        self.assertEqual(len(result[0]), 2)

    @patch("core.embeddings.urlopen")
    def test_request_configuration(self, mock_urlopen):
        mock_urlopen.return_value = self.make_response({
            "embeddings": [[0.1, 0.2]],
        })

        self.client.embed(["GPU"])

        request = mock_urlopen.call_args.args[0]
        payload = json.loads(request.data)

        self.assertEqual(
            request.full_url,
            self.client.settings.embedding_url,
        )

        self.assertEqual(
            payload["model"],
            "nomic-embed-text",
        )

        self.assertEqual(
            payload["input"],
            ["GPU"],
        )

        self.assertFalse(payload["truncate"])

        self.assertEqual(
            mock_urlopen.call_args.kwargs["timeout"],
            60,
        )

    @patch("core.embeddings.urlopen")
    def test_query_prefix(self, mock_urlopen):
        mock_urlopen.return_value = self.make_response({
            "embeddings": [[0.1, 0.2]],
        })

        result = self.client.embed_query(
            "What GPU do I have?"
        )

        request = mock_urlopen.call_args.args[0]
        payload = json.loads(request.data)

        self.assertEqual(
            payload["input"],
            ["search_query: What GPU do I have?"],
        )

        self.assertEqual(result, [0.1, 0.2])

    @patch("core.embeddings.urlopen")
    def test_document_prefix(self, mock_urlopen):
        mock_urlopen.return_value = self.make_response({
            "embeddings": [[0.1, 0.2]],
        })

        self.client.embed_documents([
            "NVIDIA RTX 2070",
        ])

        request = mock_urlopen.call_args.args[0]
        payload = json.loads(request.data)

        self.assertEqual(
            payload["input"],
            ["search_document: NVIDIA RTX 2070"],
        )

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            self.client.embed([])

    def test_blank_input(self):
        with self.assertRaises(ValueError):
            self.client.embed(["   "])

    def test_blank_query(self):
        with self.assertRaises(ValueError):
            self.client.embed_query("   ")

    def test_blank_document(self):
        with self.assertRaises(ValueError):
            self.client.embed_documents(["   "])

    @patch("core.embeddings.urlopen")
    def test_missing_vectors(self, mock_urlopen):
        mock_urlopen.return_value = self.make_response({})

        with self.assertRaises(EmbeddingError):
            self.client.embed(["GPU"])

    @patch("core.embeddings.urlopen")
    def test_incorrect_vector_count(self, mock_urlopen):
        mock_urlopen.return_value = self.make_response({
            "embeddings": [[0.1, 0.2]],
        })

        with self.assertRaises(EmbeddingError):
            self.client.embed(["GPU", "CPU"])

    @patch("core.embeddings.urlopen")
    def test_inconsistent_dimensions(self, mock_urlopen):
        mock_urlopen.return_value = self.make_response({
            "embeddings": [
                [0.1, 0.2],
                [0.3],
            ],
        })

        with self.assertRaises(EmbeddingError):
            self.client.embed(["GPU", "CPU"])

    @patch("core.embeddings.urlopen")
    def test_nonnumeric_values(self, mock_urlopen):
        mock_urlopen.return_value = self.make_response({
            "embeddings": [["invalid", 0.2]],
        })

        with self.assertRaises(EmbeddingError):
            self.client.embed(["GPU"])

    @patch("core.embeddings.urlopen")
    def test_nonfinite_values(self, mock_urlopen):
        mock_urlopen.return_value = self.make_response({
            "embeddings": [[float("nan"), 0.2]],
        })

        with self.assertRaises(EmbeddingError):
            self.client.embed(["GPU"])

    @patch("core.embeddings.urlopen")
    def test_zero_vector(self, mock_urlopen):
        mock_urlopen.return_value = self.make_response({
            "embeddings": [[0.0, 0.0]],
        })

        with self.assertRaises(EmbeddingError):
            self.client.embed(["GPU"])

    @patch("core.embeddings.urlopen")
    def test_connection_error(self, mock_urlopen):
        mock_urlopen.side_effect = URLError(
            "Connection refused"
        )

        with self.assertRaises(EmbeddingError):
            self.client.embed(["GPU"])

    @patch("core.embeddings.urlopen")
    def test_http_error(self, mock_urlopen):
        mock_urlopen.side_effect = HTTPError(
            url=self.client.settings.embedding_url,
            code=404,
            msg="Model not found",
            hdrs=None,
            fp=None,
        )

        with self.assertRaises(EmbeddingError):
            self.client.embed(["GPU"])

    @patch("core.embeddings.urlopen")
    def test_timeout(self, mock_urlopen):
        mock_urlopen.side_effect = TimeoutError()

        with self.assertRaises(EmbeddingError):
            self.client.embed(["GPU"])

    @patch("core.embeddings.urlopen")
    def test_invalid_json(self, mock_urlopen):
        mock_urlopen.return_value = io.BytesIO(
            b"invalid json"
        )

        with self.assertRaises(EmbeddingError):
            self.client.embed(["GPU"])


class TestEmbeddingSettings(unittest.TestCase):

    @patch.dict("os.environ", {
        "GAIOS_EMBEDDING_URL": "http://localhost:9000/embed",
        "GAIOS_EMBEDDING_MODEL": "custom-embedding",
        "GAIOS_EMBEDDING_TIMEOUT": "90",
    })
    def test_embedding_settings_override(self):
        settings = load_settings()

        self.assertEqual(
            settings.embedding_url,
            "http://localhost:9000/embed",
        )

        self.assertEqual(
            settings.embedding_model,
            "custom-embedding",
        )

        self.assertEqual(
            settings.embedding_timeout,
            90,
        )

    @patch.dict("os.environ", {
        "GAIOS_EMBEDDING_TIMEOUT": "0",
    })
    def test_invalid_embedding_timeout(self):
        with self.assertRaises(ValueError):
            load_settings()


if __name__ == "__main__":
    unittest.main()
