
import io
import json
import threading
import unittest

from dataclasses import replace

from http.server import (
    BaseHTTPRequestHandler,
    ThreadingHTTPServer,
)

from unittest.mock import patch

from urllib.error import HTTPError
from urllib.request import Request

from config.settings import (
    Settings,
    load_settings,
    parse_boolean,
)

from core.embedding_transport import (
    EmbeddingEndpointError,
    validate_embedding_endpoint,
    urlopen,
)

from core.embeddings import (
    EmbeddingClient,
    EmbeddingError,
)

from core.model_identity import (
    get_embedding_model_identity,
)


class TestRetrievalSettings(unittest.TestCase):

    def test_default_retrieval_mode(self):

        self.assertEqual(
            Settings().retrieval_mode,
            "lexical",
        )

    def test_external_disabled_by_default(self):

        self.assertFalse(
            Settings().allow_external_embeddings
        )

    @patch.dict("os.environ", {
        "GAIOS_RETRIEVAL_MODE": "hybrid",
    })
    def test_hybrid_mode_override(self):

        self.assertEqual(
            load_settings().retrieval_mode,
            "hybrid",
        )

    @patch.dict("os.environ", {
        "GAIOS_RETRIEVAL_MODE": "invalid",
    })
    def test_invalid_retrieval_mode(self):

        with self.assertRaises(ValueError):

            load_settings()

    @patch.dict("os.environ", {
        "GAIOS_ALLOW_EXTERNAL_EMBEDDINGS": "true",
    })
    def test_external_authorization(self):

        self.assertTrue(
            load_settings().allow_external_embeddings
        )

    @patch.dict("os.environ", {
        "GAIOS_ALLOW_EXTERNAL_EMBEDDINGS": "invalid",
    })
    def test_invalid_authorization(self):

        with self.assertRaises(ValueError):

            load_settings()

    def test_nonboolean_authorization(self):

        with self.assertRaises(ValueError):

            Settings(
                allow_external_embeddings="false"
            )

    def test_boolean_true_values(self):

        for value in ("true", "1", "yes", " TRUE "):

            with self.subTest(value=value):

                self.assertTrue(
                    parse_boolean(value, "TEST")
                )

    def test_boolean_false_values(self):

        for value in ("false", "0", "no", " FALSE "):

            with self.subTest(value=value):

                self.assertFalse(
                    parse_boolean(value, "TEST")
                )

    def test_direct_invalid_timeout(self):

        with self.assertRaises(ValueError):

            Settings(timeout=0)

    def test_direct_invalid_embedding_timeout(self):

        with self.assertRaises(ValueError):

            Settings(embedding_timeout=0)


class TestEndpointValidation(unittest.TestCase):

    def test_ipv4_loopback(self):

        url = (
            "http://127.0.0.1:11434/api/embed"
        )

        self.assertEqual(
            validate_embedding_endpoint(url),
            url,
        )

    def test_ipv6_loopback(self):

        url = (
            "http://[::1]:11434/api/embed"
        )

        self.assertEqual(
            validate_embedding_endpoint(url),
            url,
        )

    def test_localhost_normalization(self):

        self.assertEqual(
            validate_embedding_endpoint(
                "http://localhost:11434/api/embed"
            ),
            "http://127.0.0.1:11434/api/embed",
        )

    def test_external_endpoint_rejected(self):

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            validate_embedding_endpoint(
                "https://example.com/api/embed"
            )

    def test_external_https_authorized(self):

        url = "https://example.com/api/embed"

        self.assertEqual(
            validate_embedding_endpoint(
                url,
                allow_external=True,
            ),
            url,
        )

    def test_external_http_rejected(self):

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            validate_embedding_endpoint(
                "http://example.com/api/embed",
                allow_external=True,
            )

    def test_private_lan_rejected(self):

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            validate_embedding_endpoint(
                "http://192.168.1.10/api/embed"
            )

    def test_wildcard_address_rejected(self):

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            validate_embedding_endpoint(
                "http://0.0.0.0/api/embed"
            )

    def test_deceptive_hostname_rejected(self):

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            validate_embedding_endpoint(
                "http://localhost.example.com/api/embed"
            )

    def test_credentials_rejected(self):

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            validate_embedding_endpoint(
                "http://user:password@127.0.0.1/api/embed"
            )

    def test_fragment_rejected(self):

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            validate_embedding_endpoint(
                "http://127.0.0.1/api/embed#fragment"
            )

    def test_query_parameters_rejected(self):

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            validate_embedding_endpoint(
                "http://127.0.0.1/api/embed?value=1"
            )

    def test_unsupported_scheme_rejected(self):

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            validate_embedding_endpoint(
                "file:///api/embed"
            )

    def test_invalid_port_rejected(self):

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            validate_embedding_endpoint(
                "http://127.0.0.1:99999/api/embed"
            )

    def test_missing_hostname_rejected(self):

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            validate_embedding_endpoint(
                "http:///api/embed"
            )

    def test_control_character_rejected(self):

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            validate_embedding_endpoint(
                "http://127.0.0.1/\napi/embed"
            )

    def test_backslash_rejected(self):

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            validate_embedding_endpoint(
                "http://127.0.0.1\\example.com/api/embed"
            )

    def test_string_authorization_rejected(self):

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            validate_embedding_endpoint(
                "https://example.com/api/embed",
                allow_external="false",
            )


class TestEmbeddingSecurityIntegration(
    unittest.TestCase
):

    @patch("core.embeddings.urlopen")
    def test_embedding_blocked_before_request(
        self,
        mock_urlopen,
    ):

        settings = replace(
            Settings(),
            embedding_url=(
                "https://example.com/api/embed"
            ),
        )

        client = EmbeddingClient(settings)

        with self.assertRaises(EmbeddingError):

            client.embed_documents([
                "Synthetic private memory"
            ])

        mock_urlopen.assert_not_called()

    @patch("core.model_identity.urlopen")
    def test_identity_blocked_before_request(
        self,
        mock_urlopen,
    ):

        settings = replace(
            Settings(),
            embedding_url=(
                "https://example.com/api/embed"
            ),
        )

        with self.assertRaises(EmbeddingError):

            get_embedding_model_identity(
                settings
            )

        mock_urlopen.assert_not_called()

    @patch("core.embeddings.urlopen")
    def test_authorized_external_embedding(
        self,
        mock_urlopen,
    ):

        settings = replace(
            Settings(),
            embedding_url=(
                "https://example.com/api/embed"
            ),
            allow_external_embeddings=True,
        )

        mock_urlopen.return_value = io.BytesIO(
            json.dumps({
                "embeddings": [[0.1, 0.2]],
            }).encode("utf-8")
        )

        result = EmbeddingClient(
            settings
        ).embed(["Synthetic test"])

        self.assertEqual(
            result,
            [[0.1, 0.2]],
        )

        self.assertTrue(
            mock_urlopen.call_args.kwargs[
                "allow_external"
            ]
        )

    @patch("core.model_identity.urlopen")
    def test_identity_uses_normalized_endpoint(
        self,
        mock_urlopen,
    ):

        settings = replace(
            Settings(),
            embedding_url=(
                "http://localhost:11434/api/embed"
            ),
        )

        digest = "a" * 64

        mock_urlopen.return_value = io.BytesIO(
            json.dumps({
                "models": [{
                    "name": "nomic-embed-text:latest",
                    "digest": digest,
                }],
            }).encode("utf-8")
        )

        identity = get_embedding_model_identity(
            settings
        )

        self.assertEqual(
            identity,
            f"nomic-embed-text:latest@{digest}",
        )

        self.assertEqual(
            mock_urlopen.call_args.args[0],
            "http://127.0.0.1:11434/api/tags",
        )

    @patch(
        "core.embedding_transport.create_embedding_opener"
    )
    def test_transport_rejects_before_opening(
        self,
        mock_opener,
    ):

        with self.assertRaises(
            EmbeddingEndpointError
        ):

            urlopen(
                "https://example.com/api/embed",
                timeout=2,
            )

        mock_opener.assert_not_called()


class TestRestrictedHTTPTransport(
    unittest.TestCase
):

    def setUp(self):

        self.requests = []

        recorded_requests = self.requests

        class Handler(BaseHTTPRequestHandler):

            def log_message(self, *args):
                pass

            def do_GET(self):

                recorded_requests.append(
                    self.path
                )

                if self.path == "/redirect":

                    self.send_response(302)

                    self.send_header(
                        "Location",
                        "/destination",
                    )

                    self.end_headers()

                    return

                self.send_response(200)

                self.end_headers()

                self.wfile.write(b"OK")

            def do_POST(self):

                recorded_requests.append(
                    self.path
                )

                length = int(
                    self.headers.get(
                        "Content-Length", "0"
                    )
                )

                self.rfile.read(length)

                self.send_response(307)

                self.send_header(
                    "Location",
                    "/destination",
                )

                self.end_headers()

        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            Handler,
        )

        self.thread = threading.Thread(
            target=self.server.serve_forever,
            daemon=True,
        )

        self.thread.start()

        self.base_url = (
            f"http://127.0.0.1:"
            f"{self.server.server_port}"
        )

        self.addCleanup(
            self.thread.join,
            3,
        )

        self.addCleanup(
            self.server.server_close
        )

        self.addCleanup(
            self.server.shutdown
        )

    def test_direct_loopback_request(self):

        with urlopen(
            self.base_url + "/direct",
            timeout=3,
        ) as response:

            self.assertEqual(
                response.read(),
                b"OK",
            )

        self.assertEqual(
            self.requests,
            ["/direct"],
        )

    def test_get_redirect_blocked(self):

        with self.assertRaises(HTTPError) as error:

            urlopen(
                self.base_url + "/redirect",
                timeout=3,
            )

        error.exception.close()

        self.assertEqual(
            self.requests,
            ["/redirect"],
        )

    def test_post_redirect_blocked(self):

        request = Request(
            self.base_url + "/redirect",
            data=b"Synthetic private memory",
            method="POST",
        )

        with self.assertRaises(HTTPError) as error:

            urlopen(
                request,
                timeout=3,
            )

        error.exception.close()

        self.assertEqual(
            self.requests,
            ["/redirect"],
        )

    @patch.dict("os.environ", {
        "HTTP_PROXY": "http://127.0.0.1:1",
        "http_proxy": "http://127.0.0.1:1",
        "NO_PROXY": "",
        "no_proxy": "",
    })
    def test_environment_proxy_ignored(self):

        with urlopen(
            self.base_url + "/direct",
            timeout=3,
        ) as response:

            self.assertEqual(
                response.read(),
                b"OK",
            )

        self.assertEqual(
            self.requests,
            ["/direct"],
        )


if __name__ == "__main__":
    unittest.main()
