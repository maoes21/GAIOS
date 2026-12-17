"""Security regression tests for generation transport."""

import unittest

from unittest.mock import patch

from urllib.error import HTTPError

from urllib.request import (
    Request,
    ProxyHandler,
)

from core import generation_transport
from core import llm

from core.generation_transport import (
    LOCAL_GENERATION_URL,
    GenerationEndpointError,
    RejectGenerationRedirects,
    validate_generation_endpoint,
    create_generation_opener,
    urlopen,
)


class TestGenerationEndpoint(unittest.TestCase):

    def test_authorized_endpoint(self):

        self.assertEqual(
            validate_generation_endpoint(
                LOCAL_GENERATION_URL
            ),
            LOCAL_GENERATION_URL,
        )

    def test_external_endpoint_rejected(self):

        with self.assertRaises(
            GenerationEndpointError
        ):

            validate_generation_endpoint(
                "https://example.com/api/chat"
            )

    def test_hostname_alias_rejected(self):

        with self.assertRaises(
            GenerationEndpointError
        ):

            validate_generation_endpoint(
                "http://localhost:11434/api/chat"
            )

    def test_alternative_port_rejected(self):

        with self.assertRaises(
            GenerationEndpointError
        ):

            validate_generation_endpoint(
                "http://127.0.0.1:8080/api/chat"
            )

    def test_alternative_path_rejected(self):

        with self.assertRaises(
            GenerationEndpointError
        ):

            validate_generation_endpoint(
                "http://127.0.0.1:11434/api/embed"
            )

    def test_query_rejected(self):

        with self.assertRaises(
            GenerationEndpointError
        ):

            validate_generation_endpoint(
                LOCAL_GENERATION_URL + "?test=1"
            )

    def test_fragment_rejected(self):

        with self.assertRaises(
            GenerationEndpointError
        ):

            validate_generation_endpoint(
                LOCAL_GENERATION_URL + "#test"
            )

    def test_credentials_rejected(self):

        with self.assertRaises(
            GenerationEndpointError
        ):

            validate_generation_endpoint(
                "http://user:password@"
                "127.0.0.1:11434/api/chat"
            )

    def test_invalid_values_rejected(self):

        for value in (
            None,
            123,
            "",
            " " + LOCAL_GENERATION_URL,
            LOCAL_GENERATION_URL + "\n",
            LOCAL_GENERATION_URL + "\\",
        ):

            with self.subTest(value=value):

                with self.assertRaises(
                    GenerationEndpointError
                ):

                    validate_generation_endpoint(
                        value
                    )


class TestGenerationOpener(unittest.TestCase):

    @patch(
        "core.generation_transport.build_opener"
    )
    def test_opener_configuration(
        self,
        mock_build,
    ):

        result = create_generation_opener()

        mock_build.assert_called_once()

        handlers = mock_build.call_args.args

        self.assertEqual(len(handlers), 2)

        self.assertIsInstance(
            handlers[0],
            ProxyHandler,
        )

        self.assertEqual(
            handlers[0].proxies,
            {},
        )

        self.assertIsInstance(
            handlers[1],
            RejectGenerationRedirects,
        )

        self.assertIs(
            result,
            mock_build.return_value,
        )

    def test_redirects_rejected(self):

        handler = RejectGenerationRedirects()

        request = Request(
            LOCAL_GENERATION_URL,
            data=b"{}",
            method="POST",
        )

        for code in (
            301, 302, 303, 307, 308
        ):

            with self.subTest(code=code):

                with self.assertRaises(
                    HTTPError
                ) as caught:

                    handler.redirect_request(
                        request,
                        None,
                        code,
                        "Redirect",
                        {},
                        "https://example.com/",
                    )

                self.assertEqual(
                    caught.exception.code,
                    code,
                )

    def test_local_redirect_also_rejected(self):

        handler = RejectGenerationRedirects()

        request = Request(
            LOCAL_GENERATION_URL
        )

        with self.assertRaises(HTTPError):

            handler.redirect_request(
                request,
                None,
                302,
                "Redirect",
                {},
                LOCAL_GENERATION_URL,
            )


class TestGenerationRequests(unittest.TestCase):

    @patch(
        "core.generation_transport."
        "create_generation_opener"
    )
    def test_authorized_request_preserved(
        self,
        mock_opener,
    ):

        request = Request(
            LOCAL_GENERATION_URL,
            data=b'{"model":"test"}',
            headers={
                "Content-Type": "application/json",
            },
            method="POST",
        )

        result = urlopen(
            request,
            timeout=180,
        )

        opener = mock_opener.return_value

        opener.open.assert_called_once()

        args = opener.open.call_args.args
        kwargs = opener.open.call_args.kwargs

        forwarded = args[0]

        self.assertEqual(
            forwarded.full_url,
            request.full_url,
        )

        self.assertEqual(
            forwarded.data,
            request.data,
        )

        self.assertEqual(
            forwarded.get_method(),
            "POST",
        )

        self.assertEqual(
            dict(forwarded.header_items()),
            dict(request.header_items()),
        )

        self.assertEqual(
            kwargs["timeout"],
            180,
        )

        self.assertIs(
            result,
            opener.open.return_value,
        )

    @patch(
        "core.generation_transport."
        "create_generation_opener"
    )
    def test_external_request_blocked_before_open(
        self,
        mock_opener,
    ):

        request = Request(
            "https://example.com/api/chat",
            data=b"{}",
            method="POST",
        )

        with self.assertRaises(
            GenerationEndpointError
        ):

            urlopen(request, timeout=180)

        mock_opener.assert_not_called()

    @patch(
        "core.generation_transport."
        "create_generation_opener"
    )
    def test_get_request_rejected(
        self,
        mock_opener,
    ):

        request = Request(
            LOCAL_GENERATION_URL,
            method="GET",
        )

        with self.assertRaises(ValueError):

            urlopen(request, timeout=180)

        mock_opener.assert_not_called()

    @patch(
        "core.generation_transport."
        "create_generation_opener"
    )
    def test_invalid_timeout_rejected(
        self,
        mock_opener,
    ):

        request = Request(
            LOCAL_GENERATION_URL,
            data=b"{}",
            method="POST",
        )

        for timeout in (
            0,
            -1,
            None,
            True,
            "180",
            float("nan"),
            float("inf"),
        ):

            with self.subTest(timeout=timeout):

                with self.assertRaises(
                    ValueError
                ):

                    urlopen(
                        request,
                        timeout=timeout,
                    )

        mock_opener.assert_not_called()

    def test_invalid_request_type(self):

        with self.assertRaises(TypeError):

            urlopen(
                LOCAL_GENERATION_URL,
                timeout=180,
            )


class TestInferenceTransportIntegration(
    unittest.TestCase
):

    def test_llm_uses_restricted_transport(self):

        self.assertIs(
            llm.urlopen,
            generation_transport.urlopen,
        )


if __name__ == "__main__":
    unittest.main()