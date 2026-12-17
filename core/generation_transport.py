"""Restricted HTTP transport for local generation inference."""

from urllib.error import HTTPError

from urllib.request import (
    HTTPRedirectHandler,
    ProxyHandler,
    Request,
    build_opener,
)


LOCAL_GENERATION_URL = (
    "http://127.0.0.1:11434/api/chat"
)


class GenerationEndpointError(ValueError):
    """Raised when a generation endpoint is unauthorized."""


def validate_generation_endpoint(url: str) -> str:
    """Require the currently authorized local generation endpoint."""

    if not isinstance(url, str):
        raise GenerationEndpointError(
            "Generation endpoint must be a URL"
        )

    if url != LOCAL_GENERATION_URL:
        raise GenerationEndpointError(
            "Generation requires the authorized "
            "local Ollama endpoint"
        )

    return url


class RejectGenerationRedirects(HTTPRedirectHandler):
    """Prevent inference requests from following redirects."""

    def redirect_request(
        self,
        req,
        fp,
        code,
        msg,
        headers,
        newurl,
    ):

        raise HTTPError(
            req.full_url,
            code,
            "Generation redirects are prohibited",
            headers,
            fp,
        )


def create_generation_opener():
    """Create an opener without automatic proxies or redirects."""

    return build_opener(
        ProxyHandler({}),
        RejectGenerationRedirects(),
    )


def urlopen(
    request: Request,
    *,
    timeout: int,
):
    """Execute an authorized local generation request."""

    if not isinstance(request, Request):
        raise TypeError(
            "Expected an HTTP request"
        )

    validated_url = validate_generation_endpoint(
        request.full_url
    )

    if request.get_method() != "POST":
        raise ValueError(
            "Generation requests must use POST"
        )

    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not 0 < timeout < float("inf")
    ):
        raise ValueError(
            "Generation timeout must be positive and finite"
        )

    safe_request = Request(
        validated_url,
        data=request.data,
        headers=dict(request.header_items()),
        method="POST",
    )

    opener = create_generation_opener()

    return opener.open(
        safe_request,
        timeout=timeout,
    )