
import ipaddress

from urllib.error import HTTPError

from urllib.parse import (
    urlsplit,
    urlunsplit,
)

from urllib.request import (
    HTTPRedirectHandler,
    ProxyHandler,
    Request,
    build_opener,
)


class EmbeddingEndpointError(ValueError):
    pass


def validate_embedding_endpoint(
    url: str,
    allow_external: bool = False,
) -> str:

    if type(allow_external) is not bool:
        raise EmbeddingEndpointError(
            "Invalid external embedding authorization"
        )

    if not isinstance(url, str) or not url:
        raise EmbeddingEndpointError(
            "Embedding endpoint must be a URL"
        )

    if any(
        character.isspace()
        or ord(character) < 32
        or ord(character) == 127
        for character in url
    ):
        raise EmbeddingEndpointError(
            "Embedding endpoint contains "
            "invalid characters"
        )

    if "\\" in url:
        raise EmbeddingEndpointError(
            "Embedding endpoint contains "
            "invalid path separators"
        )

    try:

        endpoint = urlsplit(url)

        hostname = endpoint.hostname

        port = endpoint.port

    except ValueError as exc:

        raise EmbeddingEndpointError(
            "Invalid embedding endpoint"
        ) from exc

    if endpoint.scheme not in ("http", "https"):
        raise EmbeddingEndpointError(
            "Embedding endpoint must use HTTP or HTTPS"
        )

    if not hostname:
        raise EmbeddingEndpointError(
            "Embedding endpoint requires a hostname"
        )

    if (
        endpoint.username is not None
        or endpoint.password is not None
    ):
        raise EmbeddingEndpointError(
            "Embedding endpoint cannot contain credentials"
        )

    if (
        endpoint.query
        or endpoint.fragment
        or "?" in url
        or "#" in url
    ):
        raise EmbeddingEndpointError(
            "Embedding endpoint cannot contain "
            "query parameters or fragments"
        )

    if port is not None and port <= 0:
        raise EmbeddingEndpointError(
            "Invalid embedding endpoint port"
        )

    if not endpoint.path.startswith("/"):
        raise EmbeddingEndpointError(
            "Embedding endpoint requires an API path"
        )

    if "%" in hostname:
        raise EmbeddingEndpointError(
            "Encoded or scoped hostnames are not supported"
        )

    if hostname == "localhost":

        hostname = "127.0.0.1"

    try:

        address = ipaddress.ip_address(
            hostname
        )

        is_local = address.is_loopback

        hostname = str(address)

    except ValueError:

        is_local = False

    if not is_local:

        if not allow_external:
            raise EmbeddingEndpointError(
                "External embedding endpoints "
                "require explicit authorization"
            )

        if endpoint.scheme != "https":
            raise EmbeddingEndpointError(
                "External embedding endpoints "
                "must use HTTPS"
            )

    if ":" in hostname:

        authority = f"[{hostname}]"

    else:

        authority = hostname

    if port is not None:

        authority += f":{port}"

    return urlunsplit((
        endpoint.scheme,
        authority,
        endpoint.path,
        "",
        "",
    ))


class RejectRedirects(HTTPRedirectHandler):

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
            "Embedding redirects are prohibited",
            headers,
            fp,
        )


def create_embedding_opener():

    return build_opener(
        ProxyHandler({}),
        RejectRedirects(),
    )


def urlopen(
    request: Request | str,
    *,
    timeout: int,
    allow_external: bool = False,
):

    if isinstance(request, Request):

        original_url = request.full_url

    elif isinstance(request, str):

        original_url = request

    else:

        raise TypeError(
            "Expected an HTTP request or URL"
        )

    validated_url = validate_embedding_endpoint(
        original_url,
        allow_external=allow_external,
    )

    if isinstance(request, Request):

        safe_request = Request(
            validated_url,
            data=request.data,
            headers=dict(
                request.header_items()
            ),
            method=request.get_method(),
        )

    else:

        safe_request = Request(
            validated_url,
            method="GET",
        )

    opener = create_embedding_opener()

    return opener.open(
        safe_request,
        timeout=timeout,
    )
