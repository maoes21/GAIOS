
import json
import re

from urllib.error import URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import urlopen

from config.settings import Settings
from core.embeddings import EmbeddingError


def get_embedding_model_identity(
    settings: Settings,
) -> str:

    endpoint = urlsplit(settings.embedding_url)

    if endpoint.path != "/api/embed":
        raise EmbeddingError(
            "Model identity requires an Ollama "
            "/api/embed endpoint"
        )

    tags_url = urlunsplit((
        endpoint.scheme,
        endpoint.netloc,
        "/api/tags",
        "",
        "",
    ))

    try:
        with urlopen(
            tags_url,
            timeout=settings.embedding_timeout,
        ) as response:
            result = json.load(response)

    except (URLError, OSError, ValueError) as exc:
        raise EmbeddingError(
            "Cannot retrieve embedding model identity"
        ) from exc

    if not isinstance(result, dict):
        raise EmbeddingError(
            "Invalid Ollama model list"
        )

    models = result.get("models")

    if not isinstance(models, list):
        raise EmbeddingError(
            "Invalid Ollama model list"
        )

    name = settings.embedding_model

    if ":" not in name.rsplit("/", 1)[-1]:
        name += ":latest"

    for model in models:
        if not isinstance(model, dict):
            continue

        if model.get("name") != name:
            continue

        digest = model.get("digest")

        if not isinstance(digest, str):
            break

        if not re.fullmatch(
            r"[0-9a-fA-F]{64}", digest
        ):
            break

        return f"{name}@{digest.lower()}"

    raise EmbeddingError(
        f"Cannot verify embedding model: {name}"
    )
