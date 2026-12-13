
import json
import math

from urllib.error import HTTPError, URLError
from urllib.request import Request

from config.settings import Settings, load_settings

from core.embedding_transport import (
    EmbeddingEndpointError,
    validate_embedding_endpoint,
    urlopen,
)


class EmbeddingError(RuntimeError):
    pass


class EmbeddingClient:

    def __init__(
        self,
        settings: Settings | None = None,
    ):
        self.settings = settings or load_settings()

    def embed(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        if not isinstance(texts, list) or not texts:
            raise ValueError(
                "At least one embedding input is required"
            )

        if any(
            not isinstance(text, str)
            or not text.strip()
            for text in texts
        ):
            raise ValueError(
                "Embedding inputs must be nonempty strings"
            )

        try:

            endpoint = validate_embedding_endpoint(
                self.settings.embedding_url,
                allow_external=(
                    self.settings.allow_external_embeddings
                ),
            )

        except EmbeddingEndpointError as exc:

            raise EmbeddingError(
                "Embedding endpoint rejected by security policy"
            ) from exc

        payload = {
            "model": self.settings.embedding_model,
            "input": [
                text.strip()
                for text in texts
            ],
            "truncate": False,
        }

        request = Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:

            with urlopen(
                request,
                timeout=self.settings.embedding_timeout,
                allow_external=(
                    self.settings.allow_external_embeddings
                ),
            ) as response:

                result = json.load(response)

        except HTTPError as exc:

            raise EmbeddingError(
                f"Ollama returned HTTP {exc.code}"
            ) from exc

        except URLError as exc:

            raise EmbeddingError(
                "Cannot connect to Ollama embedding API"
            ) from exc

        except TimeoutError as exc:

            raise EmbeddingError(
                "Embedding request timed out"
            ) from exc

        except EmbeddingEndpointError as exc:

            raise EmbeddingError(
                "Embedding endpoint rejected by security policy"
            ) from exc

        except (ValueError, UnicodeError) as exc:

            raise EmbeddingError(
                "Invalid embedding API response"
            ) from exc

        return self._validate_response(
            result,
            expected_count=len(texts),
        )

    @staticmethod
    def _validate_response(
        result: dict,
        expected_count: int,
    ) -> list[list[float]]:

        if not isinstance(result, dict):
            raise EmbeddingError(
                "Expected an embedding response object"
            )

        vectors = result.get("embeddings")

        if not isinstance(vectors, list):
            raise EmbeddingError(
                "Embedding response contains no vectors"
            )

        if len(vectors) != expected_count:
            raise EmbeddingError(
                "Unexpected number of embedding vectors"
            )

        validated = []

        dimensions = None

        for vector in vectors:

            if not isinstance(vector, list) or not vector:
                raise EmbeddingError(
                    "Embedding vector cannot be empty"
                )

            if dimensions is None:

                dimensions = len(vector)

            if len(vector) != dimensions:
                raise EmbeddingError(
                    "Inconsistent embedding dimensions"
                )

            if any(
                type(value) not in (int, float)
                for value in vector
            ):
                raise EmbeddingError(
                    "Embedding values must be numeric"
                )

            try:

                values = [
                    float(value)
                    for value in vector
                ]

            except (ValueError, OverflowError) as exc:

                raise EmbeddingError(
                    "Invalid embedding values"
                ) from exc

            if not all(
                math.isfinite(value)
                for value in values
            ):
                raise EmbeddingError(
                    "Embedding values must be finite"
                )

            if not any(
                value != 0.0 for value in values
            ):
                raise EmbeddingError(
                    "Embedding vector cannot be zero"
                )

            validated.append(values)

        return validated

    def embed_query(
        self,
        text: str,
    ) -> list[float]:

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Embedding query cannot be empty"
            )

        prepared = (
            "search_query: " + text.strip()
        )

        return self.embed([prepared])[0]

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        if not isinstance(texts, list) or not texts:
            raise ValueError(
                "At least one document is required"
            )

        if any(
            not isinstance(text, str)
            or not text.strip()
            for text in texts
        ):
            raise ValueError(
                "Embedding documents must be nonempty strings"
            )

        prepared = [
            "search_document: " + text.strip()
            for text in texts
        ]

        return self.embed(prepared)
