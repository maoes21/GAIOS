
import hashlib
import json
import re

from collections.abc import Callable
from dataclasses import dataclass


PRODUCTION_REPRESENTATION_VERSION = (
    "memory-document-v1"
)


def render_production_document(
    memory: dict,
) -> str:

    return json.dumps(
        {
            "key": memory["key"],
            "category": memory["category"],
            "content": memory["content"],
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


@dataclass(frozen=True)
class MemoryRepresentation:

    version: str
    renderer: Callable[[dict], str]

    def __post_init__(self):

        if not isinstance(self.version, str):

            raise TypeError(
                "Representation version must be a string"
            )

        if not re.fullmatch(
            r"[a-z0-9][a-z0-9._-]{0,127}",
            self.version,
        ):

            raise ValueError(
                "Invalid representation version"
            )

        if not callable(self.renderer):

            raise TypeError(
                "Representation renderer must be callable"
            )

        if (
            self.version
            == PRODUCTION_REPRESENTATION_VERSION
            and self.renderer
            is not render_production_document
        ):

            raise ValueError(
                "Production representation version "
                "is reserved"
            )

    def render(self, memory: dict) -> str:

        document = self.renderer(memory)

        if not isinstance(document, str):

            raise TypeError(
                "Rendered document must be a string"
            )

        if not document.strip():

            raise ValueError(
                "Rendered document must not be empty"
            )

        return document

    def fingerprint(self, memory: dict) -> str:

        prepared = (
            self.version
            + "\n"
            + self.render(memory)
        )

        return hashlib.sha256(
            prepared.encode("utf-8")
        ).hexdigest()


PRODUCTION_REPRESENTATION = MemoryRepresentation(
    version=PRODUCTION_REPRESENTATION_VERSION,
    renderer=render_production_document,
)
