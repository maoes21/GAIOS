
import re

from dataclasses import dataclass, replace

from benchmarks.experimental_retrieval import (
    BASELINE_CONFIGURATION,
    ExperimentalRetrievalConfiguration,
)

from core.memory_representation import (
    MemoryRepresentation,
    PRODUCTION_REPRESENTATION,
)


RETRIEVAL_CANDIDATE_VERSION = "1.0.0"


def memory_fields(memory: dict) -> tuple[str, str, str]:

    if not isinstance(memory, dict):
        raise TypeError("Memory must be a dictionary")

    values = []

    for field in ("key", "category", "content"):

        value = memory[field]

        if not isinstance(value, str):
            raise TypeError(
                f"Memory field {field} must be a string"
            )

        if not value.strip():
            raise ValueError(
                f"Memory field {field} must not be empty"
            )

        values.append(value)

    return values[0], values[1], values[2]


def normalize_key_component(component: str) -> str:

    component = re.sub(
        r"[_-]+",
        " ",
        component,
    )

    return " ".join(component.split())


def split_memory_key(
    key: str,
) -> tuple[tuple[str, ...], str]:

    if not isinstance(key, str):
        raise TypeError("Memory key must be a string")

    if not key.strip():
        raise ValueError("Memory key must not be empty")

    components = tuple(
        normalized
        for component in key.split(".")
        if (
            normalized := normalize_key_component(
                component
            )
        )
    )

    if not components:
        return (), key

    return components[:-1], components[-1]


def render_natural_language(memory: dict) -> str:

    key, category, content = memory_fields(memory)

    return "\n".join(
        (
            f"Category: {category}",
            f"Subject: {key}",
            f"Information: {content}",
        )
    )


def render_hierarchical(memory: dict) -> str:

    key, category, content = memory_fields(memory)

    domains, subject = split_memory_key(key)

    lines = [
        f"Category: {category}",
    ]

    if domains:
        lines.append(
            f"Domain: {' / '.join(domains)}"
        )

    lines.extend(
        (
            f"Subject: {subject}",
            f"Information: {content}",
        )
    )

    return "\n".join(lines)


def render_content_first(memory: dict) -> str:

    key, category, content = memory_fields(memory)

    domains, subject = split_memory_key(key)

    lines = [
        content,
        "",
        f"Subject: {subject}",
    ]

    if domains:
        lines.append(
            f"Domain: {' / '.join(domains)}"
        )

    lines.append(
        f"Category: {category}"
    )

    return "\n".join(lines)


NATURAL_LANGUAGE_REPRESENTATION = MemoryRepresentation(
    version="memory-natural-language-v1",
    renderer=render_natural_language,
)


HIERARCHICAL_REPRESENTATION = MemoryRepresentation(
    version="memory-hierarchical-v1",
    renderer=render_hierarchical,
)


CONTENT_FIRST_REPRESENTATION = MemoryRepresentation(
    version="memory-content-first-v1",
    renderer=render_content_first,
)


@dataclass(frozen=True)
class RetrievalCandidate:

    identifier: str
    description: str
    hypothesis: str
    representation: MemoryRepresentation

    def __post_init__(self):

        if not isinstance(self.identifier, str):
            raise TypeError(
                "Candidate identifier must be a string"
            )

        if not re.fullmatch(
            r"R[0-9]+",
            self.identifier,
        ):
            raise ValueError(
                "Invalid retrieval candidate identifier"
            )

        for value in (
            self.description,
            self.hypothesis,
        ):

            if (
                not isinstance(value, str)
                or not value.strip()
            ):
                raise ValueError(
                    "Candidate metadata must not be empty"
                )

        if not isinstance(
            self.representation,
            MemoryRepresentation,
        ):
            raise TypeError(
                "Invalid candidate representation"
            )

    def create_configuration(
        self,
    ) -> ExperimentalRetrievalConfiguration:

        return replace(
            BASELINE_CONFIGURATION,
            identifier=self.identifier,
            representation=self.representation,
        )

    def to_dict(self) -> dict:

        return {
            "identifier": self.identifier,
            "candidate_version": (
                RETRIEVAL_CANDIDATE_VERSION
            ),
            "description": self.description,
            "hypothesis": self.hypothesis,
            "representation_version": (
                self.representation.version
            ),
            "configuration": (
                self.create_configuration().to_dict()
            ),
        }


CANDIDATES = (
    RetrievalCandidate(
        identifier="R0",
        description="Production JSON representation",
        hypothesis=(
            "Unchanged production representation "
            "provides the experimental control."
        ),
        representation=PRODUCTION_REPRESENTATION,
    ),
    RetrievalCandidate(
        identifier="R1",
        description="Natural-language fields",
        hypothesis=(
            "Explicit field labels may improve "
            "semantic interpretation."
        ),
        representation=NATURAL_LANGUAGE_REPRESENTATION,
    ),
    RetrievalCandidate(
        identifier="R2",
        description="Hierarchical key expansion",
        hypothesis=(
            "Separating hierarchical key components "
            "may improve subject recognition."
        ),
        representation=HIERARCHICAL_REPRESENTATION,
    ),
    RetrievalCandidate(
        identifier="R3",
        description="Content-first representation",
        hypothesis=(
            "Prioritizing authoritative content may "
            "reduce metadata interference."
        ),
        representation=CONTENT_FIRST_REPRESENTATION,
    ),
)


def get_candidate(identifier: str) -> RetrievalCandidate:

    if not isinstance(identifier, str):
        raise TypeError(
            "Candidate identifier must be a string"
        )

    for candidate in CANDIDATES:

        if candidate.identifier == identifier:
            return candidate

    raise ValueError(
        f"Unknown retrieval candidate: {identifier}"
    )


def create_candidate_configuration(
    identifier: str,
) -> ExperimentalRetrievalConfiguration:

    return get_candidate(
        identifier
    ).create_configuration()
