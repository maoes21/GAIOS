
import os

from dataclasses import dataclass
from pathlib import Path


RETRIEVAL_MODES = frozenset({
    "lexical",
    "hybrid",
})


def parse_boolean(
    value: str,
    variable_name: str,
) -> bool:

    normalized = value.strip().lower()

    if normalized in ("true", "1", "yes"):
        return True

    if normalized in ("false", "0", "no"):
        return False

    raise ValueError(
        f"{variable_name} must be a valid Boolean"
    )


@dataclass(frozen=True)
class Settings:

    ollama_url: str = (
        "http://127.0.0.1:11434/api/chat"
    )

    model: str = "qwen3.5:4b"

    thinking: bool = False

    timeout: int = 180

    database_path: Path = Path(
        r"E:\GAIOS-Data\Memory\conversations.db"
    )

    memory_database_path: Path = Path(
        r"E:\GAIOS-Data\Memory\memories.db"
    )

    embedding_url: str = (
        "http://127.0.0.1:11434/api/embed"
    )

    embedding_model: str = "nomic-embed-text"

    embedding_timeout: int = 60

    vector_database_path: Path = Path(
        r"E:\GAIOS-Data\Memory\memory_vectors.db"
    )

    retrieval_mode: str = "lexical"

    allow_external_embeddings: bool = False

    def __post_init__(self):

        if self.timeout <= 0:
            raise ValueError(
                "GAIOS_TIMEOUT must be positive"
            )

        if self.embedding_timeout <= 0:
            raise ValueError(
                "GAIOS_EMBEDDING_TIMEOUT must be positive"
            )

        if self.retrieval_mode not in RETRIEVAL_MODES:
            raise ValueError(
                "GAIOS_RETRIEVAL_MODE must be "
                "lexical or hybrid"
            )

        if type(self.allow_external_embeddings) is not bool:
            raise ValueError(
                "External embedding authorization "
                "must be a Boolean"
            )


def load_settings() -> Settings:

    thinking = os.getenv(
        "GAIOS_THINKING", "false"
    ).strip().lower() in (
        "true", "1", "yes"
    )

    timeout = int(
        os.getenv("GAIOS_TIMEOUT", "180")
    )

    embedding_timeout = int(
        os.getenv("GAIOS_EMBEDDING_TIMEOUT", "60")
    )

    return Settings(

        ollama_url=os.getenv(
            "GAIOS_OLLAMA_URL",
            "http://127.0.0.1:11434/api/chat",
        ),

        model=os.getenv(
            "GAIOS_MODEL",
            "qwen3.5:4b",
        ),

        thinking=thinking,

        timeout=timeout,

        database_path=Path(
            os.getenv(
                "GAIOS_DATABASE_PATH",
                r"E:\GAIOS-Data\Memory\conversations.db",
            )
        ),

        memory_database_path=Path(
            os.getenv(
                "GAIOS_MEMORY_DATABASE_PATH",
                r"E:\GAIOS-Data\Memory\memories.db",
            )
        ),

        embedding_url=os.getenv(
            "GAIOS_EMBEDDING_URL",
            "http://127.0.0.1:11434/api/embed",
        ),

        embedding_model=os.getenv(
            "GAIOS_EMBEDDING_MODEL",
            "nomic-embed-text",
        ),

        embedding_timeout=embedding_timeout,

        vector_database_path=Path(
            os.getenv(
                "GAIOS_VECTOR_DATABASE_PATH",
                r"E:\GAIOS-Data\Memory\memory_vectors.db",
            )
        ),

        retrieval_mode=os.getenv(
            "GAIOS_RETRIEVAL_MODE",
            "lexical",
        ).strip().lower(),

        allow_external_embeddings=parse_boolean(
            os.getenv(
                "GAIOS_ALLOW_EXTERNAL_EMBEDDINGS",
                "false",
            ),
            "GAIOS_ALLOW_EXTERNAL_EMBEDDINGS",
        ),
    )
