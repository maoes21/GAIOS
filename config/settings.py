
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    ollama_url: str = "http://127.0.0.1:11434/api/chat"
    model: str = "qwen3.5:4b"
    thinking: bool = False
    timeout: int = 180
    database_path: Path = Path(
        r"E:\GAIOS-Data\Memory\conversations.db"
    )
    memory_database_path: Path = Path(
        r"E:\GAIOS-Data\Memory\memories.db"
    )


def load_settings() -> Settings:
    thinking = (
        os.getenv("GAIOS_THINKING", "false")
        .strip()
        .lower()
        in ("true", "1", "yes")
    )

    timeout = int(os.getenv("GAIOS_TIMEOUT", "180"))

    if timeout <= 0:
        raise ValueError("GAIOS_TIMEOUT must be positive")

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
        database_path=Path(os.getenv(
            "GAIOS_DATABASE_PATH",
            r"E:\GAIOS-Data\Memory\conversations.db",
        )),
        memory_database_path=Path(os.getenv(
            "GAIOS_MEMORY_DATABASE_PATH",
            r"E:\GAIOS-Data\Memory\memories.db",
        )),
    )
