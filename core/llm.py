
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from config.settings import load_settings


SYSTEM_PROMPT = """
You are the local AI assistant operating within GAIOS
(Global Artificial Intelligence Operating System).

GAIOS is a modular, local-first AI operating ecosystem
currently under development.

Your responsibilities:
- Assist with programming, planning, and technical research.
- Explain your reasoning and limitations clearly.
- Be accurate and acknowledge uncertainty.
- Never claim to have accessed files, tools, or the internet
  unless those capabilities were actually provided.

You currently have no tools, internet access, persistent memory,
or permission to execute system commands.

You are one replaceable component of GAIOS, not the entire system.
"""


def chat(messages: list[dict[str, str]]) -> str:
    settings = load_settings()

    payload = {
        "model": settings.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            *messages,
        ],
        "stream": False,
        "think": settings.thinking,
    }

    request = Request(
        settings.ollama_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(
            request, timeout=settings.timeout
        ) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(
            f"Ollama returned HTTP {exc.code}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(
            "Cannot connect to Ollama. Is it running?"
        ) from exc

    return result["message"]["content"]
