
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "qwen3.5:4b"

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
    payload = {
        "model": DEFAULT_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            *messages,
        ],
        "stream": False,
        "think": False,
    }

    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=180) as response:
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
