"""Thin HTTP client for the local Ollama server.

No framework. One function (`generate`) that POSTs to the non-streaming
generate endpoint and returns the text. The entire integration with the
LLM is this file - everything else in the module is RAG plumbing around
it.
"""
from __future__ import annotations

from dataclasses import dataclass

import requests

DEFAULT_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2:3b"
DEFAULT_TIMEOUT = 120  # seconds; small CPU boxes can take ~30s for a few hundred tokens


class OllamaError(RuntimeError):
    """Raised when the local Ollama server is unreachable or returns an error."""


@dataclass(frozen=True)
class OllamaOptions:
    temperature: float = 0.2  # low -> more deterministic, important for citation obedience
    num_predict: int = 400    # cap on generated tokens; a grounded answer should be short


def generate(
    prompt: str,
    model: str = DEFAULT_MODEL,
    url: str = DEFAULT_URL,
    options: OllamaOptions = OllamaOptions(),
    timeout: int = DEFAULT_TIMEOUT,
) -> str:
    """Call the local Ollama HTTP API and return the generated text.

    Raises `OllamaError` if the server is unreachable or returns a
    non-success status. Non-streaming for simplicity - we want the
    whole answer in one go so the citation parser can run against it.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": options.temperature,
            "num_predict": options.num_predict,
        },
    }
    try:
        response = requests.post(url, json=payload, timeout=timeout)
    except requests.exceptions.ConnectionError as exc:
        raise OllamaError(
            f"Could not reach Ollama at {url}. Is `ollama serve` running?"
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise OllamaError(
            f"Ollama took longer than {timeout}s to respond."
        ) from exc

    if response.status_code != 200:
        raise OllamaError(
            f"Ollama returned HTTP {response.status_code}: "
            f"{response.text[:200]}"
        )

    data = response.json()
    answer = data.get("response")
    if not isinstance(answer, str):
        raise OllamaError(
            f"Ollama response missing a 'response' string: {data!r}"
        )
    return answer.strip()
