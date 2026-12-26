"""Thin HTTP client for the local Ollama server (same pattern as module 04)."""
from __future__ import annotations

from dataclasses import dataclass

import requests

DEFAULT_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_TIMEOUT = 180  # agent turns can be longer; multi-step runs may stack


class OllamaError(RuntimeError):
    pass


@dataclass(frozen=True)
class OllamaOptions:
    temperature: float = 0.0  # zero: deterministic tool choices
    num_predict: int = 400


def generate(
    prompt: str,
    model: str = DEFAULT_MODEL,
    url: str = DEFAULT_URL,
    options: OllamaOptions = OllamaOptions(),
    timeout: int = DEFAULT_TIMEOUT,
) -> str:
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
        raise OllamaError(f"Ollama response missing 'response' string: {data!r}")
    return answer.strip()
