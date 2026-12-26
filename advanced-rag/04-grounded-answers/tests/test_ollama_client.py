"""Ollama HTTP client tests - monkeypatch `requests.post`, no real server."""
from __future__ import annotations

import pytest
import requests

from src import ollama_client
from src.ollama_client import OllamaError, generate


class _FakeResponse:
    def __init__(self, status_code: int, json_body=None, text: str = ""):
        self.status_code = status_code
        self._json = json_body
        self.text = text

    def json(self):
        return self._json


def test_generate_returns_response_text(monkeypatch):
    def fake_post(url, json=None, timeout=None):
        return _FakeResponse(200, {"response": "  hello world  "})

    monkeypatch.setattr(ollama_client.requests, "post", fake_post)
    assert generate("prompt") == "hello world"


def test_generate_raises_on_non_200(monkeypatch):
    def fake_post(url, json=None, timeout=None):
        return _FakeResponse(500, text="server error")

    monkeypatch.setattr(ollama_client.requests, "post", fake_post)
    with pytest.raises(OllamaError) as excinfo:
        generate("prompt")
    assert "HTTP 500" in str(excinfo.value)


def test_generate_raises_on_connection_error(monkeypatch):
    def fake_post(url, json=None, timeout=None):
        raise requests.exceptions.ConnectionError()

    monkeypatch.setattr(ollama_client.requests, "post", fake_post)
    with pytest.raises(OllamaError) as excinfo:
        generate("prompt")
    assert "ollama serve" in str(excinfo.value).lower() or "could not reach" in str(excinfo.value).lower()


def test_generate_raises_on_missing_response_field(monkeypatch):
    def fake_post(url, json=None, timeout=None):
        return _FakeResponse(200, {"notresponse": "oops"})

    monkeypatch.setattr(ollama_client.requests, "post", fake_post)
    with pytest.raises(OllamaError):
        generate("prompt")
