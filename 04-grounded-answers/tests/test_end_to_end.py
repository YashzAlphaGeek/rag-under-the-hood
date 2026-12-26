"""End-to-end: real retrieval + real Ollama call.

This test is skipped automatically when the Ollama server is not
reachable, so CI without an LLM running still goes green.
"""
from __future__ import annotations

import pytest
import requests

from src.answer import answer_question
from src.chroma_client import get_collection
from src.ollama_client import DEFAULT_MODEL, DEFAULT_URL
from src.retrieval import ingest_corpus


def _ollama_is_up() -> bool:
    try:
        # /api/tags is the cheap health-check for Ollama.
        resp = requests.get(DEFAULT_URL.replace("/generate", "/tags"), timeout=3)
        return resp.status_code == 200
    except requests.exceptions.RequestException:
        return False


def _model_is_pulled() -> bool:
    try:
        resp = requests.get(DEFAULT_URL.replace("/generate", "/tags"), timeout=3)
        if resp.status_code != 200:
            return False
        names = [m.get("name", "") for m in resp.json().get("models", [])]
        return any(n == DEFAULT_MODEL or n.startswith(DEFAULT_MODEL + ":") for n in names)
    except requests.exceptions.RequestException:
        return False


requires_ollama = pytest.mark.skipif(
    not (_ollama_is_up() and _model_is_pulled()),
    reason=f"Ollama + {DEFAULT_MODEL} must be available for this test.",
)


@pytest.fixture
def ingested(tmp_path):
    collection = get_collection(data_dir=tmp_path)
    ingest_corpus(collection=collection)
    return collection


@requires_ollama
def test_grounded_answer_contains_only_supported_citations(ingested):
    result = answer_question(
        "within how many milliseconds must the driver airbag deploy, "
        "and which component issues the command?",
        collection=ingested,
    )
    # The retrieval should surface REQ-SAF-0012 (and possibly its SysML block).
    retrieved_ids = {c.artifact_id for c in result.retrieved}
    assert "REQ-SAF-0012" in retrieved_ids

    # The answer should contain at least one citation, and every citation
    # it does contain must be supported (present in the retrieved context).
    assert result.citations.unique, (
        f"Model emitted no citations. Answer was:\n{result.answer_text}"
    )
    assert result.citations.unsupported == set(), (
        "Model hallucinated citations: "
        f"{result.citations.unsupported}\nAnswer was:\n{result.answer_text}"
    )
