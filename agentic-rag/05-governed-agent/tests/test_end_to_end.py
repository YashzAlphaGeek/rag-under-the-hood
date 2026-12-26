"""End-to-end: real agent against a real local Ollama.

Auto-skipped when the Ollama server or the model are not available.
"""
from __future__ import annotations

import pytest
import requests

from src.agent import run_agent
from src.chroma_client import get_collection
from src.ollama_client import DEFAULT_MODEL, DEFAULT_URL
from src.retrieval import ingest_corpus


def _ollama_ready() -> bool:
    try:
        resp = requests.get(DEFAULT_URL.replace("/generate", "/tags"), timeout=3)
        if resp.status_code != 200:
            return False
        names = [m.get("name", "") for m in resp.json().get("models", [])]
        return any(
            n == DEFAULT_MODEL or n.startswith(DEFAULT_MODEL + ":")
            for n in names
        )
    except requests.exceptions.RequestException:
        return False


requires_ollama = pytest.mark.skipif(
    not _ollama_ready(),
    reason=f"Ollama + {DEFAULT_MODEL} must be available for this test.",
)


@pytest.fixture
def ingested(tmp_path):
    collection = get_collection(data_dir=tmp_path)
    ingest_corpus(collection=collection)
    return collection


@requires_ollama
def test_agent_runs_at_least_one_tool_call(ingested):
    """A loose check: the agent should invoke at least one real tool
    before finishing, i.e. it must do *something* with its retrieval
    budget. Tight assertions on the final answer are unreliable with a
    3B-parameter model."""
    result = run_agent(
        "which airbag requirements are realized by the ACU SysML block?",
        collection=ingested,
        max_steps=6,
    )
    non_finish_steps = [s for s in result.trace if s.tool != "finish"]
    assert non_finish_steps, (
        f"Agent finished without invoking any retrieval tool. Trace:\n{result.trace}"
    )
