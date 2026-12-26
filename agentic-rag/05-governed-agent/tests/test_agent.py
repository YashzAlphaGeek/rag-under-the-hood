"""Agent-loop tests using a scripted (fake) LLM. No network."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator, List

import pytest

from src.agent import REFUSAL, _parse_tool_call, run_agent
from src.chroma_client import get_collection
from src.retrieval import ingest_corpus


def scripted_llm(responses: List[str]) -> Callable[[str], str]:
    """Return a callable that yields the next response every time it is called."""
    it: Iterator[str] = iter(responses)

    def _call(_prompt: str) -> str:
        return next(it)

    return _call


@pytest.fixture
def populated(tmp_path: Path):
    coll = get_collection(data_dir=tmp_path)
    ingest_corpus(collection=coll)
    return coll


# --- JSON parser ---------------------------------------------------------

def test_parse_tool_call_plain_json():
    out = _parse_tool_call('{"tool": "search", "args": {"query": "x"}}')
    assert out == {"tool": "search", "args": {"query": "x"}}


def test_parse_tool_call_strips_code_fence():
    out = _parse_tool_call(
        '```json\n{"tool": "finish", "args": {"answer": "ok"}}\n```'
    )
    assert out["tool"] == "finish"


def test_parse_tool_call_picks_first_json_object_in_prose():
    out = _parse_tool_call(
        'Here is my plan. {"tool": "search", "args": {"query": "y"}} okay?'
    )
    assert out["tool"] == "search"


def test_parse_tool_call_raises_when_nothing_parseable():
    with pytest.raises(ValueError):
        _parse_tool_call("I think therefore I am")


# --- agent loop ----------------------------------------------------------

def test_agent_finishes_immediately(populated):
    llm = scripted_llm([
        '{"tool": "finish", "args": {"answer": "Direct answer [REQ-SAF-0012]."}}',
    ])
    result = run_agent("some question", collection=populated, llm=llm)
    assert result.steps_used == 1
    assert result.budget_exhausted is False
    assert "[REQ-SAF-0012]" in result.answer


def test_agent_chains_tool_then_finishes(populated):
    llm = scripted_llm([
        '{"tool": "list_artifacts", "args": {"artifact_type": "requirement", "project": "airbag"}}',
        '{"tool": "get_artifact", "args": {"artifact_id": "SYSML-AIRBAG-ACU"}}',
        '{"tool": "finish", "args": {"answer": "ACU covers [REQ-SAF-0012] and [REQ-SAF-0045]; [REQ-SAF-0046] and [REQ-SAF-0047] are missing."}}',
    ])
    result = run_agent(
        "which airbag reqs are in the ACU block?",
        collection=populated,
        llm=llm,
    )
    assert result.steps_used == 3
    assert not result.budget_exhausted
    assert len(result.trace) == 3
    # The second tool returned the ACU text that cites REQ-SAF-0012 and -0045.
    acu_step = result.trace[1]
    assert "REQ-SAF-0012" in acu_step.result.get("text", "")


def test_agent_exhausts_budget_and_refuses(populated):
    # Agent keeps calling search forever; after max_steps the loop refuses.
    llm = scripted_llm(['{"tool": "search", "args": {"query": "anything"}}'] * 20)
    result = run_agent(
        "unanswerable", collection=populated, llm=llm, max_steps=3
    )
    assert result.budget_exhausted is True
    assert result.steps_used == 3
    assert result.answer == REFUSAL


def test_agent_records_parse_error_and_recovers(populated):
    llm = scripted_llm([
        "I'll think about it.",  # unparseable
        '{"tool": "finish", "args": {"answer": "Fine [REQ-SAF-0012]."}}',
    ])
    result = run_agent("q", collection=populated, llm=llm)
    assert len(result.trace) == 2
    assert result.trace[0].tool == "(parse-error)"
    assert "[REQ-SAF-0012]" in result.answer


def test_agent_feeds_tool_error_back(populated):
    # First call asks for a bogus artifact; second call uses the recovery to finish.
    llm = scripted_llm([
        '{"tool": "get_artifact", "args": {"artifact_id": "FAKE-ID"}}',
        '{"tool": "finish", "args": {"answer": "' + REFUSAL + '"}}',
    ])
    result = run_agent("q", collection=populated, llm=llm)
    first_step = result.trace[0]
    assert "error" in first_step.result
    assert result.answer == REFUSAL


def test_agent_rejects_empty_question(populated):
    with pytest.raises(ValueError):
        run_agent(" ", collection=populated, llm=lambda p: "{}")
