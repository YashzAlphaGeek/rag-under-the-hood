"""Prompt-building tests. Pure string manipulation, no I/O."""
from __future__ import annotations

import pytest

from src.prompt import SYSTEM_INSTRUCTIONS, build_prompt
from src.retrieval import RetrievedChunk


def _chunk(cid: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        artifact_id=cid,
        artifact_type="requirement",
        source="DOORS / test",
        text=text,
        distance=0.5,
    )


def test_build_prompt_includes_system_instructions():
    out = build_prompt("What is X?", [_chunk("REQ-X-0001", "X is defined as foo.")])
    assert SYSTEM_INSTRUCTIONS in out


def test_build_prompt_labels_each_context_block_with_the_id():
    chunks = [
        _chunk("REQ-SAF-0012", "Airbag deploys in 30 ms."),
        _chunk("REQ-SAF-0045", "ACU self-diagnoses every 100 ms."),
    ]
    out = build_prompt("airbag timing", chunks)
    # The exact IDs appear inside the context block, so the model knows
    # what to cite.
    assert "[REQ-SAF-0012]" in out
    assert "[REQ-SAF-0045]" in out
    # And the texts themselves are in the prompt.
    assert "Airbag deploys in 30 ms." in out
    assert "ACU self-diagnoses every 100 ms." in out


def test_build_prompt_ends_with_question_then_answer_marker():
    out = build_prompt("What is X?", [_chunk("REQ-X-0001", "X is foo.")])
    non_empty_tail = [
        line for line in out.strip().splitlines() if line.strip()
    ][-2:]
    assert "Question:" in non_empty_tail[0]
    assert non_empty_tail[-1].strip() == "Answer:"


def test_build_prompt_handles_empty_retrieval():
    out = build_prompt("A question", [])
    assert "(no context retrieved)" in out


def test_build_prompt_rejects_empty_question():
    with pytest.raises(ValueError):
        build_prompt("   ", [_chunk("REQ-X-0001", "x")])
