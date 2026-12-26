"""Citation parsing + validation tests. Pure logic, no network."""
from __future__ import annotations

from src.citations import extract_citations, validate_citations
from src.retrieval import RetrievedChunk


def _chunk(cid: str) -> RetrievedChunk:
    return RetrievedChunk(
        artifact_id=cid,
        artifact_type="requirement",
        source="src",
        text="x",
        distance=0.0,
    )


# --- extraction ----------------------------------------------------------

def test_extract_single_citation():
    assert extract_citations("foo [REQ-SAF-0012] bar") == ["REQ-SAF-0012"]


def test_extract_multiple_in_order():
    out = extract_citations(
        "First [REQ-SAF-0012]. Then [SYSML-AIRBAG-ACU] and also [REQ-SAF-0012]."
    )
    assert out == ["REQ-SAF-0012", "SYSML-AIRBAG-ACU", "REQ-SAF-0012"]


def test_extract_dotted_ids():
    assert extract_citations("per [ISO26262-4-7.4.2].") == ["ISO26262-4-7.4.2"]


def test_extract_ignores_plain_bracketed_words():
    # [FIXME] is not an artifact ID; it has no hyphen/dot.
    assert extract_citations("A note [FIXME] and [REQ-X-0001] here.") == [
        "REQ-X-0001"
    ]


def test_extract_handles_empty_input():
    assert extract_citations("") == []
    assert extract_citations(None) == []


# --- validation ----------------------------------------------------------

def test_validate_supported_and_unsupported():
    retrieved = [_chunk("REQ-SAF-0012"), _chunk("REQ-SAF-0045")]
    text = (
        "The airbag deploys in 30 ms [REQ-SAF-0012], and the ACU "
        "diagnoses itself [REQ-SAF-0045]. Also allegedly [REQ-MADE-9999]."
    )
    report = validate_citations(text, retrieved)
    assert report.supported == {"REQ-SAF-0012", "REQ-SAF-0045"}
    assert report.unsupported == {"REQ-MADE-9999"}
    assert report.is_fully_grounded is False


def test_validate_fully_grounded_answer():
    retrieved = [_chunk("REQ-SAF-0012")]
    text = "Airbag deploys in 30 ms [REQ-SAF-0012]."
    report = validate_citations(text, retrieved)
    assert report.supported == {"REQ-SAF-0012"}
    assert report.unsupported == set()
    assert report.is_fully_grounded is True


def test_validate_no_citations_at_all():
    retrieved = [_chunk("REQ-SAF-0012")]
    report = validate_citations("This answer has no citations.", retrieved)
    assert report.unique == set()
    # No citations means the answer is not grounded in our sense.
    assert report.is_fully_grounded is False
