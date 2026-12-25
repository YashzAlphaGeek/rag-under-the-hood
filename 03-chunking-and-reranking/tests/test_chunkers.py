"""Chunker tests."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.chunkers import Chunk, ReqIFChunker, TextChunker

MODULE_ROOT = Path(__file__).resolve().parent.parent
REQIF_SAMPLE = MODULE_ROOT / "samples" / "airbag.reqif"
TEXT_SAMPLE = MODULE_ROOT / "samples" / "airbag-review.txt"


def test_reqif_chunker_sample_file_shape():
    source = REQIF_SAMPLE.read_text(encoding="utf-8")
    chunks = ReqIFChunker().chunk(source)
    assert len(chunks) == 6  # the sample defines six SPEC-OBJECTs
    ids = {c.chunk_id for c in chunks}
    assert "REQ-SAF-0012" in ids
    assert "REQ-ADAS-0102" in ids


def test_reqif_chunker_extracts_metadata():
    chunks = ReqIFChunker().chunk(REQIF_SAMPLE.read_text(encoding="utf-8"))
    by_id = {c.chunk_id: c for c in chunks}
    saf = by_id["REQ-SAF-0012"]
    assert saf.metadata["artifact_type"] == "requirement"
    assert saf.metadata["source"] == "ReqIF"
    assert saf.metadata["asil"] == "D"
    assert saf.metadata["project"] == "airbag"
    # TITLE should be promoted too
    assert "deployment timing" in saf.metadata["title"].lower()


def test_reqif_chunker_skips_spec_objects_without_text():
    xml = """
    <REQ-IF>
      <SPEC-OBJECTS>
        <SPEC-OBJECT IDENTIFIER="REQ-ONLY-ID">
          <VALUES></VALUES>
        </SPEC-OBJECT>
      </SPEC-OBJECTS>
    </REQ-IF>
    """
    assert ReqIFChunker().chunk(xml) == []


def test_text_chunker_splits_paragraphs():
    source = TEXT_SAMPLE.read_text(encoding="utf-8")
    chunker = TextChunker(source_label="airbag-review.txt", id_prefix="rev")
    chunks = chunker.chunk(source)
    # Sample has 5 paragraphs (title line + 4 bodies)
    assert len(chunks) == 5
    for c in chunks:
        assert c.chunk_id.startswith("rev-")
        assert c.metadata["artifact_type"] == "prose"
        assert c.metadata["source"] == "airbag-review.txt"


def test_text_chunker_hard_caps_long_paragraphs():
    long_para = "This is a sentence. " * 200  # well over 800 chars
    chunker = TextChunker(max_chars=200)
    chunks = chunker.chunk(long_para)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text) <= 200


def test_text_chunker_rejects_bad_max_chars():
    with pytest.raises(ValueError):
        TextChunker(max_chars=0)


def test_citation_includes_asil_when_present():
    c = Chunk(
        chunk_id="REQ-SAF-0012",
        text="x",
        metadata={
            "artifact_type": "requirement",
            "source": "ReqIF",
            "asil": "D",
        },
    )
    citation = c.citation()
    assert "REQ-SAF-0012" in citation
    assert "ASIL D" in citation


def test_citation_omits_asil_when_absent():
    c = Chunk(chunk_id="prose-1", text="x", metadata={"artifact_type": "prose"})
    assert "ASIL" not in c.citation()
