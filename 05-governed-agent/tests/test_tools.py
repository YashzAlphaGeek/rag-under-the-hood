"""Tool catalog + handler tests. Uses an ingested tmp collection."""
from __future__ import annotations

from pathlib import Path

import pytest

from src import tools
from src.chroma_client import get_collection
from src.retrieval import ingest_corpus


@pytest.fixture
def populated(tmp_path: Path):
    coll = get_collection(data_dir=tmp_path)
    ingest_corpus(collection=coll)
    return coll


# --- catalog ---------------------------------------------------------

def test_every_tool_shows_up_in_catalog_text():
    text = tools.tool_catalog_for_prompt()
    for name in ["search", "list_artifacts", "get_artifact", "finish"]:
        assert f"- {name}:" in text


def test_unknown_tool_returns_error():
    result = tools.execute("teleport", {}, collection=None)
    assert "error" in result
    assert "teleport" in result["error"]


# --- search ----------------------------------------------------------

def test_search_returns_hits(populated):
    result = tools.execute(
        "search",
        {"query": "airbag deployment timing", "top_k": 3},
        collection=populated,
    )
    assert result["count"] >= 1
    assert result["hits"][0]["artifact_id"] in {
        "REQ-SAF-0012",
        "SYSML-AIRBAG-ACU",
        "REQ-SAF-0045",
    }


def test_search_requires_query(populated):
    assert "error" in tools.execute("search", {}, collection=populated)
    assert "error" in tools.execute("search", {"query": "  "}, collection=populated)


def test_search_rejects_bad_top_k(populated):
    result = tools.execute(
        "search", {"query": "x", "top_k": 0}, collection=populated
    )
    assert "error" in result


def test_search_filters_by_artifact_type(populated):
    result = tools.execute(
        "search",
        {"query": "airbag", "artifact_type": "sysml-block", "top_k": 5},
        collection=populated,
    )
    assert result["count"] >= 1
    for h in result["hits"]:
        assert h["artifact_type"] == "sysml-block"


# --- list_artifacts --------------------------------------------------

def test_list_artifacts_all_airbag_requirements(populated):
    result = tools.execute(
        "list_artifacts",
        {"artifact_type": "requirement", "project": "airbag"},
        collection=populated,
    )
    ids = {a["artifact_id"] for a in result["artifacts"]}
    assert ids == {
        "REQ-SAF-0012",
        "REQ-SAF-0045",
        "REQ-SAF-0046",
        "REQ-SAF-0047",
    }


def test_list_artifacts_returns_metadata_only(populated):
    result = tools.execute(
        "list_artifacts", {"artifact_type": "standard"}, collection=populated
    )
    for a in result["artifacts"]:
        assert "artifact_id" in a
        # The `text` field intentionally does not come back from list.
        assert "text" not in a


# --- get_artifact ----------------------------------------------------

def test_get_artifact_returns_full_text(populated):
    result = tools.execute(
        "get_artifact", {"artifact_id": "SYSML-AIRBAG-ACU"}, collection=populated
    )
    assert "error" not in result
    assert "SysML Block" in result["text"]
    # The ACU text intentionally cites the IDs it realizes.
    assert "[REQ-SAF-0012]" in result["text"]
    assert "[REQ-SAF-0045]" in result["text"]


def test_get_artifact_missing_id_returns_error(populated):
    result = tools.execute(
        "get_artifact", {"artifact_id": "NOT-REAL"}, collection=populated
    )
    assert "error" in result


def test_get_artifact_requires_id(populated):
    result = tools.execute("get_artifact", {}, collection=populated)
    assert "error" in result
