"""Tests for the MBSE RAG module."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.artifacts import MBSE_CORPUS, artifact_by_id
from src.chroma_client import COLLECTION_NAME, get_collection
from src.corpus import ingest_corpus, list_artifacts
from src.search import search


@pytest.fixture
def fresh_collection(tmp_path: Path):
    return get_collection(data_dir=tmp_path)


@pytest.fixture
def populated_collection(fresh_collection):
    ingest_corpus(collection=fresh_collection)
    return fresh_collection


# --- scaffolding --------------------------------------------------------

def test_collection_name_isolated_from_module_01(fresh_collection):
    """Module 02 must use its own collection name so the two modules can
    coexist in the same ChromaDB installation without conflict."""
    assert fresh_collection.name == COLLECTION_NAME
    assert COLLECTION_NAME == "mbse_corpus"


def test_ingest_corpus(fresh_collection):
    count = ingest_corpus(collection=fresh_collection)
    assert count == len(MBSE_CORPUS)


def test_ingest_is_idempotent(fresh_collection):
    first = ingest_corpus(collection=fresh_collection)
    second = ingest_corpus(collection=fresh_collection)
    assert first == second == len(MBSE_CORPUS)


def test_metadata_includes_artifact_id(populated_collection):
    data = list_artifacts(populated_collection)
    for meta in data["metadatas"]:
        assert "artifact_id" in meta
        assert "artifact_type" in meta
        assert "source" in meta


# --- retrieval ----------------------------------------------------------

def test_airbag_timing_question_retrieves_REQ_SAF_0012(populated_collection):
    hits = search(
        "within how many milliseconds must the driver airbag deploy?",
        top_k=3,
        collection=populated_collection,
    )
    assert hits, "expected at least one hit"
    assert hits[0].artifact_id == "REQ-SAF-0012"


def test_lane_centering_question_returns_alks_artifact(populated_collection):
    hits = search(
        "which component keeps the vehicle in its lane at highway speed?",
        top_k=3,
        collection=populated_collection,
    )
    top_ids = {h.artifact_id for h in hits}
    assert top_ids & {"REQ-ADAS-0101", "SYSML-LANE-CTRL", "ARXML-SWC-LANE-MGR"}


def test_standards_question_matches_aspice_or_iso(populated_collection):
    hits = search(
        "which standard says technical safety requirements must trace to architecture?",
        top_k=3,
        collection=populated_collection,
    )
    top_ids = {h.artifact_id for h in hits}
    assert top_ids & {"ASPICE-SYS.3", "ISO26262-4-7.4.2"}


# --- metadata filtering -------------------------------------------------

def test_filter_by_artifact_type_requirement(populated_collection):
    hits = search(
        "airbag deployment timing",
        top_k=5,
        artifact_type="requirement",
        collection=populated_collection,
    )
    assert hits
    for h in hits:
        assert h.artifact_type == "requirement"


def test_filter_by_project_airbag(populated_collection):
    hits = search(
        "squib circuit diagnostic",
        top_k=5,
        project="airbag",
        collection=populated_collection,
    )
    assert hits
    for h in hits:
        assert h.project == "airbag"


def test_filter_combination_requirement_and_project(populated_collection):
    hits = search(
        "gear change timing",
        top_k=5,
        artifact_type="requirement",
        project="powertrain",
        collection=populated_collection,
    )
    assert hits
    for h in hits:
        assert h.artifact_type == "requirement"
        assert h.project == "powertrain"


def test_empty_collection_returns_empty_list(fresh_collection):
    assert search("anything", collection=fresh_collection) == []


def test_search_rejects_empty_query(populated_collection):
    with pytest.raises(ValueError):
        search("", collection=populated_collection)


# --- citation formatting ------------------------------------------------

def test_citation_includes_asil_when_present(populated_collection):
    hits = search(
        "airbag deployment",
        top_k=1,
        collection=populated_collection,
    )
    assert hits
    citation = hits[0].citation()
    assert hits[0].artifact_id in citation
    assert hits[0].source in citation
    # REQ-SAF-0012 is ASIL D, so the citation must say so.
    if hits[0].asil == "D":
        assert "ASIL D" in citation


def test_citation_omits_asil_for_standards(populated_collection):
    hits = search(
        "architectural design purpose",
        top_k=1,
        artifact_type="standard",
        collection=populated_collection,
    )
    assert hits
    assert hits[0].asil is None
    assert "ASIL" not in hits[0].citation()


# --- persistence --------------------------------------------------------

def test_corpus_persists_across_client_reinit(tmp_path: Path):
    first = get_collection(data_dir=tmp_path)
    ingest_corpus(collection=first)
    expected = first.count()
    del first
    second = get_collection(data_dir=tmp_path)
    assert second.count() == expected

    hits = search(
        "self diagnosis every 100 milliseconds",
        top_k=1,
        collection=second,
    )
    assert hits and hits[0].artifact_id == "REQ-SAF-0045"


# --- sample corpus sanity check -----------------------------------------

def test_artifact_lookup_helper():
    a = artifact_by_id("REQ-SAF-0012")
    assert a.asil == "D"
    assert a.project == "airbag"
    with pytest.raises(KeyError):
        artifact_by_id("not-a-real-id")
