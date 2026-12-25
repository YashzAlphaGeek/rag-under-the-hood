"""Tests for the ChromaDB foundations module.

Each test gets an isolated temporary data directory, so the real
./chroma_data on disk is never touched.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.chroma_client import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    get_client,
    get_collection,
)
from src.embeddings import (
    generate_embedding,
    inspect_stored_embedding,
    list_stored_ids,
)
from src.ingestion import (
    SAMPLE_DOCUMENTS,
    ingest_sample_documents,
    list_documents,
)
from src.retrieval import search


@pytest.fixture
def fresh_collection(tmp_path: Path):
    """Isolated per-test collection in a tmp dir."""
    return get_collection(data_dir=tmp_path)


@pytest.fixture
def populated_collection(fresh_collection):
    ingest_sample_documents(fresh_collection)
    return fresh_collection


# --- client / collection -------------------------------------------------

def test_client_creates_persistent_directory(tmp_path: Path):
    get_client(tmp_path)
    # PersistentClient creates its own files on first use.
    assert tmp_path.exists() and tmp_path.is_dir()


def test_collection_has_expected_name(fresh_collection):
    assert fresh_collection.name == COLLECTION_NAME


def test_collection_is_reused_across_calls(tmp_path: Path):
    first = get_collection(data_dir=tmp_path)
    second = get_collection(data_dir=tmp_path)
    assert first.name == second.name


# --- ingestion -----------------------------------------------------------

def test_ingest_sample_documents(fresh_collection):
    count = ingest_sample_documents(fresh_collection)
    assert count == len(SAMPLE_DOCUMENTS)


def test_ingest_is_idempotent(fresh_collection):
    first = ingest_sample_documents(fresh_collection)
    second = ingest_sample_documents(fresh_collection)
    assert first == second == len(SAMPLE_DOCUMENTS)


def test_list_documents_returns_stored_text(populated_collection):
    data = list_documents(populated_collection)
    assert len(data["ids"]) == len(SAMPLE_DOCUMENTS)
    for text in data["documents"]:
        assert isinstance(text, str) and len(text) > 0


# --- embeddings ----------------------------------------------------------

def test_generate_embedding_returns_vector():
    preview = generate_embedding("Hello world")
    assert preview.dimensions > 0
    assert len(preview.full_vector) == preview.dimensions
    assert len(preview.first_values) == min(10, preview.dimensions)


def test_embedding_model_dimension_is_384_for_minilm():
    # all-MiniLM-L6-v2 produces 384-dim vectors; this pins the chosen model.
    assert EMBEDDING_MODEL == "all-MiniLM-L6-v2"
    assert generate_embedding("sanity check").dimensions == 384


def test_inspect_stored_embedding(populated_collection):
    ids = list_stored_ids(populated_collection)
    assert ids, "collection should not be empty after ingestion"
    preview = inspect_stored_embedding(ids[0], populated_collection)
    assert preview.dimensions == 384
    assert isinstance(preview.text, str) and preview.text


def test_inspect_missing_id_raises(populated_collection):
    with pytest.raises(KeyError):
        inspect_stored_embedding("not_a_real_id", populated_collection)


def test_generate_embedding_rejects_empty_text():
    with pytest.raises(ValueError):
        generate_embedding("   ")


# --- retrieval -----------------------------------------------------------

def test_search_returns_top_k(populated_collection):
    results = search("vector database for AI apps", top_k=3, collection=populated_collection)
    assert len(results) == 3
    for r in results:
        assert 0.0 <= r.similarity <= 1.0
        assert r.distance >= 0.0


def test_search_finds_semantically_similar_doc(populated_collection):
    # No keyword overlap with doc_chromadb, but same meaning.
    results = search(
        "which open-source database stores AI embeddings?",
        top_k=1,
        collection=populated_collection,
    )
    assert results, "expected at least one result"
    assert results[0].doc_id == "doc_chromadb"


def test_search_empty_collection_returns_empty_list(fresh_collection):
    assert search("anything", collection=fresh_collection) == []


def test_search_handles_small_collection(fresh_collection):
    fresh_collection.upsert(
        ids=["only"], documents=["just one document"]
    )
    results = search("anything", top_k=5, collection=fresh_collection)
    assert len(results) == 1


def test_search_rejects_empty_query(populated_collection):
    with pytest.raises(ValueError):
        search("", collection=populated_collection)


# --- persistence ---------------------------------------------------------

def test_data_persists_across_client_reinit(tmp_path: Path):
    first_coll = get_collection(data_dir=tmp_path)
    ingest_sample_documents(first_coll)
    before = first_coll.count()

    # Drop references and build a brand-new client against the same dir.
    del first_coll
    second_coll = get_collection(data_dir=tmp_path)

    assert second_coll.count() == before
    results = search(
        "object-oriented JVM language",
        top_k=1,
        collection=second_coll,
    )
    assert results and results[0].doc_id == "doc_java"
