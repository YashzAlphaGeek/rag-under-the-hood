"""End-to-end test: ingest sample files, search, rerank."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.chroma_client import get_collection
from src.ingest import collection_stats, ingest_file
from src.rerank import rerank
from src.search import vector_search

MODULE_ROOT = Path(__file__).resolve().parent.parent
REQIF_SAMPLE = MODULE_ROOT / "samples" / "airbag.reqif"
TEXT_SAMPLE = MODULE_ROOT / "samples" / "airbag-review.txt"


@pytest.fixture
def ingested(tmp_path):
    collection = get_collection(data_dir=tmp_path)
    ingest_file(REQIF_SAMPLE, collection=collection)
    ingest_file(TEXT_SAMPLE, collection=collection)
    return collection


def test_end_to_end_collection_populated(ingested):
    stats = collection_stats(ingested)
    # 6 ReqIF spec-objects + 5 review paragraphs
    assert stats["count"] == 11


def test_vector_search_finds_airbag_requirement(ingested):
    hits = vector_search(
        "within how many milliseconds must the driver airbag deploy?",
        pool_size=5,
        collection=ingested,
    )
    assert hits
    assert hits[0].chunk_id == "REQ-SAF-0012"


def test_rerank_boosts_exact_id_query(tmp_path):
    """Ask literally by ID. Across only the ReqIF corpus (so the review
    memo doesn't also match on the ID string), the fused reranker must
    put the actual REQ-SAF-0012 requirement first."""
    collection = get_collection(data_dir=tmp_path)
    ingest_file(REQIF_SAMPLE, collection=collection)
    pool = vector_search("REQ-SAF-0012", pool_size=6, collection=collection)
    reranked = rerank("REQ-SAF-0012", pool, top_k=3, vector_weight=0.3)
    assert reranked[0].chunk_id == "REQ-SAF-0012"


def test_rerank_prefers_review_paragraph_for_margin_question(ingested):
    """'30 ms margin' is discussed in the review notes, not in the
    requirement itself. The reranked top hit should come from the
    review, not from the ReqIF."""
    pool = vector_search(
        "what was the 30 ms deadline simulation margin?",
        pool_size=10,
        collection=ingested,
    )
    reranked = rerank(
        "what was the 30 ms deadline simulation margin?", pool, top_k=3
    )
    top_text = reranked[0].text.lower()
    assert "margin" in top_text or "28 ms" in top_text
