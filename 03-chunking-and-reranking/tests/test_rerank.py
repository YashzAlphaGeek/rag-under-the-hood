"""Reranker tests - focus on behavior, not exact score math."""
from __future__ import annotations

import pytest

from src.rerank import rerank, _tokenize
from src.search import Candidate


def _cand(cid: str, text: str, rank: int, distance: float = 0.5) -> Candidate:
    return Candidate(
        chunk_id=cid,
        text=text,
        metadata={"artifact_id": cid},
        vector_distance=distance,
        vector_rank=rank,
    )


def test_tokenizer_preserves_artifact_ids():
    # Hyphenated IDs must stay as a single token so BM25 can hit them.
    assert "req-saf-0012" in _tokenize("Query about REQ-SAF-0012 timing")


def test_rerank_promotes_exact_id_match():
    """A candidate whose text contains the exact ID should rise, even if
    semantic similarity ranked something else higher."""
    candidates = [
        _cand("A", "Airbag deployment timing in automotive systems", rank=1),
        _cand("B", "Sensor logic and processing pipelines", rank=2),
        _cand("C", "The REQ-SAF-0012 requirement describes timing", rank=3),
    ]
    reranked = rerank("Tell me about REQ-SAF-0012", candidates, top_k=3)
    assert reranked[0].chunk_id == "C"


def test_rerank_preserves_vector_order_without_lexical_signal():
    """If neither candidate has a BM25 match, the candidate with higher
    vector similarity (lower distance) must win."""
    candidates = [
        _cand("A", "alpha beta", rank=1, distance=0.2),
        _cand("B", "gamma delta", rank=2, distance=0.6),
    ]
    reranked = rerank("something unrelated to both", candidates, top_k=2)
    assert reranked[0].chunk_id == "A"


def test_rerank_pure_bm25_when_vector_weight_zero():
    # Need a few more docs so BM25 IDF is non-degenerate.
    candidates = [
        _cand("A", "alpha beta gamma", rank=1, distance=0.2),
        _cand("B", "REQ-SAF-0012 timing content", rank=2, distance=0.8),
        _cand("C", "something else entirely", rank=3, distance=0.5),
        _cand("D", "yet more unrelated text", rank=4, distance=0.6),
    ]
    reranked = rerank("REQ-SAF-0012", candidates, top_k=4, vector_weight=0.0)
    assert reranked[0].chunk_id == "B"


def test_rerank_pure_vector_when_vector_weight_one():
    candidates = [
        _cand("A", "alpha beta gamma", rank=1, distance=0.2),
        _cand("B", "REQ-SAF-0012 timing content", rank=2, distance=0.8),
        _cand("C", "something else entirely", rank=3, distance=0.5),
    ]
    reranked = rerank("REQ-SAF-0012", candidates, top_k=3, vector_weight=1.0)
    assert reranked[0].chunk_id == "A"


def test_rerank_empty_candidates():
    assert rerank("anything", [], top_k=3) == []


def test_rerank_rejects_bad_top_k():
    with pytest.raises(ValueError):
        rerank("q", [_cand("A", "x", 1)], top_k=0)


def test_rerank_annotates_ranks_and_scores():
    candidates = [
        _cand("A", "alpha", rank=1, distance=0.3),
        _cand("B", "beta alpha gamma", rank=2, distance=0.4),
    ]
    reranked = rerank("alpha", candidates, top_k=2)
    for r in reranked:
        assert r.vector_rank in {1, 2}
        assert r.bm25_rank in {1, 2}
        assert 0.0 <= r.vector_similarity <= 1.0
        assert 0.0 <= r.bm25_normalized <= 1.0
        assert r.fused_score > 0


def test_rerank_rejects_bad_vector_weight():
    with pytest.raises(ValueError):
        rerank("q", [_cand("A", "x", 1)], top_k=1, vector_weight=1.5)
