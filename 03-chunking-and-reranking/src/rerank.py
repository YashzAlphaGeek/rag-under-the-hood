"""Hybrid reranker: vector similarity fused with BM25 lexical score.

Why rerank at all?

    Pure vector similarity is semantic but blind to a *hard* match. If
    the user asks about "REQ-SAF-0012" by ID, the embedding model has
    no reason to privilege that exact token - but BM25 does. The two
    signals are complementary.

Why weighted normalized fusion and not Reciprocal Rank Fusion?

    RRF (sum of 1/(k+rank) across rankers) is elegant and scale-free,
    but with the standard k=60 it's very conservative: when one ranker
    strongly disagrees with the other, RRF only nudges the result.
    That's wrong for the ID-lookup case, where BM25 is objectively
    right and vector is objectively noise. A direct weighted sum of
    normalized scores lets us trade that off explicitly via the
    `vector_weight` parameter, which is what production hybrid search
    systems tend to do.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from rank_bm25 import BM25Okapi

from .search import Candidate

DEFAULT_VECTOR_WEIGHT = 0.5

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-_.]*")


def _tokenize(text: str) -> List[str]:
    """Lowercase tokenizer that keeps artifact IDs together.

    Engineering IDs like REQ-SAF-0012 or SYSML-AIRBAG-ACU contain
    hyphens and dots; a naive split on word boundaries would shred them
    into useless pieces. We keep hyphens/dots/underscores *inside*
    tokens so BM25 can match the full ID as one term.
    """
    return [m.group(0).lower() for m in _TOKEN.finditer(text)]


@dataclass(frozen=True)
class Reranked:
    candidate: Candidate
    vector_rank: int
    bm25_rank: int
    vector_similarity: float  # 1 - cosine_distance, clipped to [0, 1]
    bm25_normalized: float    # bm25_score / max(bm25_scores), clipped to [0, 1]
    fused_score: float        # vector_weight * vec_sim + (1-vector_weight) * bm25_norm

    @property
    def chunk_id(self) -> str:
        return self.candidate.chunk_id

    @property
    def text(self) -> str:
        return self.candidate.text


def rerank(
    query: str,
    candidates: List[Candidate],
    top_k: int,
    vector_weight: float = DEFAULT_VECTOR_WEIGHT,
) -> List[Reranked]:
    """Fuse vector similarity and BM25 lexical score, return top-K.

    - `candidates`: output of `vector_search` (already ranked by vector).
    - `top_k`: how many reranked results to return.
    - `vector_weight`: 1.0 = vector only, 0.0 = BM25 only, 0.5 = even mix.
      Default 0.5. Lower values make keyword/ID matches win more often.
    """
    if not candidates:
        return []
    if top_k <= 0:
        raise ValueError("top_k must be >= 1.")
    if not (0.0 <= vector_weight <= 1.0):
        raise ValueError("vector_weight must be in [0.0, 1.0].")

    # BM25 scores and resulting rank.
    corpus_tokens = [_tokenize(c.text) for c in candidates]
    bm25 = BM25Okapi(corpus_tokens)
    bm25_scores = bm25.get_scores(_tokenize(query))
    bm25_max = max(bm25_scores) if len(bm25_scores) else 0.0
    bm25_normalized = (
        [s / bm25_max for s in bm25_scores] if bm25_max > 0 else [0.0] * len(bm25_scores)
    )

    order_by_bm25 = sorted(
        range(len(candidates)), key=lambda i: bm25_scores[i], reverse=True
    )
    bm25_rank = {idx: rank for rank, idx in enumerate(order_by_bm25, start=1)}

    # Vector similarity, clipped to [0, 1].
    vector_sims = [
        max(0.0, min(1.0, 1.0 - c.vector_distance)) for c in candidates
    ]

    fused: List[Reranked] = []
    for idx, candidate in enumerate(candidates):
        fused_score = (
            vector_weight * vector_sims[idx]
            + (1.0 - vector_weight) * bm25_normalized[idx]
        )
        fused.append(
            Reranked(
                candidate=candidate,
                vector_rank=candidate.vector_rank,
                bm25_rank=bm25_rank[idx],
                vector_similarity=vector_sims[idx],
                bm25_normalized=bm25_normalized[idx],
                fused_score=fused_score,
            )
        )
    # Stable sort by fused score desc, with vector rank as a mild tiebreaker.
    fused.sort(key=lambda r: (-r.fused_score, r.vector_rank))
    return fused[:top_k]
