"""Top-K vector retrieval.

Kept intentionally thin: this module's reason-to-exist is the reranker
in `rerank.py`, not the retrieval itself. We fetch more candidates here
than the caller asked for, because a reranker needs a wider pool to
actually be useful.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from chromadb.api.models.Collection import Collection

from .chroma_client import get_collection

DEFAULT_TOP_K = 5
DEFAULT_RERANK_POOL = 15


@dataclass(frozen=True)
class Candidate:
    chunk_id: str
    text: str
    metadata: dict
    vector_distance: float
    vector_rank: int  # 1-based rank among the first-pass vector hits

    def citation(self) -> str:
        parts = [self.chunk_id]
        if (t := self.metadata.get("artifact_type")):
            parts.append(t)
        if (s := self.metadata.get("source")):
            parts.append(s)
        if (asil := self.metadata.get("asil")):
            parts.append(f"ASIL {asil}")
        return " - ".join(parts)


def vector_search(
    query: str,
    pool_size: int = DEFAULT_RERANK_POOL,
    collection: Optional[Collection] = None,
) -> List[Candidate]:
    """First-pass vector retrieval.

    Returns `pool_size` candidates (or fewer if the collection is smaller),
    already sorted by vector distance ascending. Callers pass this list to
    the reranker; for pure semantic ranking, they can just truncate.
    """
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")
    if pool_size <= 0:
        raise ValueError("pool_size must be >= 1.")

    coll = collection if collection is not None else get_collection()
    total = coll.count()
    if total == 0:
        return []

    result = coll.query(
        query_texts=[query],
        n_results=min(pool_size, total),
        include=["documents", "metadatas", "distances"],
    )

    ids = result["ids"][0]
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    dists = result["distances"][0]

    candidates: List[Candidate] = []
    for rank, (chunk_id, text, meta, dist) in enumerate(
        zip(ids, docs, metas, dists), start=1
    ):
        candidates.append(
            Candidate(
                chunk_id=chunk_id,
                text=text,
                metadata=meta or {},
                vector_distance=float(dist),
                vector_rank=rank,
            )
        )
    return candidates
