"""Semantic retrieval.

Cosine distance (configured on the collection) means:
    distance = 1 - cosine_similarity
So a *lower* distance is a *better* match. We also expose a derived
similarity score for the CLI so the beginner-facing output is not
confusing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from chromadb.api.models.Collection import Collection

from .chroma_client import get_collection

DEFAULT_TOP_K = 3


@dataclass(frozen=True)
class RetrievedDoc:
    doc_id: str
    text: str
    distance: float
    similarity: float  # 1 - distance, clipped to [0, 1]


def search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    collection: Optional[Collection] = None,
) -> List[RetrievedDoc]:
    """Return the top-k most semantically similar documents to `query`.

    - Embeds the query with the *same* model used at ingestion time.
    - Gracefully returns fewer results if the collection is smaller than k.
    - Returns [] for an empty collection instead of raising.
    """
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be >= 1.")

    coll = collection if collection is not None else get_collection()
    total = coll.count()
    if total == 0:
        return []

    effective_k = min(top_k, total)
    result = coll.query(
        query_texts=[query],
        n_results=effective_k,
        include=["documents", "distances"],
    )

    ids = result["ids"][0]
    docs = result["documents"][0]
    distances = result["distances"][0]

    retrieved: List[RetrievedDoc] = []
    for doc_id, text, distance in zip(ids, docs, distances):
        similarity = max(0.0, min(1.0, 1.0 - float(distance)))
        retrieved.append(
            RetrievedDoc(
                doc_id=doc_id,
                text=text,
                distance=float(distance),
                similarity=similarity,
            )
        )
    return retrieved
