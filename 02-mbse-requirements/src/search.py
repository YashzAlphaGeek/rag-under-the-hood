"""Semantic search over the MBSE corpus with citation-friendly output.

Every hit carries the artifact's ID, type, source, project, and (where
relevant) ASIL - so the caller can render a citation such as:

    [REQ-SAF-0012 - requirement - DOORS / Airbag - ASIL D]
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from chromadb.api.models.Collection import Collection

from .chroma_client import get_collection

DEFAULT_TOP_K = 3


@dataclass(frozen=True)
class Hit:
    artifact_id: str
    artifact_type: str
    source: str
    project: str
    asil: Optional[str]
    text: str
    distance: float
    similarity: float  # 1 - cosine_distance, clipped to [0, 1]

    def citation(self) -> str:
        parts = [self.artifact_id, self.artifact_type, self.source]
        if self.asil:
            parts.append(f"ASIL {self.asil}")
        return " - ".join(parts)


def search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    artifact_type: Optional[str] = None,
    project: Optional[str] = None,
    collection: Optional[Collection] = None,
) -> List[Hit]:
    """Semantic search with optional metadata filters.

    - `artifact_type`: restrict to e.g. "requirement", "sysml-block",
      "arxml-swc", "standard". Case-sensitive.
    - `project`: restrict to e.g. "airbag", "alks", etc.
    - Returns [] for an empty collection or if the filter matches nothing.
    """
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be >= 1.")

    coll = collection if collection is not None else get_collection()
    total = coll.count()
    if total == 0:
        return []

    where: dict = {}
    if artifact_type:
        where["artifact_type"] = artifact_type
    if project:
        where["project"] = project

    query_kwargs = {
        "query_texts": [query],
        "n_results": min(top_k, total),
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        # ChromaDB requires $and when combining multiple filter clauses.
        if len(where) == 1:
            query_kwargs["where"] = where
        else:
            query_kwargs["where"] = {
                "$and": [{k: v} for k, v in where.items()]
            }

    result = coll.query(**query_kwargs)

    ids = result["ids"][0]
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    dists = result["distances"][0]

    hits: List[Hit] = []
    for doc_id, text, meta, distance in zip(ids, docs, metas, dists):
        similarity = max(0.0, min(1.0, 1.0 - float(distance)))
        hits.append(
            Hit(
                artifact_id=meta.get("artifact_id", doc_id),
                artifact_type=meta.get("artifact_type", "unknown"),
                source=meta.get("source", "unknown"),
                project=meta.get("project", "unknown"),
                asil=meta.get("asil"),
                text=text,
                distance=float(distance),
                similarity=similarity,
            )
        )
    return hits
